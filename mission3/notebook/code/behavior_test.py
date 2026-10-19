"""행동 테스트 (O'Connor & Andreas, 2021의 context ablation): 어절은 그대로 두고 순서만 섞은 Val 통화를 학습된 Kanana와 KLUE-RoBERTa-large에 넣어,
원문에서 맞힌 양성을 계속 맞히는 비율을 비교한다."""
import glob, json, os, re, sys
import numpy as np, pandas as pd, torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from finetune_encoder_cls import BASE, CLASSES, SPLITS, load
from finetune_encoder_cls import MODELS as ENCODERS
from finetune_llm_cls import MODELS as LLMS

R = f"{BASE}/results"
RUN_DIR = {"kanana": "llm/kanana", "klue_large": "encoder/klue_large"}
SEEDS = [20261001, 20261002, 20261003]
KINDS = ["발화 순서", "발화 안 어절", "전체 어절"]
WS = re.compile(r"\s+")
norm = lambda s: WS.sub(" ", s).strip()


# 발화 순서, 발화 안 어절, 전체 어절 중 하나를 섞는다.
def ablate(us, kind, rng):
    if kind == "발화 순서":
        return norm(" ".join(us[j] for j in rng.permutation(len(us))))
    if kind == "발화 안 어절":
        return norm(" ".join(" ".join(np.array(u.split())[rng.permutation(len(u.split()))]) if u.split() else "" for u in us))
    w = " ".join(us).split()
    return " ".join(np.array(w)[rng.permutation(len(w))]) if w else ""


def ablated_texts(va):
    utts = {}
    for p in sorted(glob.glob(f"{SPLITS['val']}/*.json")):
        utts[os.path.basename(p)[:-5]] = [u.get("text") or "" for u in json.load(open(p)).get("utterances") or []]
    conds = [("원문", 0, [norm(" ".join(utts[c])) for c in va.call_id])]
    assert conds[0][2] == va.text.tolist()  # 원문은 학습 입력과 같아야 한다
    for kid, kind in enumerate(KINDS, 1):
        for perm in range(3):
            rng = np.random.default_rng(20261013 * 10 + kid * 3 + perm)
            texts = [ablate(utts[c], kind, rng) for c in va.call_id]
            assert all(sorted(a.split()) == sorted(b.split()) for a, b in zip(texts, conds[0][2]))  # 어절은 하나도 바뀌지 않는다
            conds.append((kind, perm, texts))
    return conds


def run(model, seed):
    va, _ = load("val")
    out = f"{R}/{RUN_DIR[model]}/seed{seed}"
    ckpt = f"{BASE}/ckpt/{model}/seed{seed}"
    if model == "kanana":
        tok = AutoTokenizer.from_pretrained(LLMS[model])
        m = AutoModelForSequenceClassification.from_pretrained(LLMS[model], num_labels=len(CLASSES), dtype=torch.bfloat16, device_map="cuda")
        m.config.pad_token_id = tok.pad_token_id if tok.pad_token is not None else tok.eos_token_id
        m = PeftModel.from_pretrained(m, ckpt)
    else:
        tok = AutoTokenizer.from_pretrained(ENCODERS[model][0])
        m = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32, device_map="cuda")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m.eval()
    tok.padding_side = "right"
    L = int(re.search(r"max_len (\d+)", open(f"{out}/train.log", errors="ignore").read()).group(1))  # 학습 로그에 남은 입력 길이
    bs = 16 if model == "kanana" else 64
    rows = []
    for kind, perm, texts in ablated_texts(va):
        texts = [t if t else "." for t in texts]
        P = np.zeros((len(texts), len(CLASSES)))
        order = np.argsort([len(t) for t in texts])
        with torch.no_grad():
            for k in range(0, len(texts), bs):
                idx = order[k:k + bs]
                x = tok([texts[j] for j in idx], truncation=True, max_length=L, padding=True, return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    P[idx] = torch.sigmoid(m(**x).logits.float()).cpu().numpy()
        rows.append(pd.DataFrame(P, columns=CLASSES).assign(condition=kind, perm=perm, call_id=va.call_id.values))
        print(model, seed, kind, perm, "끝", flush=True)
    pd.concat(rows).to_parquet(f"{out}/behavior.parquet")


def summarize():
    va, Y = load("val")
    Y = Y.astype(int)
    out = f"{R}/behavior"
    os.makedirs(out, exist_ok=True)
    P = {}
    for m in RUN_DIR:
        for i, s in enumerate(SEEDS):
            d = pd.read_parquet(f"{R}/{RUN_DIR[m]}/seed{s}/behavior.parquet")
            for kind in ["원문"] + KINDS:
                P[(m, i, kind)] = [g.set_index("call_id").loc[va.call_id][CLASSES].values for _, g in d[d.condition == kind].groupby("perm")]

    # 그룹: 한 모델만 맞힌 양성, 둘 다 맞힌 양성(원문 확률 0.5~0.7)
    keep = lambda m, i, kind, sel: 100 * np.mean([((p >= 0.5) & sel).sum() / sel.sum() for p in P[(m, i, kind)]])
    rows = []
    for i in range(3):
        k0, e0 = P[("kanana", i, "원문")][0], P[("klue_large", i, "원문")][0]
        groups = {"Kanana만 맞힌 양성": ("kanana", (k0 >= 0.5) & (e0 < 0.5) & (Y == 1)),
                  "KLUE만 맞힌 양성": ("klue_large", (e0 >= 0.5) & (k0 < 0.5) & (Y == 1))}
        both = (k0 >= 0.5) & (e0 >= 0.5) & (Y == 1)
        groups["둘 다 맞힌 양성 (Kanana)"] = ("kanana", both & (k0 <= 0.7))
        groups["둘 다 맞힌 양성 (KLUE)"] = ("klue_large", both & (e0 <= 0.7))
        for g, (m, sel) in groups.items():
            rows.append(dict(group=g, pair=i, n=int(sel.sum()), **{kind: keep(m, i, kind, sel) for kind in KINDS}))
    d = pd.DataFrame(rows)
    s = d.groupby("group", sort=False).agg(n=("n", "mean"), **{f"{k}_mean": (k, "mean") for k in KINDS}, **{f"{k}_sd": (k, "std") for k in KINDS})
    s.to_csv(f"{out}/retention.csv", encoding="utf-8-sig")
    print(s.round(1).to_string())

    # 증상별 유지율
    rows = []
    for i in range(3):
        k0, e0 = P[("kanana", i, "원문")][0], P[("klue_large", i, "원문")][0]
        for g, (m, sel) in {"Kanana만": ("kanana", (k0 >= 0.5) & (e0 < 0.5) & (Y == 1)),
                            "KLUE만": ("klue_large", (e0 >= 0.5) & (k0 < 0.5) & (Y == 1))}.items():
            for j, c in enumerate(CLASSES):
                s = sel[:, j]
                rows.append(dict(symptom=c, group=g, pair=i, n=int(s.sum()),
                                 **{k: 100 * np.mean([((p[:, j] >= 0.5) & s).sum() / s.sum() for p in P[(m, i, k)]]) if s.sum() else np.nan for k in KINDS}))
    d = pd.DataFrame(rows)
    s = d.groupby(["symptom", "group"], sort=False).agg(n=("n", "mean"), **{f"{k}_mean": (k, "mean") for k in KINDS}, **{f"{k}_sd": (k, "std") for k in KINDS})
    s.to_csv(f"{out}/retention_by_symptom.csv", encoding="utf-8-sig")

    # 예시 후보: Kanana만 맞히고 전체 어절 섞기 뒤 놓친 양성
    avg = lambda m, k: np.mean([np.mean(P[(m, i, k)], axis=0) for i in range(3)], axis=0)
    K = {k: avg("kanana", k) for k in ["원문"] + KINDS}
    E0 = avg("klue_large", "원문")
    ex = []
    for j, c in enumerate(CLASSES):
        hit = (Y[:, j] == 1) & (K["원문"][:, j] >= 0.5) & (E0[:, j] < 0.5) & (K["전체 어절"][:, j] < 0.5)
        for n in np.where(hit)[0]:
            ex.append(dict(symptom=c, call_id=va.call_id[n], length=len(va.text[n]), labels=",".join(CLASSES[t] for t in np.where(Y[n])[0]),
                           klue=E0[n, j], **{f"kanana_{k}": K[k][n, j] for k in ["원문"] + KINDS}))
    pd.DataFrame(ex).sort_values(["symptom", "length"]).to_csv(f"{out}/examples.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summarize()
    else:
        run(sys.argv[1], int(sys.argv[2]))

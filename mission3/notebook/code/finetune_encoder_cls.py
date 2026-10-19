"""119 신고 통화 텍스트로 9개 증상 다중 라벨 분류 인코더를 전체 파인튜닝한다 (사전학습 가중치는 Hugging Face, MODELS)."""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = f"{BASE}/../../data"
SPLITS = {
    "train": f"{ROOT}/Training/2.라벨링데이터/TL_서울_구급",
    "val":   f"{ROOT}/Validation/2.라벨링데이터/VL_서울_구급",
}
CLASSES = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
MODELS = {  # Hugging Face id, 학습률, 배치 크기
    "klue_small":      ("klue/roberta-small", 3e-5, 16),
    "klue_base":       ("klue/roberta-base", 3e-5, 16),
    "klue_large":      ("klue/roberta-large", 1e-5, 16),
    "koelectra_small": ("monologg/koelectra-small-v3-discriminator", 5e-5, 32),
    "koelectra_base":  ("monologg/koelectra-base-v3-discriminator", 5e-5, 32),
    "kcelectra_small": ("beomi/KcELECTRA-small-v2022", 5e-5, 32),
    "kcelectra_base":  ("beomi/KcELECTRA-base-v2022", 5e-5, 64),
    "ax_encoder_base": ("skt/A.X-Encoder-base", 3e-5, 32),
}
WS = re.compile(r"\s+")


def load(split):
    ids, texts, Y = [], [], []
    for jpath in sorted(glob.glob(f"{SPLITS[split]}/*.json")):
        d = json.load(open(jpath))
        ids.append(os.path.basename(jpath)[:-5])
        texts.append(WS.sub(" ", " ".join(u.get("text") or "" for u in d.get("utterances") or [])).strip())
        s = d.get("symptom") or []
        Y.append([int(c in s) for c in CLASSES])
    return pd.DataFrame({"call_id": ids, "text": texts}), np.array(Y, dtype=np.float32)


def batches(lengths, bs, shuffle, seed=0):
    """길이가 비슷한 샘플끼리 묶어 패딩 낭비를 줄인다 (학습 시엔 묶음 순서를 섞음)."""
    idx = list(range(len(lengths)))
    if not shuffle:
        idx.sort(key=lambda i: lengths[i])
        return [idx[i:i + bs] for i in range(0, len(idx), bs)]
    rng = random.Random(seed)
    rng.shuffle(idx)
    out = []
    for m in range(0, len(idx), bs * 50):
        chunk = sorted(idx[m:m + bs * 50], key=lambda i: lengths[i])
        out += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    rng.shuffle(out)
    return out


def class_f1(Y, D):
    return np.array([f1_score(Y[:, i], D[:, i], zero_division=0) for i in range(Y.shape[1])])


@torch.no_grad()
def predict(model, tok, enc, bs):
    model.eval()
    P = np.zeros((len(enc["input_ids"]), len(CLASSES)), dtype=np.float32)
    for b in batches([len(x) for x in enc["input_ids"]], bs, shuffle=False):
        x = tok.pad({"input_ids": [enc["input_ids"][i] for i in b]}, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            P[b] = torch.sigmoid(model(**x).logits.float()).cpu().numpy()
    return P


def train(args, hf_id, kind, sfx, cap, dtype, prepare=None):
    out = f"{BASE}/results/{kind}/{args.model}/seed{args.seed}"
    ckpt = f"{BASE}/ckpt/{args.model}/seed{args.seed}{sfx}"
    name = f"{args.model}/seed{args.seed}{sfx}"
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)

    tr, Y_tr = load("train")
    va, Y_va = load("val")

    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.padding_side = "right"  # 분류는 마지막 실제 토큰을 쓰므로 오른쪽 패딩
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lens = [len(x) for x in tok(tr.text.tolist())["input_ids"]]
    max_len = int(min(cap, math.ceil(np.percentile(lens, 99) / 64) * 64))
    enc_tr = tok(tr.text.tolist(), truncation=True, max_length=max_len)
    enc_va = tok(va.text.tolist(), truncation=True, max_length=max_len)
    print(f"[{name}] train {len(tr):,} / val {len(va):,} | 토큰 길이 p50 {np.median(lens):.0f} p99 {np.percentile(lens, 99):.0f} "
          f"max {max(lens)} -> max_len {max_len} (잘리는 train {np.mean(np.array(lens) > max_len) * 100:.1f}%)", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_id, num_labels=len(CLASSES), problem_type="multi_label_classification", dtype=dtype, device_map="cuda")
    model.config.pad_token_id = tok.pad_token_id
    if prepare:
        model = prepare(model)
    for p in model.parameters():  # 학습되는 가중치는 fp32로 둔다
        if p.requires_grad:
            p.data = p.data.float()

    pos = Y_tr.sum(0)
    power = {"balanced": 1.0, "sqrt": 0.5, "none": 0.0}[args.pos_weight]  # balanced는 TF-IDF class_weight와 같은 규칙
    pos_weight = torch.tensor(((len(Y_tr) - pos) / pos) ** power, dtype=torch.float32, device="cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    trainable = [p for p in model.parameters() if p.requires_grad]  # weight decay는 bias, LayerNorm 제외
    opt = torch.optim.AdamW([{"params": [p for p in trainable if p.ndim >= 2], "weight_decay": args.wd},
                             {"params": [p for p in trainable if p.ndim < 2], "weight_decay": 0.0}], lr=args.lr)
    steps = sum(math.ceil(len(batches(lens, args.bs, True, args.seed + e)) / args.grad_accum) for e in range(args.epochs))
    make_sched = get_linear_schedule_with_warmup if args.sched == "linear" else get_cosine_schedule_with_warmup
    sched = make_sched(opt, int(args.warmup * steps), steps)
    Yt = torch.tensor(Y_tr)

    history, t0, step, best = [], time.time(), 0, (-1.0, 0, None)
    step_rows, win = [], []
    for ep in range(args.epochs):
        model.train()
        run, bl = 0.0, batches([len(x) for x in enc_tr["input_ids"]], args.bs, True, args.seed + ep)
        for k, b in enumerate(bl):
            x = tok.pad({"input_ids": [enc_tr["input_ids"][i] for i in b]}, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**x).logits.float()
            loss = loss_fn(logits, Yt[b].cuda())
            (loss / args.grad_accum).backward()
            run += loss.item()
            win.append(loss.item())
            if (k + 1) % args.grad_accum == 0 or k + 1 == len(bl):
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                lr_now = sched.get_last_lr()[0]
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    step_rows.append({"step": step, "epoch": ep + 1, "train_loss": float(np.mean(win)), "lr": lr_now, "grad_norm": float(gn)})
                    win = []
            if k % 200 == 0:
                el = time.time() - t0
                print(f"  ep{ep + 1} {k}/{len(bl)} loss {run / (k + 1):.4f} | 경과 {el / 60:.1f}분, 남은 예상 {el / max(step, 1) * (steps - step) / 60:.1f}분", flush=True)
        P = predict(model, tok, enc_va, args.bs * 2)
        strict = class_f1(Y_va, (P >= 0.5).astype(int)).mean()
        Pc = np.clip(P, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(Y_va * np.log(Pc) + (1 - Y_va) * np.log(1 - Pc)))  # 가중치 없는 BCE (모델끼리 비교용)
        history.append({"epoch": ep + 1, "train_loss": run / len(bl), "val_loss": val_loss, "val_macro_f1_strict": strict,
                        "lr_end": sched.get_last_lr()[0]})
        print(f"== {name} epoch {ep + 1}: train loss {run / len(bl):.4f}, val loss {val_loss:.4f}, val macro-F1@0.5 {strict:.4f}", flush=True)
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(step_rows).to_csv(f"{out}/steps{sfx}.csv", index=False)  # epoch마다 저장
        pd.DataFrame(history).to_csv(f"{out}/history{sfx}.csv", index=False)
        if strict > best[0]:  # Val macro F1이 가장 높은 epoch만 남긴다
            best = (strict, ep + 1, P)
            model.save_pretrained(ckpt)

    P = best[2]
    print(f"Val로 고른 epoch: {best[1]} (macro-F1 {best[0]:.4f})", flush=True)
    for h in history:
        h["selected"] = h["epoch"] == best[1]
    pd.DataFrame(P, columns=CLASSES).assign(call_id=va.call_id.values).to_parquet(f"{out}/val_pred{sfx}.parquet")
    pd.DataFrame(history).to_csv(f"{out}/history{sfx}.csv", index=False)
    print(f"완료: 총 {(time.time() - t0) / 60:.1f}분", flush=True)


def summarize(kind):
    """시드별 Val 결과(0.5 기준, Val로 고른 epoch)와 시드 앙상블(확률 평균)."""
    R = f"{BASE}/results/{kind}"
    va, Y = load("val"); Y = Y.astype(int)
    rows, probs = [], {}
    for f in sorted(glob.glob(f"{R}/*/seed*/val_pred*.parquet")):
        m = re.fullmatch(r"([^/]+)/seed(\d+)/val_pred(_none|_balanced)?\.parquet", os.path.relpath(f, R))
        if m is None:
            continue
        model, seed, sfx = m.group(1), int(m.group(2)), m.group(3) or ""
        weight = sfx[1:] or "sqrt"
        P = pd.read_parquet(f).set_index("call_id").loc[va.call_id][CLASSES].values
        h = pd.read_csv(f"{R}/{model}/seed{seed}/history{sfx}.csv")
        ep = int(h.loc[h.selected, "epoch"].iloc[0])
        pr = P >= 0.5
        probs.setdefault((model, weight), []).append(P)
        rows.append(dict(model=model, weight=weight, seed=seed, epoch=ep, macro_f1=f1_score(Y, pr, average="macro", zero_division=0),
                         pred_over_true=pr.sum() / Y.sum(), **{c: f1_score(Y[:, i], pr[:, i], zero_division=0) for i, c in enumerate(CLASSES)}))
    df = pd.DataFrame(rows)
    for (model, weight), Ps in probs.items():
        pr = np.mean(Ps, 0) >= 0.5
        df.loc[len(df)] = dict(model=model, weight=weight, seed=-len(Ps), epoch=np.nan, macro_f1=f1_score(Y, pr, average="macro", zero_division=0),
                               pred_over_true=pr.sum() / Y.sum(), **{c: f1_score(Y[:, i], pr[:, i], zero_division=0) for i, c in enumerate(CLASSES)})
    df.to_csv(f"{R}/runs.csv", index=False, encoding="utf-8-sig")
    print(df.round(4).to_string())


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summarize("encoder")
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", choices=MODELS, required=True)
        ap.add_argument("--pos_weight", choices=["none", "balanced", "sqrt"], default="sqrt")
        ap.add_argument("--epochs", type=int, default=4)
        ap.add_argument("--seed", type=int, default=20261001)
        args = ap.parse_args()
        hf_id, args.lr, args.bs = MODELS[args.model]
        args.grad_accum, args.warmup, args.sched, args.wd = 1, 0.1, "linear", 0.01
        sfx = ("" if args.pos_weight == "sqrt" else f"_{args.pos_weight}") + ("" if args.epochs == 4 else f"_{args.epochs}epoch")
        train(args, hf_id, "encoder", sfx, cap=510, dtype=torch.float32)  # 전체 파인튜닝은 fp32 원본 가중치

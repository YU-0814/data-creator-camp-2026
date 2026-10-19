"""Linear probe: 사전학습 인코더를 고정한 채 층마다 통화 표현(패딩 제외 토큰 평균)을 뽑고, 그 위에 L2 LR을 학습해 Val에서 0.5 기준으로 평가한다."""
import os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer
from finetune_encoder_cls import BASE, CLASSES, MODELS, batches, load

FEAT = f"{BASE}/features/probe"
C = 0.5  # word_level.py TF-IDF + LR과 같은 C


@torch.no_grad()
def extract(key):
    tok = AutoTokenizer.from_pretrained(MODELS[key][0])
    model = AutoModel.from_pretrained(MODELS[key][0], dtype=torch.float16).cuda().eval()
    os.makedirs(FEAT, exist_ok=True)
    for split in ("train", "val"):
        df, _ = load(split)
        enc = tok(df.text.tolist(), truncation=True, max_length=510)["input_ids"]
        out = None
        for b in batches([len(x) for x in enc], 64, False):
            x = tok.pad({"input_ids": [enc[i] for i in b]}, return_tensors="pt").to("cuda")
            hs = model(**x, output_hidden_states=True).hidden_states
            m = x["attention_mask"].unsqueeze(-1).half()
            pooled = torch.stack([(h * m).sum(1) / m.sum(1) for h in hs], 1)
            if out is None:
                out = np.zeros((len(enc),) + tuple(pooled.shape[1:]), dtype=np.float16)
            out[b] = pooled.float().cpu().numpy().astype(np.float16)
        np.save(f"{FEAT}/{key}_{split}.npy", out)
        print(f"{key} {split} {out.shape}", flush=True)


def fit_lr(X, Y, pw):
    """증상별 LR 9개를 한 번에 학습한다. loss = sum BCE + ||W||²/(2C) (sklearn과 같은 형태), LBFGS."""
    W = torch.zeros(X.shape[1], Y.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(Y.shape[1], device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=1000, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ W + b, Y, pos_weight=pw, reduction="sum") + (W ** 2).sum() / (2 * C)
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


# 층마다 LR을 학습해 Val macro F1을 잰다.
def fit(key):
    _, Yt = load("train"); _, Yv = load("val")
    Ft, Fv = np.load(f"{FEAT}/{key}_train.npy"), np.load(f"{FEAT}/{key}_val.npy")
    Ytc = torch.tensor(Yt, device="cuda")
    pi = Yt.mean(0)
    weights = {"none": torch.ones(9, device="cuda"), "sqrt": torch.tensor(np.sqrt((1 - pi) / pi), dtype=torch.float32, device="cuda")}
    rows = []
    for layer in range(Ft.shape[1]):
        xt, xv = Ft[:, layer].astype(np.float32), Fv[:, layer].astype(np.float32)
        mu, sd = xt.mean(0), xt.std(0) + 1e-6
        Xt, Xv = torch.tensor((xt - mu) / sd, device="cuda"), torch.tensor((xv - mu) / sd, device="cuda")
        for wname, pw in weights.items():
            W, b = fit_lr(Xt, Ytc, pw)
            pred = (torch.sigmoid(Xv @ W + b) >= 0.5).cpu().numpy().astype(int)
            rows.append(dict(model=key, layer=layer, n_layers=Ft.shape[1] - 1, weight=wname,
                             macro_f1=f1_score(Yv, pred, average="macro", zero_division=0), pred_over_true=pred.sum() / Yv.sum(),
                             **{c: f1_score(Yv[:, i], pred[:, i], zero_division=0) for i, c in enumerate(CLASSES)}))
        print(key, layer, " ".join(f"{r['weight']} {r['macro_f1']:.4f}" for r in rows[-2:]), flush=True)
    os.makedirs(f"{BASE}/results/encoder/{key}", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{BASE}/results/encoder/{key}/linear_probe.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    mode, keys = sys.argv[1], sys.argv[2:]
    for k in keys:
        (extract if mode == "extract" else fit)(k)

"""짧은 발화 하나를 '구' 하나로 보고, 모델 표현에 '무슨 말인지'와 '목소리와 음향 성질'이 얼마나 담겼는지 층별 PWCCA로 잰다.
방법: Pasad et al. (ICASSP 2023; TACL 2024)의 층별 분석, PWCCA (Morcos et al., 2018).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnetse34v2 import SpeakerRoleNet
from train_resnetse34v2 import CACHE, EVAL_LEN
from train_ecapa_tdnn import EcapaRoleNet

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = f"{BASE}/features"
LABEL = f"{BASE}/../../data/Training/2.라벨링데이터/TL_서울_구급"
PRIVACY_ONLY = re.compile(r"[\s*.,?!~…]*(\[개인정보\][\s*.,?!~…]*)+")
PER_PHRASE, N_SPLITS, EPS = 60, 5, [1e-4, 1e-3, 1e-2, 1e-1]


# 2초 미만 목소리 발화에서 자주 나온 짧은 구를 고르고 구마다 60개를 뽑는다.
def sample():
    us = [u for j in sorted(glob.glob(f"{LABEL}/*.json")) for u in json.load(open(j))["utterances"]]
    y = np.array([u["speaker"] for u in us]); dur = np.array([(u["endAt"] - u["startAt"]) / 1000 for u in us])
    txt = [u["text"] or "" for u in us]
    voice = ~np.array([bool(PRIVACY_ONLY.fullmatch(t)) for t in txt])
    norm = np.array([re.sub(r"[\s.,?!~…*]", "", t) for t in txt])
    sub = np.load(f"{FEAT}/layers/hubert_base_en_pretrained/ids.npy")
    insub = np.zeros(len(us), bool); insub[sub] = True
    n = np.char.str_len(norm)
    pool = np.where(insub & voice & (dur < 2) & (n >= 1) & (n <= 8))[0]
    vc = pd.Series(norm[pool]).value_counts(); phrases = vc[vc >= PER_PHRASE].index
    rng = np.random.default_rng(0)
    ids = np.sort(np.concatenate([rng.choice(pool[norm[pool] == p], PER_PHRASE, replace=False) for p in phrases]))
    pid = pd.Categorical(norm[ids], categories=list(phrases)).codes
    return ids, pid, list(phrases), y


def hubert(tag, ids):
    sub = np.load(f"{FEAT}/layers/{tag}/ids.npy"); pos = {u: k for k, u in enumerate(sub)}
    p = np.array([pos[u] for u in ids]); o = np.argsort(p)
    x = np.load(f"{FEAT}/layers/{tag}/train.npy", mmap_mode="r")[p[o]]
    out = np.empty_like(x); out[o] = x
    return out.astype(np.float32)  # (n, 13, 768)


def voxceleb_cnn(ids, y):
    parts = sorted(glob.glob(f"{FEAT}/resnetse34v2_frozen/train_part*.npz"))
    emb = np.zeros((len(y), 512), np.float32)
    for f in parts:
        z = np.load(f); emb[z["idx"]] = z["emb"]
    e = np.load(f"{FEAT}/ecapa_train.npz", allow_pickle=True)
    assert (e["speaker"] == y).all()
    return emb[ids][:, None], e["emb"][ids][:, None].astype(np.float32)


@torch.inference_mode()
def finetuned_cnn(ids, device):
    """평가와 같은 처리로 분류 층 직전 임베딩을 뽑는다 (ResNet: 3초 10구간 평균, ECAPA: 발화 전체). 시드 10 체크포인트."""
    index = np.load(f"{CACHE}/train.index.npz"); audio = np.memmap(f"{CACHE}/train.int16.bin", dtype=np.int16, mode="r")
    waves = [np.asarray(audio[index["offsets"][i]:index["offsets"][i] + index["lengths"][i]], dtype=np.float32) / 32768.0 for i in ids]
    ck = torch.load(f"{BASE}/ckpt/resnetse34v2/finetuned/seed10/best.pt", map_location="cpu")
    res = SpeakerRoleNet(); res.load_state_dict(ck["model"]); res = res.to(device).eval()
    ck = torch.load(f"{BASE}/ckpt/ecapa_tdnn/finetuned/seed10/best.pt", map_location="cpu")
    eca = EcapaRoleNet(); eca.load_state_dict(ck["model"]); eca = eca.to(device).eval()
    r_out, e_out = [], []
    for a in waves:
        w = np.pad(a, (0, EVAL_LEN - len(a) + 1), "wrap") if len(a) <= EVAL_LEN else a
        x = torch.from_numpy(np.stack([w[int(s):int(s) + EVAL_LEN] for s in np.linspace(0, len(w) - EVAL_LEN, num=10)])).to(device)
        r_out.append(res.__S__(torchaudio.functional.resample(x, 8000, 16000)).mean(0).cpu().numpy())
        wav = torchaudio.functional.resample(torch.from_numpy(a)[None].to(device), 8000, 16000)
        lens = torch.ones(1, device=device); f = eca.norm(eca.fbank(wav), lens)
        e_out.append(eca.embedding(f, lens).squeeze().cpu().numpy())
    return np.stack(r_out)[:, None], np.stack(e_out)[:, None]


def fit_stats(X, Y):
    """train 공분산의 eigendecomposition을 한 번만 해 두고, regularization 계수를 바꿀 때는 eigenvalue만 옮긴다."""
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my; n = len(X)
    wx, Vx = np.linalg.eigh(Xc.T @ Xc / (n - 1)); wy, Vy = np.linalg.eigh(Yc.T @ Yc / (n - 1))
    return mx, my, wx, Vx, wy, Vy, Xc.T @ Yc / (n - 1)


def pwcca(st, Xte, Yte, ex, ey):
    """train에서 구한 CCA 방향으로 test의 canonical correlation과 PWCCA 가중치를 잰다 (svcca compute_pwcca처럼 차원이 적은 쪽으로 가중)."""
    mx, my, wx, Vx, wy, Vy, Sxy = st
    Ax = Vx @ np.diag(1 / np.sqrt(np.clip(wx, 0, None) + ex * wx.mean())) @ Vx.T
    Ay = Vy @ np.diag(1 / np.sqrt(np.clip(wy, 0, None) + ey * wy.mean())) @ Vy.T
    U, s, Vt = np.linalg.svd(Ax @ Sxy @ Ay, full_matrices=False)
    k = min(len(wx), len(wy))
    Hx, Hy = (Xte - mx) @ Ax @ U[:, :k], (Yte - my) @ Ay @ Vt.T[:, :k]
    Hx, Hy = Hx - Hx.mean(0), Hy - Hy.mean(0)
    rho = np.abs((Hx * Hy).sum(0) / (np.linalg.norm(Hx, axis=0) * np.linalg.norm(Hy, axis=0) + 1e-12))
    H, A = (Hx, Xte - mx) if len(wx) <= len(wy) else (Hy, Yte - my)
    Q, _ = np.linalg.qr(H)
    w = np.abs(Q.T @ A).sum(1); w = w / w.sum()
    return float((w * rho).sum())


def cca_runs(X, Y):
    """무작위 8:1:1 분할 5번. regularization 계수(x, y)는 dev에서 고른다."""
    out = []
    for r in range(N_SPLITS):
        p = np.random.default_rng(100 + r).permutation(len(X)); a, b = int(.8 * len(p)), int(.9 * len(p))
        tr, dv, te = p[:a], p[a:b], p[b:]
        st = fit_stats(X[tr], Y[tr])
        best = max((pwcca(st, X[dv], Y[dv], ex, ey), ex, ey) for ex in EPS for ey in EPS)
        out.append(pwcca(st, X[te], Y[te], best[1], best[2]))
    return np.mean(out), np.min(out), np.max(out)


def main():
    ids, pid, phrases, y = sample()
    print(f"표본: 구 {len(phrases)}개 × {PER_PHRASE} = {len(ids):,}발화. 앞 10개 구: {phrases[:10]}", flush=True)
    onehot = np.eye(len(phrases))[pid]
    eg = pd.read_parquet(f"{FEAT}/egemaps/train.parquet")
    assert (eg["speaker"].values == y).all()
    G = eg.drop(columns=["speaker", "call_id"]).values[ids]; ok = ~np.isnan(G).any(1)
    G = (G - G[ok].mean(0)) / (G[ok].std(0) + 1e-8)
    print(f"eGeMAPS 결측 없는 표본: {ok.mean():.1%}", flush=True)

    reps = {"HuBERT-base 영어 (사전학습)": hubert("hubert_base_en_pretrained", ids), "HuBERT-base 한국어 (사전학습)": hubert("hubert_base_ko_pretrained", ids),
            "HuBERT-base 영어 (파인튜닝)": hubert("hubert_base_en_finetuned", ids), "HuBERT-base 한국어 (파인튜닝)": hubert("hubert_base_ko_finetuned", ids)}
    reps["ResNetSE34V2 (VoxCeleb)"], reps["ECAPA-TDNN (VoxCeleb)"] = voxceleb_cnn(ids, y)
    reps["ResNetSE34V2 (파인튜닝)"], reps["ECAPA-TDNN (파인튜닝)"] = finetuned_cnn(ids, torch.device("cuda"))

    cca = []
    for name, R in reps.items():
        for l in range(R.shape[1]):
            X = R[:, l].astype(np.float64)
            m, lo, hi = cca_runs(X, onehot); cca.append((name, l, "구", m, lo, hi))
            m2, lo2, hi2 = cca_runs(X[ok], G[ok]); cca.append((name, l, "eGeMAPS", m2, lo2, hi2))
            print(f"{name} 층 {l}: CCA-구 {m:.3f}  CCA-eGeMAPS {m2:.3f}", flush=True)
    os.makedirs(f"{BASE}/results/cca", exist_ok=True)
    pd.DataFrame(cca, columns=["표현", "층", "성질", "PWCCA", "최소", "최대"]).to_csv(f"{BASE}/results/cca/pwcca.csv", index=False, encoding="utf-8-sig")
    print("완료", flush=True)


if __name__ == "__main__":
    main()

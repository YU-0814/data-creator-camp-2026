"""VoxCeleb 사전학습 CNN(ResNetSE34V2, ECAPA-TDNN)을 고정한 채 발화 임베딩 위의 분류 층만 학습한다.
가중치: voxceleb_trainer baseline_v2_smproto.model, HF speechbrain/spkrec-ecapa-voxceleb.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnetse34v2 import SpeakerRoleNet
from train_resnetse34v2 import CachedCrops, EVAL_LEN

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = f"{BASE}/features/resnetse34v2_frozen"
INIT = f"{BASE}/pretrained/baseline_v2_smproto.model"
ECAPA = f"{BASE}/features/ecapa_{{}}.npz"


@torch.inference_mode()
def extract(split, shard, n_shards, start=None, end=None, suffix=""):
    ds = CachedCrops(split, EVAL_LEN, evalmode=True)
    ids = np.array_split(np.arange(len(ds)), n_shards)[shard] if start is None else np.arange(start, end)
    loader = DataLoader(Subset(ds, ids), batch_size=64, num_workers=10, pin_memory=True)
    model = SpeakerRoleNet()
    state = torch.load(INIT, map_location="cpu")
    model.load_state_dict({k: v for k, v in state.items() if k.startswith("__S__.")}, strict=False)
    enc = model.__S__.cuda().eval()
    embs, labs, idx = [], [], []
    for x, y, i in loader:
        b, k, n = x.shape
        wav = torchaudio.functional.resample(x.view(b * k, n).cuda(non_blocking=True), 8000, 16000)
        embs.append(enc(wav).view(b, k, -1).mean(1).float().cpu().numpy().astype(np.float16))
        labs.append(y.numpy()); idx.append(i.numpy())
        if len(idx) % 200 == 0:
            print(f"[{split} {shard}/{n_shards}] {sum(map(len, idx)):,}/{len(ids):,}", flush=True)
    os.makedirs(FEAT, exist_ok=True)
    tag = f"{split}{'' if n_shards == 1 else f'_part{shard}{suffix}'}"
    np.savez(f"{FEAT}/{tag}.npz", emb=np.concatenate(embs), label=np.concatenate(labs), idx=np.concatenate(idx))
    print(f"[{split} {shard}/{n_shards}] 완료", flush=True)


def load(model, split):
    if model == "ecapa_tdnn":
        z = np.load(ECAPA.format("val" if split == "validation" else "train"), allow_pickle=True)
        return z["emb"].astype(np.float32), z["speaker"].astype(np.int64)
    parts = sorted(glob.glob(f"{FEAT}/{split}_part*.npz")) or [f"{FEAT}/{split}.npz"]
    zs = [np.load(p) for p in parts]
    idx = np.concatenate([z["idx"] for z in zs])
    assert len(np.unique(idx)) == len(idx) == idx.max() + 1, "조각이 겹치거나 빠짐"
    order = np.argsort(idx)
    return (np.concatenate([z["emb"] for z in zs]).astype(np.float32)[order], np.concatenate([z["label"] for z in zs]).astype(np.int64)[order])


# 고정한 임베딩 위에 분류 층만 시드별로 학습한다.
def probe(model):
    xtr, ytr = load(model, "train"); xva, yva = load(model, "validation")
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-5
    xtr, xva = [torch.from_numpy((x - mu) / sd).cuda() for x in (xtr, xva)]
    ytr, yva = torch.from_numpy(ytr).cuda(), torch.from_numpy(yva).cuda()
    print(f"[{model}] train {tuple(xtr.shape)} val {tuple(xva.shape)}", flush=True)
    rows = []
    for seed in (10, 11, 12):
        torch.manual_seed(seed)
        head = torch.nn.Linear(xtr.shape[1], 2).cuda()
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        g = torch.Generator(device="cuda").manual_seed(seed)
        hist, steps, step = [], [], 0
        for epoch in range(1, 11):
            perm = torch.randperm(len(ytr), device="cuda", generator=g)
            loss_sum = correct = seen = 0
            for s in range(0, len(ytr), 1024):
                b = perm[s:s + 1024]
                out = head(xtr[b]); loss = torch.nn.functional.cross_entropy(out, ytr[b])
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
                loss_sum += loss.item() * len(b); correct += (out.argmax(1) == ytr[b]).sum().item(); seen += len(b)
                if step % 100 == 0:
                    steps.append({"step": step, "train_loss": loss.item()})
            with torch.no_grad():
                va = (head(xva).argmax(1) == yva).float().mean().item()
                vl = torch.nn.functional.cross_entropy(head(xva), yva).item()
            hist.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
                         "validation_loss": vl, "validation_accuracy_0_5": va})
        h = pd.DataFrame(hist)
        res = f"{BASE}/results/{model}/frozen/seed{seed}"
        os.makedirs(res, exist_ok=True)
        h.to_csv(f"{res}/history.csv", index=False)
        pd.DataFrame(steps).to_csv(f"{res}/steps.csv", index=False)
        rows.append({"seed": seed, "best": h.validation_accuracy_0_5.max() * 100, "best_epoch": int(h.epoch[h.validation_accuracy_0_5.idxmax()]),
                     "last": h.validation_accuracy_0_5.iloc[-1] * 100})
        print(f"[{model} seed {seed}] best {rows[-1]['best']:.2f} (epoch {rows[-1]['best_epoch']}), last {rows[-1]['last']:.2f}", flush=True)
    r = pd.DataFrame(rows)
    print(f"[{model}] best {r.best.mean():.2f} ± {r.best.std(ddof=1):.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "probe"])
    ap.add_argument("--split", choices=["train", "validation"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--model", choices=["resnetse34v2", "ecapa_tdnn"])
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    extract(a.split, a.shard, a.n_shards, a.start, a.end, a.suffix) if a.cmd == "extract" else probe(a.model)

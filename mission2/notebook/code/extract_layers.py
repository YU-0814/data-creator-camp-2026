"""HuBERT(사전학습 그대로 또는 파인튜닝 후)를 고정한 채 Train 발화마다 모든 층 출력의 시간 평균을 뽑는다.
가중치(HF): facebook/hubert-base-ls960, team-lucid/hubert-base-korean
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoFeatureExtractor, AutoModel

from train_hubert import BASE, MODELS, CachedUtterances, make_collate

TRAIN_SUBSET = 300_000
BUDGET = 128 * 2 * 8000  # 배치당 (최대 길이 × 발화 수) 상한, 8kHz 샘플 기준


def batches(lengths):
    """길이순으로 정렬해 패딩을 줄이고, 긴 발화일수록 배치를 작게 묶는다."""
    order, out, i = np.argsort(lengths, kind="stable"), [], 0
    while i < len(order):
        bs = max(1, min(128, BUDGET // max(int(lengths[order[min(i + 127, len(order) - 1)]]), 1)))
        out.append(order[i:i + bs].tolist()); i += bs
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hubert_base_en", "hubert_base_ko"], required=True)
    ap.add_argument("--ckpt", default="", help="풀 파인튜닝한 가중치 폴더 (주면 그 가중치의 층 출력을 뽑는다)")
    args = ap.parse_args()
    out = f"{BASE}/features/layers/{args.model}_{'finetuned' if args.ckpt else 'pretrained'}"
    os.makedirs(out, exist_ok=True)

    ds = CachedUtterances("train", train=False)
    ids = np.sort(np.random.default_rng(0).choice(len(ds), TRAIN_SUBSET, replace=False))
    sub = Subset(ds, ids)
    fe = AutoFeatureExtractor.from_pretrained(MODELS[args.model])
    loader = DataLoader(sub, batch_sampler=batches(ds.lengths[ids]), num_workers=12, collate_fn=make_collate(fe), pin_memory=True)

    model = AutoModel.from_pretrained(args.ckpt or MODELS[args.model]).cuda().eval()  # 분류 헤드는 버리고 backbone만 불러온다
    n_layers, dim = model.config.num_hidden_layers + 1, model.config.hidden_size
    feats = np.lib.format.open_memmap(f"{out}/train.npy", mode="w+", dtype=np.float16, shape=(len(ids), n_layers, dim))
    pos = {u: k for k, u in enumerate(ids)}  # 원래 발화 번호 → 저장 위치
    done = 0
    for inputs, _, idx in loader:
        inputs = {k: v.cuda(non_blocking=True) for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(**inputs, output_hidden_states=True).hidden_states  # (층 수) × (배치, 프레임, 차원)
        T = hs[0].shape[1]
        # 파형 길이 → CNN 출력 프레임 수
        n16 = torch.tensor([int(n) * 2 for n in ds.lengths[idx.numpy()]]).clamp(min=800).cuda()
        nf = model._get_feat_extract_output_lengths(n16).clamp(max=T)
        valid = torch.arange(T, device="cuda")[None] < nf[:, None]
        w = valid.float().unsqueeze(-1)
        pooled = torch.stack([(h.float() * w).sum(1) / w.sum(1) for h in hs], 1)  # (배치, 층 수, 차원)
        feats[[pos[int(u)] for u in idx]] = pooled.cpu().numpy().astype(np.float16)
        done += len(idx)
        if done % 20000 < len(idx):
            print(f"[{args.model}] {done:,}/{len(ids):,}", flush=True)
    feats.flush()
    np.save(f"{out}/ids.npy", ids)
    print(f"[{args.model}] 완료 {feats.shape}", flush=True)


if __name__ == "__main__":
    main()

"""보정 head 학습 (4-1): 고정한 LLM의 증상 logit을 받아, 답의 기대 IoU가 커지도록 logit을 보정하는 MLP를 학습함."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD_SEEDS = (0, 1, 2)
EPOCHS, BATCH_SIZE, LR = 8, 4096, 1e-3


# 한 분할의 모든 순간(통화의 발화 조각 하나하나)을 통화 순서대로 읽음
class Moments:
    def __init__(self, folder, split):
        index = np.load(f"{folder}/{split}_index.npz")
        self.n = index["n"]
        self.call = np.repeat(np.arange(len(self.n)), self.n)  # 순간마다 통화 번호
        self.logit = torch.from_numpy(np.load(f"{folder}/{split}_logits.npy").astype(np.float32))
        self.t = torch.from_numpy(np.concatenate([np.arange(1, k + 1) for k in self.n]))
        self.label = torch.from_numpy(index["Y"].astype(np.float32)[self.call])
        self.weight = torch.from_numpy((1.0 / self.n[self.call] / len(self.n)).astype(np.float32))  # 4-1 채점과 같은 무게


# model.py의 IoUHead와 같음
class IoUHead(nn.Module):
    def __init__(self, n_class=9, width=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_class + 1, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, logit, t):
        n_class = logit.shape[1]
        sorted_logit, order = logit.sort(1, descending=True)
        rank = order.argsort(1)  # 증상마다 자기 logit의 순위
        own = F.one_hot(rank, n_class).bool()
        others = sorted_logit[:, None, :].expand(-1, n_class, -1)[~own].reshape(len(logit), n_class, n_class - 1)
        log_t = (torch.log(t.float()) / 4)[:, None, None].expand(-1, n_class, 1)
        return logit + self.mlp(torch.cat([logit[..., None], others, log_t], 2)).squeeze(2)


# 증상을 확률 q로 따로따로 고를 때 답의 기대 IoU (순간마다)
def expected_iou(q, label):
    n_class = q.shape[1]
    wrong_count = torch.zeros(len(q), n_class + 1, dtype=q.dtype, device=q.device)  # 오답 수가 0, 1, ..., 9개일 확률
    wrong_count[:, 0] = 1
    for c in range(n_class):
        pick_wrong = (q[:, c] * (1 - label[:, c]))[:, None]  # 정답이 아닌 증상 c를 고를 확률
        wrong_count = wrong_count * (1 - pick_wrong) + F.pad(wrong_count, (1, 0))[:, :-1] * pick_wrong
    counts = torch.arange(n_class + 1, dtype=q.dtype, device=q.device)
    return (q * label).sum(1) * (wrong_count / (label.sum(1, keepdim=True) + counts)).sum(1)


# head들의 보정한 logit 평균
@torch.no_grad()
def corrected_logit(heads, data):
    return torch.stack([head(data.logit, data.t) for head in heads]).mean(0).numpy()


# 4-1 점수 (score.py와 같은 식)
def score_4_1(answers, data):
    labels = data.label.numpy().astype(bool)
    iou = (answers & labels).sum(1) / (answers | labels).sum(1)
    return float((np.bincount(data.call, iou) / data.n).mean())


# head 하나를 학습하고 epoch마다 train loss와 Val 4-1을 기록
def fit(train, val, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = IoUHead()
    nn.init.zeros_(head.mlp[2].weight)
    nn.init.zeros_(head.mlp[2].bias)
    optimizer = torch.optim.Adam(head.parameters(), lr=LR)
    n_moments = len(train.t)
    history = []
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for batch in np.array_split(rng.permutation(n_moments), n_moments // BATCH_SIZE):
            batch = torch.from_numpy(batch)
            q = torch.sigmoid(head(train.logit[batch], train.t[batch]))
            weight = train.weight[batch]
            loss = ((1 - expected_iou(q, train.label[batch])) * weight).sum() / weight.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_4_1": score_4_1(corrected_logit([head], val) >= 0, val)})
        print(f"  head 시드 {seed} epoch {epoch}: train loss {history[-1]['train_loss']:.4f}, val 4-1 {history[-1]['val_4_1']:.4f}", flush=True)
    return head, history


def main(args):
    torch.set_num_threads(16)
    name = f"per_piece/{args.model}/{args.run}"
    features, result_dir = f"{BASE}/features/{name}", f"{BASE}/results/{name}"
    os.makedirs(result_dir, exist_ok=True)
    started = time.time()
    train, val = Moments(features, "train"), Moments(features, "val")
    heads, histories = [], []
    for seed in HEAD_SEEDS:
        head, history = fit(train, val, seed)
        heads.append(head)
        histories.append({"seed": seed, "epochs": history})
    torch.save([head.state_dict() for head in heads], f"{result_dir}/iou_head.pt")
    before, after = val.logit.numpy() >= 0, corrected_logit(heads, val) >= 0
    result = {"val_4_1_before": score_4_1(before, val), "val_4_1": score_4_1(after, val),
              "empty_rate_before": float((~before).all(1).mean()), "empty_rate": float((~after).all(1).mean()), "heads": histories}
    with open(f"{result_dir}/iou_head.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"[{name}] val 4-1 {result['val_4_1_before']:.4f} → {result['val_4_1']:.4f} | 무응답 {result['empty_rate_before']:.3f} → {result['empty_rate']:.3f} "
          f"({(time.time() - started) / 60:.1f}분)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="kanana")
    parser.add_argument("--run", default="seed_ensemble", help="seed<시드> 또는 seed_ensemble")
    main(parser.parse_args())

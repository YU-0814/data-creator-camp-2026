"""중단 head 학습 (4-2): 고정한 LLM의 출력으로 발화 조각마다 중단 확률을 내는 MLP를 학습함."""
import argparse
import copy
import functools
import json
import os
import time

import numpy as np
import torch
from torch import nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (20261001, 20261002, 20261003)
HEAD_SEED = {20261001: 1, 20261002: 2, 20261003: 3}  # head 초기값과 묶음 순서의 시드
INPUTS = {"prob": False, "hidden": True}  # 입력 이름: 은닉 상태를 넣는지
ALPHAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MAX_EPOCHS, PATIENCE, BATCH_SIZE, LR = 100, 30, 256, 1e-3
EPSILON, T = 10.0, 25.0
MIN_STOP_PIECE = 5  # 5번째 발화 조각부터 중단 가능
INIT_BIAS = -20.0


# 한 분할의 발화 조각 특징을 GPU에 올림. 조각은 통화 순서대로 이어 붙어 있고, 통화 i의 조각은 start[i]번부터 n[i]개.
class Pieces:
    def __init__(self, folder, split, load_hidden=True):
        logit = np.load(f"{folder}/{split}_logits.npy")
        index = np.load(f"{folder}/{split}_index.npz")
        self.n = index["n"].astype(int)
        self.labels = index["Y"].astype(bool)
        self.start = np.r_[0, np.cumsum(self.n)[:-1]]
        prob = 1 / (1 + np.exp(-logit.astype(np.float64)))
        self.prob_by_call = np.split(prob, np.cumsum(self.n)[:-1])
        y = index["Y"].astype(np.float32)[np.repeat(np.arange(len(self.n)), self.n)]  # 조각마다 그 통화의 정답
        t = np.concatenate([np.arange(1, k + 1) for k in self.n])
        bce = -(y * np.log(np.clip(prob, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - prob, 1e-12, 1))).sum(1)
        acc = (y * prob + (1 - y) * (1 - prob)).mean(1)
        self.prob = torch.tensor(prob, dtype=torch.float32, device="cuda")
        self.log_t = torch.tensor(np.log(t), dtype=torch.float32, device="cuda")
        self.bce = torch.tensor(bce, dtype=torch.float32, device="cuda")
        self.acc = torch.tensor(acc, dtype=torch.float32, device="cuda")
        self.hidden = torch.from_numpy(np.load(f"{folder}/{split}_h.npy")).cuda() if load_hidden else None

    # 통화 묶음을 (통화 수, 최대 조각 수) 모양으로 펼침: 조각 번호, 실제 조각인지, 마지막 조각인지, 중단을 정할 수 있는 조각인지
    def batch(self, calls):
        length = torch.tensor(self.n[calls], device="cuda")[:, None]
        position = torch.arange(int(length.max()), device="cuda")[None]
        valid = position < length
        last = position == length - 1
        can_stop = valid & (position >= MIN_STOP_PIECE - 1) & ~last
        piece = torch.tensor(self.start[calls], device="cuda")[:, None] + position
        piece = torch.where(valid, piece, torch.zeros_like(piece))  # 패딩 칸은 valid로 걸러짐
        return piece, valid, last, can_stop


# 중단 head. use_hidden이 False면 은닉 상태 없이 증상 확률과 log t만 입력. 끝 bias는 init_bias 근처에서 시작.
class StopHead(nn.Module):
    def __init__(self, use_hidden, init_bias=INIT_BIAS, hidden_size=4096, n_class=9, width=32):
        super().__init__()
        self.register_buffer("prob_mean", torch.zeros(n_class))  # Train에서 구한 표준화 값
        self.register_buffer("prob_std", torch.ones(n_class))
        self.register_buffer("log_t_mean", torch.zeros(()))
        self.register_buffer("log_t_std", torch.ones(()))
        self.norm = nn.LayerNorm(hidden_size) if use_hidden else None
        self.mlp = nn.Sequential(nn.Linear((hidden_size if use_hidden else 0) + n_class + 1, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.normal_(self.mlp[2].bias, mean=init_bias, std=0.1)

    def set_standardization(self, train):
        self.prob_mean.copy_(train.prob.mean(0))
        self.prob_std.copy_(train.prob.std(0) + 1e-6)
        self.log_t_mean.copy_(train.log_t.mean())
        self.log_t_std.copy_(train.log_t.std() + 1e-6)

    def forward(self, hidden, prob, log_t):
        prob = (prob - self.prob_mean) / self.prob_std
        log_t = (log_t - self.log_t_mean) / self.log_t_std
        features = [prob, log_t[..., None]]
        if self.norm is not None:
            features.insert(0, self.norm(hidden))
        return torch.sigmoid(self.mlp(torch.cat(features, -1))).squeeze(-1)

    # 묶음의 모든 조각에서 중단 확률 d_t를 반환 (통화 수, 조각 수)
    def stop_probs(self, data, piece):
        hidden = data.hidden[piece].float() if self.norm is not None else None
        return self(hidden, data.prob[piece], data.log_t[piece])


# 조각마다의 중단 확률 d를 처음 그 조각에서 중단할 확률로 바꿈 (5번째 조각 전에는 중단 불가, 마지막 조각에서는 반드시 중단)
def first_stop_distribution(d, valid, last, can_stop):
    d = torch.where(last, torch.ones_like(d), torch.where(can_stop, d, torch.zeros_like(d)))
    log_continue = torch.log((1 - d).clamp_min(1e-6))
    log_reach = torch.cumsum(log_continue, 1) - log_continue  # t 전까지 중단하지 않았을 확률의 log
    return d * torch.exp(log_reach) * valid


# 통화 묶음의 ELECTS 손실 합과 중단 확률 d_t를 반환
def elects_loss(head, data, calls, alpha):
    piece, valid, last, can_stop = data.batch(calls)
    d = head.stop_probs(data, piece)
    weight = (first_stop_distribution(d, valid, last, can_stop) + EPSILON / T) * valid
    position = torch.arange(piece.shape[1], device="cuda")[None].float()  # 0부터 센 조각 번호 (t - 1)
    earliness_reward = (1 - position / T).clamp_min(0)
    per_call = alpha * (weight * data.bce[piece]).sum(1) - (1 - alpha) * (weight * data.acc[piece] * earliness_reward).sum(1)
    return per_call.sum(), d


# 분할 전체의 통화 평균 손실과 통화별 중단 확률 d_t
@torch.no_grad()
def predict(head, data, alpha, chunk=512):
    head.eval()
    total, d_by_call = 0.0, []
    for i in range(0, len(data.n), chunk):
        calls = np.arange(i, min(i + chunk, len(data.n)))
        loss, d = elects_loss(head, data, calls, alpha)
        total += loss
        d = d.cpu().numpy()
        d_by_call += [d[row, :data.n[call]] for row, call in enumerate(calls)]
    return float(total / len(data.n)), d_by_call


# 통화별 중단 조각(1부터): 5번째 조각부터 마지막 조각 전까지 처음 d_t >= 0.5인 조각, 없으면 마지막 조각
def stop_pieces(d_by_call, n):
    stops = n.copy()
    for i, d in enumerate(d_by_call):
        hits = np.flatnonzero(d[MIN_STOP_PIECE - 1:n[i] - 1] >= 0.5)
        if len(hits):
            stops[i] = hits[0] + MIN_STOP_PIECE
    return stops


# 4-2 점수 (score.py와 같은 식). (4-2, Macro F1, 조기판단력)을 반환.
def score_4_2(prob_by_call, labels, stops):
    answers = np.array([prob[stop - 1] >= 0.5 for prob, stop in zip(prob_by_call, stops)])
    tp = (answers & labels).sum(0)
    fp = (answers & ~labels).sum(0)
    fn = (~answers & labels).sum(0)
    f1 = np.mean(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0))
    earliness = np.mean([0.5 + 0.5 * max(0.0, 1 - max(stop, 5) / len(prob)) for prob, stop in zip(prob_by_call, stops)])
    return f1 * earliness, f1, earliness


# head 하나를 학습해 Val 손실이 가장 낮은 epoch의 가중치를 선택. epoch마다 train loss, val loss, Val 4-2를 기록.
def fit(make_head, train, val, alpha, seed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = make_head()
    head.set_standardization(train)
    head.cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.0)
    n_batches = int(np.ceil(len(train.n) / BATCH_SIZE))
    best_loss, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        head.train()
        started = time.time()
        losses = []
        for calls in np.array_split(rng.permutation(len(train.n)), n_batches):
            loss = elects_loss(head, train, np.sort(calls), alpha)[0] / len(calls)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_loss, d_by_call = predict(head, val, alpha)
        stops = stop_pieces(d_by_call, val.n)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
               "val_4_2": float(score_4_2(val.prob_by_call, val.labels, stops)[0]),
               "val_mean_stop": float(stops.mean()), "val_never_stop_pct": float((stops == val.n).mean() * 100)}
        history.append(row)
        log(f"    epoch {epoch:3d} train loss {row['train_loss']:+.5f} | val loss {val_loss:+.5f} 4-2 {row['val_4_2']:.4f} "
            f"평균 중단 {row['val_mean_stop']:.1f} 끝까지 {row['val_never_stop_pct']:.1f}% ({time.time() - started:.1f}s)")
        if val_loss < best_loss - 1e-7:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(head.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    head.load_state_dict(best_state)
    stops = stop_pieces(predict(head, train, alpha)[1], train.n)
    record = {"alpha": alpha, "best_epoch": best_epoch, "train_never_stop_pct": float((stops == train.n).mean() * 100),
              "train_mean_stop": float(stops.mean()), "history": history}
    return head, record


# 끝 bias -20 (ELECTS)에서 학습하고, Train 통화의 99% 넘게 끝까지 중단하지 않으면 0에서 다시 학습해 그 head를 사용
def fit_with_retry(head_class, train, val, alpha, seed, log):
    records = {}
    for init_bias in (INIT_BIAS, 0.0):
        head, record = fit(functools.partial(head_class, init_bias=init_bias), train, val, alpha, seed, log)
        records[f"bias{init_bias:g}"] = record
        log(f"  끝 bias {init_bias:g}에서 시작: 고른 epoch {record['best_epoch']}, Train에서 끝까지 중단하지 않은 통화 {record['train_never_stop_pct']:.1f}%, "
            f"Train 평균 중단 {record['train_mean_stop']:.1f}")
        if record["train_never_stop_pct"] <= 99:
            break
    return head, records


# LLM 시드 하나의 특징으로 입력 두 가지(prob, hidden)와 alpha마다 head를 학습
def train(model_name, seed):
    features = f"{BASE}/features/per_piece/{model_name}/seed{seed}"
    ckpt = f"{BASE}/ckpt/stop_head/{model_name}/seed{seed}"
    result = f"{BASE}/results/stop_head/{model_name}_seed{seed}"
    os.makedirs(ckpt, exist_ok=True)
    os.makedirs(os.path.dirname(result), exist_ok=True)
    log_file = open(f"{result}.log", "w")

    def log(line):
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    started = time.time()
    train_data, val_data = Pieces(features, "train"), Pieces(features, "val")
    log(f"[{model_name} 시드 {seed}] Train {len(train_data.n):,}통, Val {len(val_data.n):,}통")
    records = {}
    for input_name, use_hidden in INPUTS.items():
        for alpha in ALPHAS:
            name = f"{input_name}_a{alpha}"
            log(f"  {name}")
            head, records[name] = fit_with_retry(functools.partial(StopHead, use_hidden), train_data, val_data, alpha, HEAD_SEED[seed], log)
            torch.save(head.state_dict(), f"{ckpt}/{name}.pt")
            with open(f"{result}.json", "w") as f:
                json.dump(records, f, ensure_ascii=False, indent=1)
    log(f"[{model_name} 시드 {seed}] 완료 {(time.time() - started) / 60:.1f}분")


# Val 4-2: 시드마다 그 시드의 head, 시드 앙상블에는 시드별 head 3개의 중단 확률 평균. alpha는 Val 4-2가 가장 높은 것을 선택.
@torch.no_grad()
def evaluate(model_name):
    features = f"{BASE}/features/per_piece/{model_name}"
    ckpt = f"{BASE}/ckpt/stop_head/{model_name}"
    results, val_stops = {}, {}
    runs = [(f"seed{seed}", (seed,)) for seed in SEEDS] + [("seed_ensemble", SEEDS)]
    for run, head_seeds in runs:
        val = Pieces(f"{features}/{run}", "val")
        results[run] = {}
        for input_name, use_hidden in INPUTS.items():
            best = None
            for alpha in ALPHAS:
                d_by_head = []
                for seed in head_seeds:
                    head = StopHead(use_hidden).cuda()
                    head.load_state_dict(torch.load(f"{ckpt}/seed{seed}/{input_name}_a{alpha}.pt"))
                    d_by_head.append(predict(head, val, alpha)[1])
                d_by_call = [np.mean([d[i] for d in d_by_head], 0) for i in range(len(val.n))]
                stops = stop_pieces(d_by_call, val.n)
                score, f1, earliness = score_4_2(val.prob_by_call, val.labels, stops)
                if best is None or score > best["val_4_2"]:
                    best = {"alpha": alpha, "val_4_2": float(score), "macro_f1": float(f1), "earliness": float(earliness),
                            "mean_stop": float(stops.mean()), "stops": stops}
            val_stops[f"{run}_{input_name}"] = best.pop("stops")
            results[run][input_name] = best
            print(f"[{model_name} {run}] {input_name}: alpha {best['alpha']}, Val 4-2 {best['val_4_2']:.4f} "
                  f"(Macro F1 {best['macro_f1']:.4f}, 조기판단력 {best['earliness']:.4f}), 평균 중단 {best['mean_stop']:.1f}", flush=True)
        del val
        torch.cuda.empty_cache()
    os.makedirs(f"{BASE}/results/stop_head", exist_ok=True)
    with open(f"{BASE}/results/stop_head/{model_name}.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    np.savez(f"{BASE}/results/stop_head/{model_name}_val_stops.npz", **val_stops)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "eval"])
    parser.add_argument("--model", default="kanana")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = parser.parse_args()
    if args.command == "train":
        train(args.model, args.seed)
    else:
        evaluate(args.model)

"""분석: 은닉 상태에서 지연이 유리한 순간을 맞히는 방향 하나(지연 점수)를 구하고, 중단 head가 그 방향을 쓰는지 확인함."""
import argparse
import copy
import json
import os

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from train_stop_head import BASE, HEAD_SEED, INIT_BIAS, MIN_STOP_PIECE, SEEDS, Pieces, StopHead, fit_with_retry, predict, score_4_2, stop_pieces

RIDGE = 0.1  # 손으로 정한 값
N_CONTROLS = 5
ADD_ALPHAS = (0.2, 0.3)  # A가 고른 값과 C가 고른 값
CHUNK = 65536


# 중단 head (확률)의 입력에 지연 점수 하나를 더한 head (B)
class DelayScoreHead(StopHead):
    def __init__(self, init_bias=INIT_BIAS, n_class=9, width=32):
        super().__init__(use_hidden=False, init_bias=init_bias)
        self.register_buffer("score_mean", torch.zeros(()))
        self.register_buffer("score_std", torch.ones(()))
        self.mlp = nn.Sequential(nn.Linear(n_class + 2, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.normal_(self.mlp[2].bias, mean=init_bias, std=0.1)

    def set_standardization(self, train):
        super().set_standardization(train)
        self.score_mean.copy_(train.delay_score.mean())
        self.score_std.copy_(train.delay_score.std() + 1e-6)

    def stop_probs(self, data, piece):
        prob = (data.prob[piece] - self.prob_mean) / self.prob_std
        log_t = (data.log_t[piece] - self.log_t_mean) / self.log_t_std
        score = (data.delay_score[piece] - self.score_mean) / self.score_std
        return torch.sigmoid(self.mlp(torch.cat([prob, log_t[..., None], score[..., None]], -1))).squeeze(-1)


# 1 라벨: 순간마다 지연이 유리한지 여부 (그 순간보다 중단을 미루는 쪽이 4-2가 큰지). 정답과 통화 길이를 쓰는 분석용 라벨
def delay_labels(prob_by_call, labels, n):
    answers = [prob >= 0.5 for prob in prob_by_call]
    candidates = [np.arange(min(MIN_STOP_PIECE, k), k + 1) for k in n]  # 통화별로 중단할 수 있는 조각 (1부터)
    earliness = [0.5 + 0.5 * np.maximum(0, 1 - np.maximum(c, 5) / k) for c, k in zip(candidates, n)]
    stops = np.minimum(n, 11)  # 시작: 모든 통화를 11번째 조각에서 중단
    current = np.array([answers[i][stops[i] - 1] for i in range(len(n))])
    tp = (current & labels).sum(0).astype(float)
    fp = (current & ~labels).sum(0).astype(float)
    fn = (~current & labels).sum(0).astype(float)
    earliness_sum = sum(e[stop - c[0]] for e, stop, c in zip(earliness, stops, candidates))

    # 통화 i의 중단 조각만 바꿀 때의 4-2 (후보 조각마다)
    def scores_if_moved(i):
        now, moved, gold = answers[i][stops[i] - 1], answers[i][candidates[i] - 1], labels[i]
        tp_i = tp - (now & gold) + (moved & gold)
        fp_i = fp - (now & ~gold) + (moved & ~gold)
        fn_i = fn - (~now & gold) + (~moved & gold)
        denominator = 2 * tp_i + fp_i + fn_i
        f1 = np.where(denominator > 0, 2 * tp_i / np.maximum(denominator, 1), 0).mean(1)
        return f1 * (earliness_sum - earliness[i][stops[i] - candidates[i][0]] + earliness[i]) / len(n)

    for _ in range(50):  # 한 바퀴 동안 아무것도 안 바뀌면 종료
        n_moved = 0
        for i in range(len(n)):
            best = candidates[i][int(np.argmax(scores_if_moved(i)))]
            if best != stops[i]:
                now, new, gold = answers[i][stops[i] - 1], answers[i][best - 1], labels[i]
                tp += (new & gold).astype(float) - (now & gold)
                fp += (new & ~gold).astype(float) - (now & ~gold)
                fn += (~new & gold).astype(float) - (~now & gold)
                earliness_sum += earliness[i][best - candidates[i][0]] - earliness[i][stops[i] - candidates[i][0]]
                stops[i] = best
                n_moved += 1
        if n_moved == 0:
            break

    label_by_call = []
    for i, k in enumerate(n):
        scores = scores_if_moved(i)
        best_later = np.r_[np.maximum.accumulate(scores[::-1])[::-1][1:], -np.inf]  # 이후 조각에서 중단할 때 가장 큰 4-2
        label = np.zeros(k, np.float32)
        label[candidates[i] - 1] = best_later > scores + 1e-12
        label_by_call.append(label)
    return np.concatenate(label_by_call)


# 한 분할에서 확률 정보 [logit 9개, log t] (순간 수, 10)과 중단할 수 있는 순간인지 (순간 수,)를 반환
def prob_features(folder, split, n):
    logit = np.load(f"{folder}/{split}_logits.npy").astype(np.float32)
    log_t = np.log(np.concatenate([np.arange(1, k + 1) for k in n])).astype(np.float32)
    can_stop = np.concatenate([(np.arange(k) >= MIN_STOP_PIECE - 1) & (np.arange(k) < k - 1) for k in n])
    return np.c_[logit, log_t], can_stop


# 확률 정보에 상수 1을 붙여 GPU에 올림 (순간 수, 11)
def with_ones(features):
    return torch.tensor(np.c_[features, np.ones(len(features), np.float32)], dtype=torch.float64, device="cuda")


# 순간 번호 묶음마다 확률 정보를 뺀 은닉 상태를 반환 (float64)
def residual_chunks(data, basis, coefficient, moments):
    for i in range(0, len(moments), CHUNK):
        chunk = moments[i:i + CHUNK]
        yield chunk, data.hidden[chunk].double() - basis[chunk] @ coefficient


# 2 제거: 은닉 상태에서 확률 정보를 빼는 계수 (11, 4096). Train의 중단할 수 있는 순간에서 최소제곱으로 구함.
def fit_prob_removal(data, basis, moments):
    cross = torch.zeros(basis.shape[1], data.hidden.shape[1], dtype=torch.float64, device="cuda")
    for i in range(0, len(moments), CHUNK):
        chunk = moments[i:i + CHUNK]
        cross += basis[chunk].T @ data.hidden[chunk].double()
    return torch.linalg.solve(basis[moments].T @ basis[moments], cross)


# 3 방향: 확률 정보를 뺀 은닉 상태로 목표들(순간 수, 목표 수)을 ridge 회귀한 가중치 (4096, 목표 수)
def fit_directions(data, basis, coefficient, moments, targets):
    size = data.hidden.shape[1]
    gram = torch.zeros(size, size, dtype=torch.float64, device="cuda")
    cross = torch.zeros(size, targets.shape[1], dtype=torch.float64, device="cuda")
    for chunk, residual in residual_chunks(data, basis, coefficient, moments):
        gram += residual.T @ residual
        cross += residual.T @ targets[chunk]
    weights = torch.linalg.solve(gram + RIDGE * gram.diagonal().mean() * torch.eye(size, dtype=torch.float64, device="cuda"), cross)
    return weights / weights.norm(dim=0)


# 모든 순간에서 방향마다의 값 (순간 수, 방향 수)
def direction_values(data, basis, coefficient, weights):
    moments = torch.arange(len(basis), device="cuda")
    return torch.cat([residual @ weights for _, residual in residual_chunks(data, basis, coefficient, moments)])


# 방향의 값을 은닉 상태에서 지울 때 쓰는 계수 (4096, 방향 수). Train의 중단할 수 있는 순간에서 구함.
def erase_coefficients(data, values, moments):
    hidden_sum = torch.zeros(data.hidden.shape[1], dtype=torch.float64, device="cuda")
    cross = torch.zeros(data.hidden.shape[1], values.shape[1], dtype=torch.float64, device="cuda")
    for i in range(0, len(moments), CHUNK):
        chunk = moments[i:i + CHUNK]
        hidden = data.hidden[chunk].double()
        hidden_sum += hidden.sum(0)
        cross += hidden.T @ values[chunk]
    value_mean = values[moments].mean(0)
    covariance = cross / len(moments) - torch.outer(hidden_sum / len(moments), value_mean)
    return covariance / values[moments].var(0, unbiased=False)


# head로 Val을 채점: (4-2, 통화별 중단 조각)
def val_score(head, val, alpha):
    stops = stop_pieces(predict(head, val, alpha)[1], val.n)
    return float(score_4_2(val.prob_by_call, val.labels, stops)[0]), stops


def main(args):
    features = f"{BASE}/features/per_piece/{args.model}/seed{args.seed}"
    ckpt = f"{BASE}/ckpt/stop_head/{args.model}/seed{args.seed}"
    result = f"{BASE}/results/delay_score/{args.model}_seed{args.seed}"
    os.makedirs(os.path.dirname(result), exist_ok=True)
    with open(f"{BASE}/results/stop_head/{args.model}.json") as f:
        chosen = json.load(f)[f"seed{args.seed}"]  # 입력마다 Val에서 고른 alpha
    train, val = Pieces(features, "train"), Pieces(features, "val")

    # 1 라벨
    train_label = delay_labels(train.prob_by_call, train.labels, train.n)
    val_label = delay_labels(val.prob_by_call, val.labels, val.n)

    # 2 제거
    train_features, train_can_stop = prob_features(features, "train", train.n)
    val_features, val_can_stop = prob_features(features, "val", val.n)
    booster = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(train_features[train_can_stop], train_label[train_can_stop])
    train_rest = train_label - booster.predict(train_features)  # 라벨에서 확률로 알 수 있는 부분을 뺀 나머지
    val_rest = val_label - booster.predict(val_features)
    train_rest = train_rest - train_rest[train_can_stop].mean()
    train_basis, val_basis = with_ones(train_features), with_ones(val_features)
    train_moments = torch.tensor(np.flatnonzero(train_can_stop), device="cuda")
    coefficient = fit_prob_removal(train, train_basis, train_moments)

    # 3 방향: 첫 열은 라벨의 나머지, 뒤의 열들은 그것을 순간끼리 무작위로 섞은 대조 목표
    rng = np.random.default_rng(HEAD_SEED[args.seed])
    targets = np.zeros((len(train_rest), 1 + N_CONTROLS))
    targets[:, 0] = train_rest
    for k in range(1, 1 + N_CONTROLS):
        targets[train_can_stop, k] = rng.permutation(train_rest[train_can_stop])
    weights = fit_directions(train, train_basis, coefficient, train_moments, torch.tensor(targets, device="cuda"))
    train_values = direction_values(train, train_basis, coefficient, weights)
    val_values = direction_values(val, val_basis, coefficient, weights)
    train.delay_score, val.delay_score = train_values[:, 0].float().contiguous(), val_values[:, 0].float().contiguous()
    read = [float(np.corrcoef(val_values[:, k].cpu().numpy()[val_can_stop], val_rest[val_can_stop])[0, 1]) for k in range(1 + N_CONTROLS)]
    print(f"지연이 유리한 순간의 비율 Val {val_label[val_can_stop].mean():.3f} | Val에서 라벨의 나머지와의 상관: 지연 점수 {read[0]:+.3f}, 대조 {np.mean(read[1:]):+.3f}", flush=True)

    # 4 확인: A, C는 학습해 둔 head
    scores, stops = {}, {}
    for row, input_name in (("A", "prob"), ("C", "hidden")):
        head = StopHead(input_name == "hidden").cuda()
        head.load_state_dict(torch.load(f"{ckpt}/{input_name}_a{chosen[input_name]['alpha']}.pt"))
        scores[row], stops[row] = val_score(head, val, chosen[input_name]["alpha"])
        if row == "C":
            hidden_head, hidden_alpha = head, chosen[input_name]["alpha"]

    # B: A의 입력에 지연 점수를 더해 다시 학습하고, alpha는 Val 4-2로 선택
    added = {}
    for alpha in ADD_ALPHAS:
        head, added[alpha] = fit_with_retry(DelayScoreHead, train, val, alpha, HEAD_SEED[args.seed], print)
        score, stop = val_score(head, val, alpha)
        print(f"B alpha {alpha}: Val 4-2 {score:.4f}", flush=True)
        if "B" not in scores or score > scores["B"]:
            scores["B"], stops["B"], added_alpha = score, stop, alpha

    # D, E: C의 은닉 상태 입력에서 방향의 값을 지움
    erase = erase_coefficients(train, train_values, train_moments)
    erased_scores = []
    for k in range(1 + N_CONTROLS):
        erased = copy.copy(val)
        erased.hidden = val.hidden.float() - (val_values[:, k:k + 1] * erase[:, k]).float()
        score, stop = val_score(hidden_head, erased, hidden_alpha)
        erased_scores.append(score)
        if k == 0:
            scores["D"], stops["D"] = score, stop
    scores["E"] = erased_scores[1:]
    print(" | ".join(f"{row} {np.mean(score):.4f}" for row, score in sorted(scores.items())), flush=True)

    with open(f"{result}.json", "w") as f:
        json.dump({"val_4_2": scores, "added_alpha": added_alpha, "added_training": {str(alpha): record for alpha, record in added.items()},
                   "label_rate_val": float(val_label[val_can_stop].mean()), "read": read[0], "read_control": read[1:]}, f, ensure_ascii=False, indent=1)
    delay_score = val.delay_score.cpu().numpy()
    delay_score = (delay_score - delay_score[val_can_stop].mean()) / delay_score[val_can_stop].std()  # Val의 중단할 수 있는 순간에서 표준화
    np.savez(f"{result}.npz", delay_score=delay_score.astype(np.float32), label=val_label, can_stop=val_can_stop, **{f"stops_{row}": stop for row, stop in stops.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="kanana")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    main(parser.parse_args())

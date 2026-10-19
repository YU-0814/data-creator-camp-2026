"""ResNetSE34V2로 신고자(1)/119대원(0)을 분류하도록 공식 코드(clovaai/voxceleb_trainer)의 기본 설정으로 학습한다.
처음부터 학습하거나, voxceleb_trainer 공개 VoxCeleb2 사전학습 가중치(baseline_v2_smproto.model)에서 파인튜닝한다.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnetse34v2 import SpeakerRoleNet

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = f"{BASE}/audio_cache"
TRAIN_LEN = (200 * 160 + 240) // 2  # max_frames 200 → 16kHz 32240샘플 = 8kHz 16120샘플 (약 2초)
EVAL_LEN = (300 * 160 + 240) // 2   # eval_frames 300 → 8kHz 24120샘플 (약 3초)
MAX_EPOCH, PATIENCE = 30, 5


class CachedCrops(Dataset):
    """voxceleb_trainer loadWAV와 같은 자르기: 짧으면 wrap으로 반복해 늘리고, 학습은 무작위 1구간, 평가는 등간격 10구간."""

    def __init__(self, split, n_samples, evalmode, num_eval=10):
        index = np.load(f"{CACHE}/{split}.index.npz")
        self.offsets, self.lengths, self.labels = index["offsets"], index["lengths"], index["labels"].astype(np.int64)
        self.path, self.n, self.evalmode, self.num_eval = f"{CACHE}/{split}.int16.bin", n_samples, evalmode, num_eval
        self.audio = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.audio is None:
            self.audio = np.memmap(self.path, dtype=np.int16, mode="r")
        a = np.asarray(self.audio[self.offsets[i]:self.offsets[i] + self.lengths[i]], dtype=np.float32) / 32768.0
        if len(a) <= self.n:
            a = np.pad(a, (0, self.n - len(a) + 1), "wrap")
        starts = np.linspace(0, len(a) - self.n, num=self.num_eval) if self.evalmode else [int(random.random() * (len(a) - self.n))]
        return torch.from_numpy(np.stack([a[int(s):int(s) + self.n] for s in starts])), self.labels[i], i


def nll(p, y):
    """P(라벨 1)과 정답으로 2클래스 cross entropy를 계산한다."""
    return float(-np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1)).mean())


@torch.inference_mode()
def predict(model, loader, device):
    """10구간 각각의 P(신고자)를 평균한다."""
    model.eval()
    ids, labels, probs = [], [], []
    for x, y, i in loader:
        b, k, n = x.shape
        wav = torchaudio.functional.resample(x.view(b * k, n).to(device), 8000, 16000)
        p = torch.softmax(model(wav), 1)[:, 1].view(b, k).mean(1)
        ids.append(i.numpy()); labels.append(y.numpy()); probs.append(p.cpu().numpy())
    return np.concatenate(ids), np.concatenate(labels), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="", help="사전학습 가중치 (voxceleb_trainer .model), 비우면 처음부터")
    ap.add_argument("--seed", type=int, default=10, help="공식 기본 10")
    args = ap.parse_args()
    name = f"resnetse34v2/{'finetuned' if args.init else 'scratch'}/seed{args.seed}"
    res, ck = f"{BASE}/results/{name}", f"{BASE}/ckpt/{name}"
    os.makedirs(res, exist_ok=True); os.makedirs(ck, exist_ok=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model = SpeakerRoleNet()
    if args.init:  # 화자 분류 층은 버리고 임베딩 모델만 가져온다
        state = torch.load(args.init, map_location="cpu")
        missing, _ = model.load_state_dict({k: v for k, v in state.items() if k.startswith("__S__.")}, strict=False)
        assert set(missing) == {"fc.weight", "fc.bias"}, missing
        print(f"사전학습 가중치 로드: {args.init} (새로 학습하는 층: {missing})", flush=True)
    model = model.to(device)

    train = CachedCrops("train", TRAIN_LEN, evalmode=False)
    valid = CachedCrops("validation", EVAL_LEN, evalmode=True)
    train_loader = DataLoader(train, batch_size=200, shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                              persistent_workers=True, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    valid_loader = DataLoader(valid, batch_size=100, shuffle=False, num_workers=10, pin_memory=True, persistent_workers=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)  # 공식: 10 epoch마다 ×0.95
    criterion = nn.CrossEntropyLoss()

    history, steps, best, stale, global_step = [], [], -1.0, 0, 0
    for epoch in range(1, MAX_EPOCH + 1):
        model.train(); t0 = time.time(); loss_sum = 0.0; correct = seen = 0
        lr = optimizer.param_groups[0]["lr"]; win_loss = 0.0; win_correct = win_seen = 0
        for step, (x, y, _) in enumerate(train_loader, 1):
            wav = torchaudio.functional.resample(x[:, 0].to(device, non_blocking=True), 8000, 16000)
            y = y.to(device, non_blocking=True)
            logits = model(wav)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            global_step += 1; log_now = step % 100 == 0 or step == len(train_loader)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))) if log_now else None  # 기록용 grad norm (clip 안 함)
            optimizer.step()
            n_correct = int((logits.argmax(1) == y).sum())
            loss_sum += float(loss.detach()) * len(y); correct += n_correct; seen += len(y)
            win_loss += float(loss.detach()) * len(y); win_correct += n_correct; win_seen += len(y)
            if log_now:
                steps.append({"step": global_step, "epoch": epoch, "train_loss": win_loss / win_seen, "train_accuracy": win_correct / win_seen,
                              "learning_rate": lr, "grad_norm": grad_norm, "minutes": (time.time() - t0) / 60})
                pd.DataFrame(steps).to_csv(f"{res}/steps.csv", index=False)
                win_loss = 0.0; win_correct = win_seen = 0
            if step % 500 == 0 or step == 1:
                print(f"[{name}] epoch {epoch} step {step}/{len(train_loader)} loss {loss_sum / seen:.4f} acc {correct / seen:.4f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        scheduler.step()
        ids, val_y, p = predict(model, valid_loader, device)
        acc = float(((p >= 0.5) == val_y).mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
                        "validation_loss": nll(p, val_y), "validation_accuracy_0_5": acc, "learning_rate": lr, "minutes": (time.time() - t0) / 60})
        pd.DataFrame(history).to_csv(f"{res}/history.csv", index=False)
        print(f"[{name}] epoch {epoch}: train acc {correct / seen:.4f}, val acc {acc:.4f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        if acc > best:
            best, stale = acc, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation_accuracy": acc, "args": vars(args)}, f"{ck}/best.pt")
            np.savez(f"{res}/val_pred.npz", utterance_id=ids, label=val_y, probability=p)
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    print(f"[{name}] 완료: 최고 val 정확도 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()

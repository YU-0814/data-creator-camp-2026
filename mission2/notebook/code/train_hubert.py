"""HuBERT로 신고자(1)/119대원(0)을 분류하도록 파인튜닝한다.
가중치(HF): facebook/hubert-base-ls960, team-lucid/hubert-base-korean, team-lucid/hubert-large-korean
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = f"{BASE}/audio_cache"
MODELS = {"hubert_base_en": "facebook/hubert-base-ls960", "hubert_base_ko": "team-lucid/hubert-base-korean",
          "hubert_large_ko": "team-lucid/hubert-large-korean"}
MAX_SECONDS = 20
LR, WARMUP, ACCUM, EPOCHS = 1e-5, 500, 4, 3
MONITOR_EVERY = 80000 // (8 * ACCUM)  # 학습 발화 8만 개마다 Val 5000발화로 평가한다 (학습 곡선용)


class CachedUtterances(Dataset):
    """캐시에서 발화 파형(8kHz)을 읽는다. 학습은 20초 초과 시 무작위 20초, 평가는 전체."""

    def __init__(self, split, train):
        index = np.load(f"{CACHE}/{split}.index.npz")
        self.offsets, self.lengths, self.labels = index["offsets"], index["lengths"], index["labels"].astype(np.int64)
        self.path, self.train, self.audio = f"{CACHE}/{split}.int16.bin", train, None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.audio is None:
            self.audio = np.memmap(self.path, dtype=np.int16, mode="r")
        a = np.asarray(self.audio[self.offsets[i]:self.offsets[i] + self.lengths[i]], dtype=np.float32) / 32768.0
        n = MAX_SECONDS * 8000
        if self.train and len(a) > n:
            off = random.randint(0, len(a) - n - 1)
            a = a[off:off + n]
        return a, self.labels[i], i


class LengthGroupedBatches(torch.utils.data.Sampler):
    """길이가 비슷한 발화끼리 배치를 묶는다. 학습은 매 epoch 무작위로 섞은 뒤 배치 50개 묶음 안에서 길이순 정렬하고
    배치 순서를 다시 섞는다(마지막 불완전 배치는 버림). 평가는 전체를 길이순으로 묶는다."""

    def __init__(self, lengths, batch_size, shuffle, seed=0):
        self.lengths, self.bs, self.shuffle, self.seed, self.epoch = np.asarray(lengths), batch_size, shuffle, seed, 0

    def __iter__(self):
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            return iter([order[i:i + self.bs].tolist() for i in range(0, len(order), self.bs)])
        rng = np.random.default_rng(self.seed + self.epoch); self.epoch += 1
        idx, mega = rng.permutation(len(self.lengths)), self.bs * 50
        order = np.concatenate([c[np.argsort(-self.lengths[c], kind="stable")] for c in (idx[s:s + mega] for s in range(0, len(idx), mega))])
        batches = [order[i:i + self.bs].tolist() for i in range(0, len(order) - self.bs + 1, self.bs)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.lengths) // self.bs if self.shuffle else -(-len(self.lengths) // self.bs)


def make_collate(fe):
    def collate(batch):
        waves, labels, ids = zip(*batch)
        wav16 = [torchaudio.functional.resample(torch.from_numpy(w), 8000, 16000).numpy() for w in waves]
        # 50ms보다 짧은 발화는 0으로 채운다
        wav16 = [np.pad(w, (0, max(0, 800 - len(w)))) for w in wav16]
        feats = fe(wav16, sampling_rate=16000, padding=True, return_attention_mask=fe.return_attention_mask, return_tensors="pt")  # 체크포인트 설정대로
        inputs = {k: feats[k] for k in ("input_values", "attention_mask") if k in feats}
        return inputs, torch.tensor(labels), torch.tensor(ids)
    return collate


def load_model(name):
    model = AutoModelForAudioClassification.from_pretrained(MODELS[name], num_labels=2, mask_time_prob=0.0, layerdrop=0.0, hidden_dropout=0.0,
                                                            attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0)
    model.freeze_feature_encoder()
    return model


def nll(p, y):
    """P(라벨 1)과 정답으로 2클래스 cross entropy를 계산한다."""
    return float(-np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1)).mean())


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    ids, labels, probs = [], [], []
    for inputs, y, i in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**inputs).logits
        ids.append(i.numpy()); labels.append(y.numpy()); probs.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(ids), np.concatenate(labels), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seed", type=int, default=42, help="Trainer 기본 42")
    args = ap.parse_args()
    device = torch.device("cuda")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    name = f"{args.model}/seed{args.seed}"
    res, ck = f"{BASE}/results/{name}", f"{BASE}/ckpt/{name}"
    os.makedirs(res, exist_ok=True); os.makedirs(ck, exist_ok=True)

    fe = AutoFeatureExtractor.from_pretrained(MODELS[args.model])
    collate = make_collate(fe)
    train = CachedUtterances("train", train=True)
    valid = CachedUtterances("validation", train=False)
    monitor = torch.utils.data.Subset(valid, np.sort(np.random.default_rng(0).choice(len(valid), 5000, replace=False)))
    kw = dict(num_workers=8, collate_fn=collate, pin_memory=True)
    # 길이가 비슷한 발화끼리 묶어 패딩을 줄인다
    train_loader = DataLoader(train, batch_sampler=LengthGroupedBatches(np.minimum(train.lengths, MAX_SECONDS * 8000), 8, True, args.seed),
                              persistent_workers=True, **kw)
    valid_loader = DataLoader(valid, batch_sampler=LengthGroupedBatches(valid.lengths, 16, False), **kw)
    monitor_loader = DataLoader(monitor, batch_sampler=LengthGroupedBatches(valid.lengths[monitor.indices], 16, False), **kw)

    model = load_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    total = len(train_loader) // ACCUM * EPOCHS  # optimizer step 수
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: s / WARMUP if s < WARMUP else max(0.0, (total - s) / (total - WARMUP)))  # 선형 warmup → 선형 감소

    history, steps, best, step = [], [], -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); loss_sum = 0.0; correct = seen = 0; win_loss = 0.0; win_correct = win_seen = 0
        for micro, (inputs, y, _) in enumerate(train_loader, 1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**inputs).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), y)
            (loss / ACCUM).backward()
            n_correct = int((logits.argmax(1) == y).sum())
            loss_sum += float(loss.detach()) * len(y); correct += n_correct; seen += len(y)
            win_loss += float(loss.detach()) * len(y); win_correct += n_correct; win_seen += len(y)
            if micro % ACCUM:
                continue
            lr = optimizer.param_groups[0]["lr"]
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); scheduler.step(); step += 1
            optimizer.zero_grad(set_to_none=True)
            if step % 500 == 0:
                row = {"step": step, "epoch": epoch, "train_loss": win_loss / win_seen, "train_accuracy": win_correct / win_seen,
                       "learning_rate": lr, "grad_norm": float(grad_norm), "minutes": (time.time() - t0) / 60}
                if step % MONITOR_EVERY == 0:
                    _, my, mp = predict(model, monitor_loader, device); model.train()
                    row.update(monitor_loss=nll(mp, my), monitor_accuracy_0_5=float(((mp >= 0.5) == my).mean()))
                steps.append(row); pd.DataFrame(steps).to_csv(f"{res}/steps.csv", index=False)
                win_loss = 0.0; win_correct = win_seen = 0
            if step % 500 == 0 or step == 1:
                print(f"[{name}] epoch {epoch} step {step}/{total} loss {loss_sum / seen:.4f} acc {correct / seen:.4f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        ids, val_y, p = predict(model, valid_loader, device)
        acc = float(((p >= 0.5) == val_y).mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
                        "validation_loss": nll(p, val_y), "validation_accuracy_0_5": acc, "minutes": (time.time() - t0) / 60})
        pd.DataFrame(history).to_csv(f"{res}/history.csv", index=False)
        print(f"[{name}] epoch {epoch}: train acc {correct / seen:.4f}, val acc {acc:.4f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        if acc > best:
            best = acc
            model.save_pretrained(f"{ck}/best")
            np.savez(f"{res}/val_pred.npz", utterance_id=ids, label=val_y, probability=p)
    print(f"[{name}] 완료: 최고 val 정확도 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()

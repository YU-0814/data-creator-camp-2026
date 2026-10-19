"""ECAPA-TDNN(SpeechBrain 구현)으로 신고자(1)/119대원(0)을 분류하도록 학습한다.
처음부터 학습하거나, VoxCeleb 사전학습 가중치(HF speechbrain/spkrec-ecapa-voxceleb)에서 파인튜닝한다.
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
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_resnetse34v2 import CachedCrops, nll
from train_hubert import CachedUtterances

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = f"{BASE}/pretrained/ecapa/embedding_model.ckpt"
TRAIN_LEN, BATCH, EPOCHS = 2 * 8000, 128, 19  # 8kHz 2초, 논문 배치, epochs = 학습률 한 주기


class EcapaRoleNet(nn.Module):
    def __init__(self):
        super().__init__()
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization
        self.fbank = Fbank(n_mels=80)
        self.norm = InputNormalization(norm_type="sentence", std_norm=False)
        self.embedding = ECAPA_TDNN(80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                                    attention_channels=128, lin_neurons=192)
        self.fc = nn.Linear(192, 2)

    def forward(self, wav, lengths=None):
        lengths = torch.ones(len(wav), device=wav.device) if lengths is None else lengths
        x = self.norm(self.fbank(wav), lengths)
        return self.fc(self.embedding(x, lengths).squeeze(1))


def collate_full(batch):
    """발화 전체를 배치 안 최대 길이로 0 패딩하고 상대 길이를 함께 낸다 (ECAPA 평가용)."""
    waves, labels, ids = zip(*batch)
    n = max(len(w) for w in waves)
    x = torch.zeros(len(waves), n)
    for k, w in enumerate(waves):
        x[k, :len(w)] = torch.from_numpy(w)
    return x, torch.tensor([len(w) / n for w in waves]), torch.tensor(labels), torch.tensor(ids)


@torch.inference_mode()
def predict_full(model, loader, device):
    model.eval()
    ids, labels, probs = [], [], []
    for x, rel, y, i in loader:
        wav = torchaudio.functional.resample(x.to(device), 8000, 16000)
        p = torch.softmax(model(wav, rel.to(device)), 1)[:, 1]
        ids.append(i.numpy()); labels.append(y.numpy()); probs.append(p.cpu().numpy())
    return np.concatenate(ids), np.concatenate(labels), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", type=int, choices=[0, 1], default=0)
    ap.add_argument("--seed", type=int, default=10)
    args = ap.parse_args()
    name = f"ecapa_tdnn/{'finetuned' if args.pretrained else 'scratch'}/seed{args.seed}"
    res, ck = f"{BASE}/results/{name}", f"{BASE}/ckpt/{name}"
    os.makedirs(res, exist_ok=True); os.makedirs(ck, exist_ok=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model = EcapaRoleNet()
    if args.pretrained:  # 화자 분류 층은 버리고 임베딩 모델만 가져온다
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        print("사전학습 가중치 로드:", WEIGHTS, model.embedding.load_state_dict(state), flush=True)
    model = model.to(device)

    train = CachedCrops("train", TRAIN_LEN, evalmode=False)
    train_loader = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                              persistent_workers=True, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    valid = CachedUtterances("validation", train=False)
    valid_loader = DataLoader(valid, batch_size=64, collate_fn=collate_full, shuffle=False, num_workers=10, pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=2e-5)
    scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=1e-8, max_lr=1e-3, step_size_up=65000, mode="triangular2", cycle_momentum=False)
    print(f"[{name}] {EPOCHS} epoch × {len(train_loader)} step (배치 {BATCH})", flush=True)

    history, steps, best, global_step = [], [], -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); loss_sum = 0.0; correct = seen = 0
        lr_epoch = optimizer.param_groups[0]["lr"]; win_loss = 0.0; win_correct = win_seen = 0
        for step, (x, y, _) in enumerate(train_loader, 1):
            wav = torchaudio.functional.resample(x[:, 0].to(device, non_blocking=True), 8000, 16000)
            y = y.to(device, non_blocking=True)
            logits = model(wav)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            n_correct = int((logits.argmax(1) == y).sum())
            loss_sum += float(loss.detach()) * len(y); correct += n_correct; seen += len(y)
            win_loss += float(loss.detach()) * len(y); win_correct += n_correct; win_seen += len(y)
            global_step += 1
            log_now = step % 500 == 0 or step == len(train_loader)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))) if log_now else None  # 기록용 grad norm (clip 안 함)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            if log_now:
                steps.append({"step": global_step, "epoch": epoch, "train_loss": win_loss / win_seen, "train_accuracy": win_correct / win_seen,
                              "learning_rate": lr, "grad_norm": grad_norm, "minutes": (time.time() - t0) / 60})
                pd.DataFrame(steps).to_csv(f"{res}/steps.csv", index=False)
                win_loss = 0.0; win_correct = win_seen = 0
            if step % 1000 == 0 or step == 1:
                print(f"[{name}] epoch {epoch} step {step}/{len(train_loader)} loss {loss_sum / seen:.4f} acc {correct / seen:.4f} lr {lr:.2e} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        ids, val_y, p = predict_full(model, valid_loader, device)
        acc = float(((p >= 0.5) == val_y).mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen, "validation_loss": nll(p, val_y),
                        "validation_accuracy_0_5": acc, "learning_rate": lr_epoch, "minutes": (time.time() - t0) / 60})
        pd.DataFrame(history).to_csv(f"{res}/history.csv", index=False)
        print(f"[{name}] epoch {epoch}: train acc {correct / seen:.4f}, val acc {acc:.4f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation_accuracy": acc, "args": vars(args)}, f"{ck}/best.pt")
            np.savez(f"{res}/val_pred.npz", utterance_id=ids, label=val_y, probability=p)
    print(f"[{name}] 완료: 최고 val 정확도 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()

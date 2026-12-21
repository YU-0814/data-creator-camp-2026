"""발화 조각별 학습: LLM에 LoRA를 붙여 발화 조각 끝마다 통화의 9개 증상 라벨을 맞히게 학습함."""
import argparse
import glob
import json
import math
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = {  # 데이터 폴더(--data_dir) 안의 라벨 폴더
    "train": "Training/2.라벨링데이터/TL_서울_구급",
    "val":   "Validation/2.라벨링데이터/VL_서울_구급",
}
CLASSES = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
MODELS = {
    "kanana":     "kakaocorp/kanana-1.5-8b-base",
    "ax31_light": "skt/A.X-3.1-Light",
    "hcx_omni":   f"{BASE}/pretrained/hcx_omni8b_text",  # HyperCLOVAX-SEED-Omni-8B에서 텍스트 LLM만 떼어 낸 가중치
}
LORA_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
INIT_SEED = 20261001  # 초기값은 모든 시드에서 같음 (시드는 데이터 순서와 dropout만 바꿈)
EPOCHS, LR, BATCH_SIZE, GRAD_ACCUM, WARMUP = 2, 1e-4, 4, 4, 0.05
LOG_EVERY = 50  # steps.csv에 남기는 간격
WHITESPACE = re.compile(r"\s+")


# 통화마다 발화 조각(시작 시각 순서)과 9개 증상 라벨을 읽음
def load_calls(data_dir, split):
    calls = []
    for path in sorted(glob.glob(f"{data_dir}/{SPLITS[split]}/*.json")):
        with open(path) as f:
            data = json.load(f)
        utterances = sorted(data.get("utterances") or [], key=lambda u: (int(u.get("startAt", 0)), int(u.get("endAt", 0))))  # 추론 템플릿과 같은 순서
        symptoms = data.get("symptom") or []
        if utterances:
            calls.append({"call_id": os.path.basename(path)[:-len(".json")],
                          "texts": [WHITESPACE.sub(" ", u.get("text") or "").strip() for u in utterances],
                          "label": [int(c in symptoms) for c in CLASSES]})
    return calls, np.array([call["label"] for call in calls], dtype=np.float32)


def load_tokenizer(hf_id):
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# 통화마다 (토큰 id, 발화 조각 끝 위치들)을 만듦. 조각을 하나씩 토큰화해 추론 때와 같은 토큰열이 됨.
def encode_calls(tokenizer, calls):
    newline = tokenizer("\n", add_special_tokens=False)["input_ids"]
    assert len(newline) == 1, newline
    encoded = []
    for call in calls:
        token_ids = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]  # BOS가 없는 토크나이저(HCX)는 건너뜀
        piece_ends = []
        for piece in tokenizer(call["texts"], add_special_tokens=False)["input_ids"]:
            token_ids += piece + newline
            piece_ends.append(len(token_ids) - 1)
        encoded.append((token_ids, piece_ends))
    return encoded


# 길이가 비슷한 통화끼리 묶음 (학습 때는 섞음)
def make_batches(lengths, batch_size, shuffle, seed=0):
    order = list(range(len(lengths)))
    if not shuffle:
        order.sort(key=lambda i: lengths[i])
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng = random.Random(seed)
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), batch_size * 50):
        chunk = sorted(order[start:start + batch_size * 50], key=lambda i: lengths[i])
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


# 분류 층(score)이 붙은 LLM을 bf16으로 불러옴
def load_base_model(hf_id, tokenizer):
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_id, num_labels=len(CLASSES), problem_type="multi_label_classification", dtype=torch.bfloat16, device_map="cuda")
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


# LoRA(r=16)를 붙이고 분류 층은 전체를 학습. 학습되는 가중치는 fp32.
def add_lora(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, bias="none", lora_dropout=0.05, target_modules=LORA_TARGETS, modules_to_save=["score"])
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return model


# 묶음 안 모든 발화 조각 끝의 은닉 상태, 증상 logit, 조각마다의 통화 번호를 반환
def piece_outputs(model, tokenizer, encoded, batch):
    inputs = tokenizer.pad({"input_ids": [encoded[i][0] for i in batch]}, return_tensors="pt").to("cuda")
    call = torch.tensor([row for row, i in enumerate(batch) for _ in encoded[i][1]], device="cuda")
    position = torch.tensor([end for i in batch for end in encoded[i][1]], device="cuda")
    classifier = model.get_base_model()  # LoRA가 붙은 AutoModelForSequenceClassification
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = classifier.base_model(**inputs, use_cache=False).last_hidden_state[call, position]
        logit = classifier.score(hidden).float()
    return hidden, logit, call


# 통화마다 발화 조각별 증상 확률 (조각 수, 9)을 반환
@torch.no_grad()
def predict(model, tokenizer, encoded, batch_size=8):
    model.eval()
    probs = [None] * len(encoded)
    for batch in make_batches([len(token_ids) for token_ids, _ in encoded], batch_size, shuffle=False):
        _, logit, call = piece_outputs(model, tokenizer, encoded, batch)
        prob = torch.sigmoid(logit).cpu().numpy()
        call = call.cpu().numpy()
        for row, i in enumerate(batch):
            probs[i] = prob[call == row]
    return probs


# Val의 loss, 4-1 (score.py와 같은 식), 무응답 비율을 반환
def evaluate(probs, labels):
    call_scores, call_losses, empty = [], [], []
    for prob, label in zip(probs, labels.astype(bool)):
        answer = prob >= 0.5
        call_scores.append(((answer & label).sum(1) / (answer | label).sum(1)).mean())  # 정답이 늘 1개 이상이라 분모는 0이 아님
        clipped = np.clip(prob, 1e-7, 1 - 1e-7)
        call_losses.append(-np.mean(label * np.log(clipped) + (1 - label) * np.log(1 - clipped)))  # 가중치 없는 BCE
        empty.append(~answer.any(1))
    return {"val_loss": float(np.mean(call_losses)), "val_4_1": float(np.mean(call_scores)), "empty_rate": float(np.concatenate(empty).mean())}


def main(args):
    name = f"per_piece/{args.model}/seed{args.seed}"
    result_dir, ckpt_dir = f"{BASE}/results/{name}", f"{BASE}/ckpt/{name}"
    os.makedirs(result_dir, exist_ok=True)
    hf_id = MODELS[args.model]

    train_calls, train_labels = load_calls(args.data_dir, "train")
    val_calls, val_labels = load_calls(args.data_dir, "val")
    tokenizer = load_tokenizer(hf_id)
    train_encoded, val_encoded = encode_calls(tokenizer, train_calls), encode_calls(tokenizer, val_calls)
    # 묶음은 Kanana 토큰 길이로 정함: 같은 시드면 다른 LLM도 같은 통화를 같은 순서로 묶음
    length_encoded = train_encoded if args.model == "kanana" else encode_calls(load_tokenizer(MODELS["kanana"]), train_calls)
    lengths = [len(token_ids) for token_ids, _ in length_encoded]
    print(f"[{name}] train {len(train_calls):,}통 / val {len(val_calls):,}통 | 예시 {tokenizer.decode(train_encoded[0][0][:60])!r}", flush=True)

    torch.manual_seed(INIT_SEED)
    model = add_lora(load_base_model(hf_id, tokenizer))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    positives = train_labels.sum(0)
    pos_weight = torch.tensor(((len(train_labels) - positives) / positives) ** 0.5, dtype=torch.float32, device="cuda")  # 양성 가중치 √(음성 수 ÷ 양성 수)
    params = [param for param in model.parameters() if param.requires_grad]
    n_steps = sum(math.ceil(len(make_batches(lengths, BATCH_SIZE, True, args.seed + epoch)) / GRAD_ACCUM) for epoch in range(EPOCHS))
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(WARMUP * n_steps), n_steps)
    labels_gpu = torch.tensor(train_labels, device="cuda")
    with open(f"{result_dir}/config.json", "w") as f:
        json.dump({"model": args.model, "hf_id": hf_id, "seed": args.seed, "init_seed": INIT_SEED, "epochs": EPOCHS, "lr": LR, "batch_size": BATCH_SIZE,
                   "grad_accum": GRAD_ACCUM, "warmup": WARMUP, "n_train": len(train_calls), "n_val": len(val_calls), "total_steps": n_steps,
                   "pos_weight": pos_weight.tolist()}, f, ensure_ascii=False, indent=1)

    step, window, step_rows, history = 0, [], [], []
    started = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = make_batches(lengths, BATCH_SIZE, True, args.seed + epoch - 1)
        epoch_losses = []
        for k, batch in enumerate(batches):
            _, logit, call = piece_outputs(model, tokenizer, train_encoded, batch)
            label = labels_gpu[batch][call]
            weight = 1.0 / torch.bincount(call).float()[call] / len(batch)  # 통화 안에서는 조각 수로 나누고, 통화끼리는 균등
            loss = (F.binary_cross_entropy_with_logits(logit, label, pos_weight=pos_weight, reduction="none").mean(1) * weight).sum()
            (loss / GRAD_ACCUM).backward()
            with torch.no_grad():
                answer, gold = logit > 0, label.bool()
                iou = float((((answer & gold).sum(1) / (answer | gold).sum(1)) * weight).sum())
            epoch_losses.append(loss.item())
            window.append((loss.item(), iou))
            if (k + 1) % GRAD_ACCUM == 0 or k + 1 == len(batches):
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                lr = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % LOG_EVERY == 0:
                    step_rows.append({"step": step, "epoch": epoch, "train_loss": float(np.mean([row[0] for row in window])),
                                      "train_iou": float(np.mean([row[1] for row in window])), "lr": lr, "grad_norm": float(grad_norm)})
                    window = []
                    pd.DataFrame(step_rows).to_csv(f"{result_dir}/steps.csv", index=False)
            if k % 200 == 0:
                elapsed = time.time() - started
                print(f"  epoch {epoch} {k}/{len(batches)} loss {np.mean(epoch_losses):.4f} | 경과 {elapsed / 60:.1f}분, "
                      f"남은 예상 {elapsed / max(step, 1) * (n_steps - step) / 60:.1f}분", flush=True)

        probs = predict(model, tokenizer, val_encoded)
        scores = evaluate(probs, val_labels)
        history.append({"epoch": epoch, "train_loss": float(np.mean(epoch_losses)), **scores, "lr_end": scheduler.get_last_lr()[0], "minutes": (time.time() - started) / 60})
        pd.DataFrame(history).to_csv(f"{result_dir}/history.csv", index=False)
        model.save_pretrained(f"{ckpt_dir}/ep{epoch}")  # 제출 모델은 마지막 epoch
        print(f"== {name} epoch {epoch}: train loss {np.mean(epoch_losses):.4f}, val loss {scores['val_loss']:.4f}, val 4-1 {scores['val_4_1']:.4f}, "
              f"무응답 {scores['empty_rate']:.3f}", flush=True)
    print(f"완료: 총 {(time.time() - started) / 60:.1f}분, 최대 메모리 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="kanana")
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--data_dir", required=True, help="Training, Validation 폴더가 든 데이터 폴더")
    main(parser.parse_args())

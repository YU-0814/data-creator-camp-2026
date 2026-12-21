"""학습한 어댑터로 Train, Val 모든 발화 조각 끝의 증상 logit과 마지막 층 은닉 상태를 뽑아 저장함."""
import argparse
import os

import numpy as np
import torch
from peft import PeftModel

from train_per_piece import BASE, CLASSES, MODELS, encode_calls, load_base_model, load_calls, load_tokenizer, make_batches, piece_outputs

BATCH_SIZE = 8


# 한 분할의 모든 발화 조각 끝에서 logit과 은닉 상태를 뽑아 통화 순서대로 저장
@torch.no_grad()
def extract(model, tokenizer, data_dir, split, out_dir):
    calls, labels = load_calls(data_dir, split)
    encoded = encode_calls(tokenizer, calls)
    n = np.array([len(piece_ends) for _, piece_ends in encoded])
    start = np.r_[0, np.cumsum(n)]  # 통화 i의 조각은 start[i]번부터 start[i + 1]번 전까지
    hidden_size = model.get_base_model().config.hidden_size
    hiddens = np.lib.format.open_memmap(f"{out_dir}/{split}_h.npy", mode="w+", dtype=np.float16, shape=(int(start[-1]), hidden_size))
    logits = np.zeros((start[-1], len(CLASSES)), np.float32)
    batches = make_batches([len(token_ids) for token_ids, _ in encoded], BATCH_SIZE, shuffle=False)
    for k, batch in enumerate(batches):
        hidden, logit, call = piece_outputs(model, tokenizer, encoded, batch)
        hidden, logit, call = hidden.to(torch.float16).cpu().numpy(), logit.cpu().numpy(), call.cpu().numpy()
        for row, i in enumerate(batch):
            hiddens[start[i]:start[i + 1]] = hidden[call == row]
            logits[start[i]:start[i + 1]] = logit[call == row]
        if k % 200 == 0:
            print(f"  {split} 묶음 {k}/{len(batches)}", flush=True)
    hiddens.flush()
    np.save(f"{out_dir}/{split}_logits.npy", logits)
    np.savez(f"{out_dir}/{split}_index.npz", call_id=np.array([call["call_id"] for call in calls]), n=n, Y=labels)
    print(f"{split}: 통화 {len(calls):,}개, 조각 {start[-1]:,}개", flush=True)


def main(args):
    name = f"per_piece/{args.model}/{args.run}"
    hf_id = MODELS[args.model]
    tokenizer = load_tokenizer(hf_id)
    model = PeftModel.from_pretrained(load_base_model(hf_id, tokenizer), f"{BASE}/ckpt/{name}/ep2").eval()
    out_dir = f"{BASE}/features/{name}"
    os.makedirs(out_dir, exist_ok=True)
    for split in args.splits:
        extract(model, tokenizer, args.data_dir, split, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="kanana")
    parser.add_argument("--run", default="seed_ensemble", help="seed<시드> 또는 seed_ensemble")
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    parser.add_argument("--data_dir", required=True, help="Training, Validation 폴더가 든 데이터 폴더")
    main(parser.parse_args())

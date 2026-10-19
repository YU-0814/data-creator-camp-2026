"""LLM 3개(Kanana-1.5-8B, A.X 3.1 Light, HyperCLOVA X SEED Omni 8B)에 LoRA를 붙여 9개 증상 다중 라벨 분류로 파인튜닝한다.
hcx_omni는 naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B에서 텍스트 LLM(Llama 구조)만 떼어 낸 가중치다.
"""
import argparse
import sys

import torch
from peft import LoraConfig, get_peft_model
from finetune_encoder_cls import BASE, summarize, train

MODELS = {
    "kanana":     "kakaocorp/kanana-1.5-8b-base",
    "ax31_light": "skt/A.X-3.1-Light",
    "hcx_omni":   f"{BASE}/pretrained/hcx_omni8b_text",
}
LORA_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


# LoRA(r=16)를 붙이고 분류 층은 전체 학습한다.
def lora(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, bias="none", lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, modules_to_save=["score"]))
    model.print_trainable_parameters()
    return model


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summarize("llm")
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", choices=MODELS, required=True)
        ap.add_argument("--seed", type=int, default=20261001)
        args = ap.parse_args()
        args.pos_weight, args.epochs, args.lr, args.bs, args.grad_accum = "sqrt", 2, 1e-4, 4, 4
        args.warmup, args.sched, args.wd = 0.05, "cosine", 0.0
        train(args, MODELS[args.model], "llm", "", cap=2048, dtype=torch.bfloat16, prepare=lora)

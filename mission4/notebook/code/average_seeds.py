"""시드 앙상블: 시드 3개로 학습한 LoRA 어댑터의 가중치 변화량을 평균한 것과 같은 어댑터 하나를 만듦."""
import argparse
import json
import os

import torch
from safetensors.torch import load_file, save_file

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (20261001, 20261002, 20261003)


# 어댑터들의 ΔW 평균과 같은 어댑터 하나의 가중치 생성
def average_adapters(adapters):
    averaged = {}
    for key in adapters[0]:
        tensors = [adapter[key].float() for adapter in adapters]
        if key.endswith("lora_A.weight"):
            averaged[key] = torch.cat(tensors, 0)
        elif key.endswith("lora_B.weight"):
            averaged[key] = torch.cat([tensor / len(adapters) for tensor in tensors], 1)
        else:  # 분류 층
            averaged[key] = torch.stack(tensors).mean(0)
    return averaged


# 한 층의 가중치 변화량 ΔW
def delta_w(adapter, config, a_key):
    return config["lora_alpha"] / config["r"] * adapter[a_key.replace("lora_A", "lora_B")].float() @ adapter[a_key].float()


def main(args):
    sources = [f"{BASE}/ckpt/per_piece/{args.model}/seed{seed}/ep2" for seed in SEEDS]
    target = f"{BASE}/ckpt/per_piece/{args.model}/seed_ensemble/ep2"
    with open(f"{sources[0]}/adapter_config.json") as f:
        config = json.load(f)
    adapters = [load_file(f"{source}/adapter_model.safetensors") for source in sources]
    averaged = average_adapters(adapters)
    averaged_config = dict(config, r=config["r"] * len(adapters), lora_alpha=config["lora_alpha"] * len(adapters))

    # 확인: 만든 어댑터의 ΔW가 시드별 ΔW의 평균과 같아야 함 (처음 두 층과 마지막 층)
    a_keys = [key for key in averaged if key.endswith("lora_A.weight")]
    for a_key in a_keys[:2] + a_keys[-1:]:
        expected = torch.stack([delta_w(adapter, config, a_key) for adapter in adapters]).mean(0)
        error = float((delta_w(averaged, averaged_config, a_key) - expected).abs().max() / expected.abs().max())
        assert error < 1e-5, (a_key, error)

    os.makedirs(target, exist_ok=True)
    save_file({key: tensor.contiguous() for key, tensor in averaged.items()}, f"{target}/adapter_model.safetensors")
    with open(f"{target}/adapter_config.json", "w") as f:
        json.dump(averaged_config, f, indent=1)
    print(f"저장 {target}: rank {averaged_config['r']}, alpha {averaged_config['lora_alpha']}, 어댑터 {len(adapters)}개의 평균")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="kanana")
    main(parser.parse_args())

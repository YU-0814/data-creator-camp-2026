"""HuBERT-large-korean 발화 분류 모델과 입력 처리."""
from contextlib import nullcontext

import numpy as np
import torch
import torchaudio
from transformers import HubertConfig, HubertForSequenceClassification, Wav2Vec2FeatureExtractor

SAMPLE_RATE = 16000
MIN_SAMPLES = 800


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = HubertForSequenceClassification(HubertConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    feature_extractor = Wav2Vec2FeatureExtractor(**ckpt["feature_extractor"])
    return model.eval().to(device), feature_extractor


def make_inputs(waves, sample_rates, feature_extractor):
    # 학습과 같이 16kHz로 바꾸고, 50ms보다 짧은 발화는 0으로 채운다.
    wav16 = [torchaudio.functional.resample(torch.from_numpy(w), sr, SAMPLE_RATE).numpy() for w, sr in zip(waves, sample_rates)]
    wav16 = [np.pad(w, (0, max(0, MIN_SAMPLES - len(w)))) for w in wav16]
    features = feature_extractor(wav16, sampling_rate=SAMPLE_RATE, padding=True,
                                 return_attention_mask=feature_extractor.return_attention_mask, return_tensors="pt")
    return features["input_values"]


@torch.inference_mode()
def caller_probability(model, input_values, device):
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with autocast:
        logits = model(input_values=input_values.to(device)).logits
    return torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()

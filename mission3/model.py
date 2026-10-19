"""Kanana-1.5-8B + LoRA 증상 분류 모델과 입력 처리."""
import re
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from peft import PeftConfig, PeftModel, set_peft_model_state_dict
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent / 'kanana-1.5-8b-base'
BATCH_SIZE = 8
WS = re.compile(r'\s+')


def call_text(annotation):
    return WS.sub(' ', ' '.join(u.get('text') or '' for u in annotation.get('utterances') or [])).strip()


# Kanana 기반 모델 하나에 시드별 LoRA 3개를 올린다.
def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_DIR, num_labels=len(ckpt['classes']), problem_type='multi_label_classification', dtype=torch.bfloat16)
    base.config.pad_token_id = tokenizer.pad_token_id
    config = PeftConfig.from_peft_type(**ckpt['adapter_config'])
    names = [f'seed{k}' for k in range(len(ckpt['adapters']))]
    model = PeftModel(base, config, adapter_name=names[0])
    for name in names[1:]:
        model.add_adapter(name, config)
    for name, state in zip(names, ckpt['adapters']):
        result = set_peft_model_state_dict(model, state, adapter_name=name)
        assert not result.unexpected_keys, result.unexpected_keys
    return model.eval().to(device), tokenizer, names, ckpt['classes'], ckpt['max_length']


@torch.inference_mode()
def symptom_probability(model, tokenizer, names, texts, max_length, device):
    # Validation 평가와 같이 길이가 비슷한 통화끼리 묶고, 시드별 확률을 평균한다.
    input_ids = tokenizer(texts, truncation=True, max_length=max_length)['input_ids']
    order = sorted(range(len(texts)), key=lambda i: len(input_ids[i]))
    autocast = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    probability = np.zeros((len(names), len(texts), model.config.num_labels), dtype=np.float32)
    for k, name in enumerate(names):
        model.set_adapter(name)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            inputs = tokenizer.pad({'input_ids': [input_ids[i] for i in batch]}, return_tensors='pt').to(device)
            with autocast:
                probability[k, batch] = torch.sigmoid(model(**inputs).logits.float()).cpu().numpy()
        print(f'{name} 완료', flush=True)
    return probability.mean(0)

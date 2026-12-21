"""Kanana-1.5-8B + LoRA가 발화 조각을 하나씩 읽고, 보정 head(4-1)와 중단 head(4-2)가 답과 중단 시점을 정함."""
import math
import re
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel, set_peft_model_state_dict
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL_DIR = Path(__file__).resolve().parent / "kanana-1.5-8b-base"
CLASSES = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
MIN_STOP_PIECE = 5  # 5번째 발화 조각부터 중단 가능
WHITESPACE = re.compile(r"\s+")


# LoRA(시드 3개의 가중치 평균)를 합친 Kanana-1.5-8B. 통화를 발화 조각 하나씩 이어 읽음.
class StreamingLLM:
    def __init__(self, adapter_config, adapter_weights, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL_DIR, num_labels=len(CLASSES), problem_type="multi_label_classification", dtype=torch.bfloat16, device_map=device)
        model = PeftModel(model, PeftConfig.from_peft_type(**adapter_config))
        load_result = set_peft_model_state_dict(model, adapter_weights)
        assert not load_result.unexpected_keys, load_result.unexpected_keys
        model = model.merge_and_unload().eval()
        self.body = model.base_model
        self.classifier = model.score  # 증상 logit 9개를 내는 분류 층
        self.newline = self.tokenizer("\n", add_special_tokens=False)["input_ids"]
        self.reset()

    # 새 통화 시작
    def reset(self):
        self.cache = None

    # 발화 조각 하나를 이어 읽고, 조각 끝(줄바꿈 토큰)의 은닉 상태와 증상 logit 9개를 반환. 토큰열은 학습 때와 같음.
    @torch.no_grad()
    def read(self, text):
        token_ids = self.tokenizer(WHITESPACE.sub(" ", text or "").strip(), add_special_tokens=False)["input_ids"] + self.newline
        if self.cache is None:
            token_ids = [self.tokenizer.bos_token_id] + token_ids
        output = self.body(input_ids=torch.tensor([token_ids], device=self.device), past_key_values=self.cache, use_cache=True)
        self.cache = output.past_key_values
        hidden = output.last_hidden_state[0, -1]
        return hidden.float().cpu(), self.classifier(hidden).float().cpu()


# 보정 head (4-1): 증상 logit 9개와 지금까지 읽은 조각 수로 logit을 보정
class IoUHead(nn.Module):
    def __init__(self, n_class=len(CLASSES), width=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_class + 1, width), nn.GELU(), nn.Linear(width, 1))

    # logit (통화 수, 9), t (통화 수,) 지금까지 읽은 조각 수
    def forward(self, logit, t):
        n_class = logit.shape[1]
        sorted_logit, order = logit.sort(1, descending=True)
        rank = order.argsort(1)  # 증상마다 자기 logit의 순위
        own = nn.functional.one_hot(rank, n_class).bool()
        others = sorted_logit[:, None, :].expand(-1, n_class, -1)[~own].reshape(len(logit), n_class, n_class - 1)
        log_t = (torch.log(t.float()) / 4)[:, None, None].expand(-1, n_class, 1)
        return logit + self.mlp(torch.cat([logit[..., None], others, log_t], 2)).squeeze(2)


# 중단 head (4-2): 은닉 상태, 증상 확률 9개, log t로 중단 확률을 계산
class StopHead(nn.Module):
    def __init__(self, hidden_size=4096, n_class=len(CLASSES), width=32):
        super().__init__()
        self.register_buffer("prob_mean", torch.zeros(n_class))  # Train에서 구한 표준화 값
        self.register_buffer("prob_std", torch.ones(n_class))
        self.register_buffer("log_t_mean", torch.zeros(()))
        self.register_buffer("log_t_std", torch.ones(()))
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size + n_class + 1, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, hidden, prob, log_t):
        prob = (prob - self.prob_mean) / self.prob_std
        log_t = (log_t - self.log_t_mean) / self.log_t_std
        return torch.sigmoid(self.mlp(torch.cat([self.norm(hidden), prob, log_t[..., None]], -1))).squeeze(-1)


# 저장된 가중치마다 head를 하나씩 생성
def load_heads(head_class, states):
    heads = []
    for state in states:
        head = head_class()
        head.load_state_dict(state)
        heads.append(head.eval())
    return heads


# logit이 0 이상(확률 0.5 이상)인 증상 선택
def to_symptoms(logit):
    return [name for name, value in zip(CLASSES, logit.tolist()) if value >= 0]


# 발화 조각을 하나씩 읽으며 4-1의 답, 4-2의 답과 중단 여부를 반환
class StreamingSymptomModel:
    def __init__(self, ckpt_path, device):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.llm = StreamingLLM(ckpt["adapter_config"], ckpt["adapter"], device)
        self.iou_heads = load_heads(IoUHead, ckpt["iou_head"])  # head 시드 3개
        self.stop_heads = load_heads(StopHead, ckpt["stop_head"])  # LLM 시드별 head 3개
        self.reset()

    # 새 통화 시작
    def reset(self):
        self.llm.reset()
        self.n_pieces = 0

    # 발화 조각 하나를 읽음
    def read(self, text):
        self.hidden, self.logit = self.llm.read(text)
        self.n_pieces += 1

    # 지금 확률 0.5 이상인 증상 (4-2의 답)
    def symptoms(self):
        return to_symptoms(self.logit)

    # 보정 head 3개의 logit 평균으로 고른 증상 (4-1의 답)
    @torch.no_grad()
    def corrected_symptoms(self):
        t = torch.tensor([self.n_pieces])
        return to_symptoms(torch.stack([head(self.logit[None], t)[0] for head in self.iou_heads]).mean(0))

    # 5번째 발화 조각부터, 중단 head 3개의 중단 확률 평균이 0.5 이상이면 중단
    @torch.no_grad()
    def should_stop(self):
        if self.n_pieces < MIN_STOP_PIECE:
            return False
        prob = torch.sigmoid(self.logit.double()).float()  # 학습 때와 같은 정밀도
        log_t = torch.tensor(math.log(self.n_pieces))
        stop_prob = torch.stack([head(self.hidden, prob, log_t) for head in self.stop_heads]).mean()
        return stop_prob.item() >= 0.5

"""통화 전사 텍스트 → Kanana-1.5-8B + LoRA 시드 3개 평균 → 증상 CSV."""
import argparse
import csv
import json
from pathlib import Path

import torch

from model import call_text, load_model, symptom_probability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio_dir', type=Path)
    parser.add_argument('--label_dir', type=Path, required=True)
    parser.add_argument('--ckpt_path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, tokenizer, names, classes, max_length = load_model(args.ckpt_path, device)
    label_files = sorted(args.label_dir.glob('*.json'))
    if not label_files:
        raise ValueError(f'JSON 파일이 없습니다: {args.label_dir}')

    # 라벨에서는 발화 전사(text)만 읽는다.
    texts = []
    for path in label_files:
        try:
            texts.append(call_text(json.loads(path.read_text(encoding='utf-8'))))
        except (ValueError, AttributeError) as error:
            print(f'경고: {path.name}: {error} → 빈 텍스트로 예측', flush=True)
            texts.append('')
    probability = symptom_probability(model, tokenizer, names, texts, max_length, device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['label file name', 'symptom'])
        for path, p in zip(label_files, probability):
            writer.writerow([path.name, json.dumps([c for c, v in zip(classes, p) if v >= 0.5], ensure_ascii=False)])


if __name__ == '__main__':
    main()

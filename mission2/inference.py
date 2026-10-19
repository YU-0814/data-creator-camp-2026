"""발화 구간 → HuBERT-large-korean → 신고자(1)/119대원(0) CSV."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from model import caller_probability, load_model, make_inputs

BATCH_SIZE = 16
FALLBACK_SPEAKER = 1


def cut(start_at, end_at, sample_rate, n_frames):
    begin = max(0, round(start_at * sample_rate / 1000))
    end = min(n_frames, round(end_at * sample_rate / 1000))
    return begin, max(begin + 1, end)


class Utterances(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, begin, stop, n_frames, sample_rate = self.items[i]
        if begin >= n_frames:
            return np.zeros(1, dtype=np.float32), sample_rate
        audio = sf.read(path, start=begin, stop=min(stop, n_frames), dtype="int16", always_2d=True)[0]
        audio = np.rint(audio.astype(np.float32).mean(axis=1)).astype(np.int16) if audio.shape[1] > 1 else audio[:, 0]
        return audio.astype(np.float32) / 32768.0, sample_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio_dir', type=Path, required=True)
    parser.add_argument('--label_dir', type=Path, required=True)
    parser.add_argument('--ckpt_path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, feature_extractor = load_model(args.ckpt_path, device)
    audio_files = sorted(args.audio_dir.glob('*.wav'))
    if not audio_files:
        raise ValueError(f'WAV 파일이 없습니다: {args.audio_dir}')

    # 라벨에서는 startAt, endAt만 읽는다.
    rows, items, item_rows = [], [], []
    for audio_path in audio_files:
        label_path = args.label_dir / f'{audio_path.stem}.json'
        if not label_path.exists():
            print(f'경고: {label_path.name} 없음 → 건너뜀', flush=True)
            continue
        utterances = json.loads(label_path.read_text(encoding='utf-8')).get('utterances') or []
        try:
            info = sf.info(str(audio_path))
        except RuntimeError as error:
            info = None
            print(f'경고: {audio_path.name}: {error} → 모든 발화를 {FALLBACK_SPEAKER}로 예측', flush=True)
        for u in utterances:
            rows.append([audio_path.name, u.get('startAt'), u.get('endAt'), FALLBACK_SPEAKER])
            try:
                begin, stop = cut(float(u['startAt']), float(u['endAt']), info.samplerate, info.frames)
            except (AttributeError, KeyError, TypeError, ValueError):
                if info is not None:
                    print(f'경고: {audio_path.name}: 잘못된 발화 구간 {u.get("startAt")}–{u.get("endAt")} → {FALLBACK_SPEAKER}로 예측', flush=True)
                continue
            items.append((str(audio_path), begin, stop, info.frames, info.samplerate))
            item_rows.append(len(rows) - 1)

    # Validation 평가와 같이 길이가 비슷한 발화끼리 배치로 묶는다.
    lengths = np.array([max(1, min(stop, n) - begin) if begin < n else 1 for _, begin, stop, n, _ in items])
    order = np.argsort(lengths, kind='stable')
    batches = [order[i:i + BATCH_SIZE].tolist() for i in range(0, len(order), BATCH_SIZE)]
    loader = DataLoader(Utterances(items), batch_sampler=batches, num_workers=args.num_workers,
                        collate_fn=lambda batch: (make_inputs(*zip(*batch), feature_extractor), None))
    done = 0
    for batch_index, (input_values, _) in zip(batches, loader):
        probability = caller_probability(model, input_values, device)
        for i, p in zip(batch_index, probability):
            rows[item_rows[i]][3] = int(p >= 0.5)
        done += len(batch_index)
        if done % 10000 < BATCH_SIZE or done == len(items):
            print(f'추론 완료: {done:,}/{len(items):,}발화', flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['audio file name', 'startAt', 'endAt', 'speaker'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()

"""입력 음성 전처리 → ResNet34 임베딩 → 표준화, LR → 성별 CSV."""
import argparse
import csv
from pathlib import Path

import torch

from model import GenderClassifier
from preprocessing import read_input, preprocess_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio_dir', type=Path, required=True)
    parser.add_argument('--label_dir', type=Path, required=True)
    parser.add_argument('--ckpt_path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = GenderClassifier(args.ckpt_path, device)
    audio_files = sorted(args.audio_dir.glob('*.wav'))
    if not audio_files:
        raise ValueError(f'WAV 파일이 없습니다: {args.audio_dir}')

    results = []
    for index, audio_path in enumerate(audio_files, 1):
        label_path = args.label_dir / f'{audio_path.stem}.json'
        try:
            # Training, Validation과 동일한 전처리이며, 라벨에서는 시간과 화자만 읽는다.
            audio, sample_rate, _, utterances = read_input(audio_path, label_path)
            cleaned, summary, _ = preprocess_audio(
                audio, sample_rate, utterances, model.checkpoint['preprocessing'])
            if summary['status'] != 'ok':
                raise ValueError(f'전처리 실패 ({summary["status"]})')
            gender = model.predict(cleaned, sample_rate)
        except ValueError as error:
            gender = 'F'
            print(f'경고: {audio_path.name}: {error} → {gender}로 예측', flush=True)
        results.append((audio_path.name, gender))
        if index % 100 == 0 or index == len(audio_files):
            print(f'추론 완료: {index:,}/{len(audio_files):,}통', flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['audio file name', 'gender'])
        writer.writerows(results)


if __name__ == '__main__':
    main()

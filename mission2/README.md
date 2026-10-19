# Mission 2 : 신고자/119대원 발화 분류

최종 모델: HuBERT-large-korean 파인튜닝(시드 42), Val 정확도 93.14%

## 실행 환경

Python 3.11

```bash
python -m pip install -r requirements.txt
```

## 추론

```bash
python inference.py --audio_dir "음성 폴더" --label_dir "라벨 폴더" --ckpt_path model.pt --output ./outputs/mission2.csv
```

결과 열: `audio file name`, `startAt`, `endAt`, `speaker` (신고자 `1` / 119대원 `0`)

## 모델 규모, 컴퓨팅 환경, 추론시간

| 항목 | 내용 |
|---|---|
| Total 파라미터 수 | 315,700,610개 (HuBERT-large-korean + 분류층) |
| Active 파라미터 수 | 315,700,610개 |
| 학습 환경 | NVIDIA A100 80GB PCIe 1개, PyTorch 2.6.0 / CUDA 12.4, bf16 혼합 정밀도 |
| 추론 환경 | NVIDIA A100 80GB PCIe 1개, Intel Xeon Gold 6342 @ 2.80GHz |
| 추론 소프트웨어 | Python 3.11, PyTorch 2.6.0, torchaudio 2.6.0 / CUDA 12.4, transformers 5.16.1 |
| Validation batch size | 16발화 (길이가 비슷한 발화끼리) |
| Validation 전체 추론시간 | 111,947발화, 189초 |
| 발화당 평균 추론시간 | 1.7 ms |

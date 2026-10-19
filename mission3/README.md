# Mission 3 : 환자 증상 인식

최종 모델: Kanana-1.5-8B + LoRA 시드 3개 확률 평균, Val macro F1 0.6684

## 실행 환경

Python 3.11

```bash
python -m pip install -r requirements.txt
```

## 추론

```bash
python inference.py --audio_dir "음성 폴더" --label_dir "라벨 폴더" --ckpt_path adapters.pt --output ./outputs/mission3.csv
```

결과 열: `label file name`, `symptom` (증상 목록, 예: `["복통", "어지러움"]`)

## 모델 규모, 컴퓨팅 환경, 추론시간

| 항목 | 내용 |
|---|---|
| Total 파라미터 수 | 7,630,901,248개: Kanana-1.5-8B 7,504,961,536개 + LoRA 41,979,904개 × 시드 3개 |
| Active 파라미터 수 | 22,640,824,320개 (시드 3개 모델이 통화마다 한 번씩 추론, 7,546,941,440개 × 3) |
| 학습 환경 | NVIDIA A100 80GB PCIe 1개, PyTorch 2.6.0 / CUDA 12.4, bf16 |
| 추론 환경 | NVIDIA A100 80GB PCIe 1개, Intel Xeon Gold 6342 @ 2.80GHz |
| 추론 소프트웨어 | Python 3.11, PyTorch 2.6.0 / CUDA 12.4, transformers 5.16.1, peft 0.21.1 |
| Validation batch size | 8통 (토큰 길이가 비슷한 통화끼리) |
| Validation 전체 추론시간 | 3,640통, 396초 |
| 통화당 평균 추론시간 | 0.109초 |

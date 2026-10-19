# Mission 1 : 신고자의 성별 분류

최종 모델: VoxCeleb 사전학습 ResNet34(고정) 임베딩 + LR, Val 정확도 98.38%

## 실행 환경

Python 3.13.7

```bash
python -m pip install -r requirements.txt
```

## 추론

```bash
python inference.py --audio_dir "음성 폴더" --label_dir "라벨 폴더" --ckpt_path model.pt --output ./outputs/mission1.csv
```

결과 열: `audio file name`, `gender` (`M`/`F`)

## 모델 규모, 컴퓨팅 환경, 추론시간

| 항목 | 내용 |
|---|---|
| Total 파라미터 수 | 6,634,593개: ResNet34 6,634,336개 + LR 257개 |
| Active 파라미터 수 | 6,634,593개 |
| 학습한 파라미터 | LR 257개 (ResNet34는 고정) |
| LR 학습 환경 | Intel Xeon Gold 6342 @ 2.80GHz, CPU 4스레드 |
| 학습용 임베딩 추출 환경 | NVIDIA A100 80GB PCIe, PyTorch 2.6.0 / CUDA 12.4 |
| 추론 환경 | NVIDIA A100 80GB PCIe 1개, Intel Xeon Gold 6342 @ 2.80GHz |
| 추론 소프트웨어 | Python 3.13.7, PyTorch 2.8.0, torchaudio 2.8.0 / CUDA 12.8 |
| Validation batch size | 1통 |
| Validation 전체 추론시간 | 3,640통, 200.46초 |
| 통화당 평균 추론시간 | 0.055초 |

# Mission 4 : 환자 증상 조기예측

최종 모델: Kanana-1.5-8B + LoRA 시드 3개 가중치 평균, 보정 head(4-1), 중단 head(4-2). Val 4-1 0.5374, 4-2 0.5201

## 실행 환경

Python 3.11

```bash
python -m pip install -r requirements.txt
```

## 추론

```bash
python inference.py --mission 4-1 --audio_dir "음성 폴더" --label_dir "라벨 폴더" --ckpt_path model.pt --output ./outputs/mission4-1.csv
python inference.py --mission 4-2 --audio_dir "음성 폴더" --label_dir "라벨 폴더" --ckpt_path model.pt --output ./outputs/mission4-2.csv
```

- 가중치: `model.pt`(학습한 가중치), `kanana-1.5-8b-base/`(기반 모델)
- 입력: 발화 조각의 텍스트

## 학습

학습 코드 `notebook/code/`, 학습 로그와 결과 분석 `notebook/MISSION4.ipynb`, 모델 구조도 `notebook/figures/`

`--data_dir`: `Training/`, `Validation/` 폴더가 든 데이터 폴더

```bash
cd notebook/code
python train_per_piece.py --model kanana --seed 20261001 --data_dir "데이터 폴더"       # 발화 조각별 학습 (시드 20261001, 20261002, 20261003)
python average_seeds.py --model kanana                                                 # 시드 3개 LoRA 가중치 평균
python extract_features.py --model kanana --run seed_ensemble --data_dir "데이터 폴더"  # logit, 은닉 상태 저장 (--run: seed<시드>, seed_ensemble)
python train_iou_head.py --model kanana --run seed_ensemble                            # 보정 head 학습
python train_stop_head.py train --model kanana --seed 20261001                         # 중단 head 학습 (시드마다)
python train_stop_head.py eval --model kanana                                          # 중단 head Val 평가
python delay_score.py --model kanana --seed 20261001                                   # 지연 점수 분석 (시드마다)
```

## 모델 규모, 컴퓨팅 환경, 추론시간

| 항목 | 내용 |
|---|---|
| Total 파라미터 수 | 7,631,211,910개: Kanana-1.5-8B 7,504,924,672개 + LoRA 125,829,120개(시드 3개) + 분류 층 36,864개 + 보정 head 769개 × 3 + 중단 head 139,649개 × 3 |
| Active 파라미터 수 | 4-1 7,504,963,843개, 4-2 7,505,380,483개 (LoRA를 기반 모델에 합쳐 추론) |
| 학습 환경 | NVIDIA A100 80GB PCIe 1개, PyTorch 2.6.0 / CUDA 12.4, bf16 |
| 추론 환경 | NVIDIA A100 80GB PCIe 1개, Intel Xeon Gold 6342 @ 2.80GHz |
| 추론 소프트웨어 | Python 3.11, PyTorch 2.6.0 / CUDA 12.4, transformers 5.16.1, peft 0.21.1 |
| Validation batch size | 발화 조각 1개 |
| Validation 전체 추론시간 | 3,640통, 4-1 5,387초 / 4-2 1,708초 (모델 불러오기 포함) |
| 통화당 평균 추론시간 | 4-1 1.48초 / 4-2 0.47초 |

# 119 Emergency Calls: Speaker and Symptom Recognition

Four tasks on Korean 119 emergency calls (recordings and transcripts): the caller's gender from audio, caller or dispatcher for each utterance, the patient's symptoms from the transcript, and the symptoms while the call is still in progress. Team Melius, 2026 Data+AI Creator Camp (university track): Missions 1–3 are the preliminary round (October 2026) and Mission 4 is the final round (November 2026). Slides (Korean): [Melius.pptx](Melius.pptx) for the preliminary round, [Melius_mission4.pptx](Melius_mission4.pptx) for the final round.

Rules of both rounds: only the provided data (AI-Hub, 119 emergency call speech recognition, Seoul calls for training), Validation never used for training, and every decision threshold fixed at 0.5. All scores are on the Validation set (3,640 calls).

| Task | Input | Metric | Final model | Val |
|---|---|---|---|---|
| 1. Caller gender | caller's audio | accuracy | VoxCeleb-pretrained ResNet34 (frozen) + LR | **98.38%** |
| 2. Caller or dispatcher | one utterance | accuracy | HuBERT-large-korean, fine-tuned | **93.14%** |
| 3. Patient symptoms (9 classes, multi-label) | call transcript | macro F1 | Kanana-1.5-8B + LoRA, 3 seeds averaged | **0.668** |
| 4-1. Symptoms at every piece of a call in progress | transcript so far | IoU, averaged over pieces | Kanana-1.5-8B + LoRA, 3 seeds averaged + calibration head | **0.537** |
| 4-2. Symptoms with one early stop per call | transcript so far | macro F1 × earliness | the same LLM + stop head | **0.520** |

## Mission 1. Caller gender: 98.38%

**Clean the caller's voice first.** Keep only the caller's segments, then remove the 660 Hz tones that mask personal information, the parts that overlap the dispatcher, and long silences, and bring loudness to −23 dBFS ([preprocessing.py](mission1/preprocessing.py)).

**eGeMAPS + LR: 95.99%.** 88 standard acoustic features. Pitch carries 46% of the logit gap between women and men. 104 of the 146 errors (71%) fall in the 13.6% of calls where the model is unsure (P(female) between 0.1 and 0.9).

**Speaker-recognition CNN: 97.75% from scratch, 98.38% with VoxCeleb pretraining.** The same WeSpeaker ResNet34 with the same LR on its 256-d embedding. 74 of the 87 errors it removes relative to eGeMAPS are in those unsure calls, where accuracy goes from 78.9% to 93.9%.

<p align="center"><img src="figures/m1_errors_by_model.png" width="640"></p>

Fine-tuning the whole backbone gives no further gain (98.30 ± 0.21%). Some of the remaining 59 errors are calls where the caller changes mid-call or the label is wrong. [notebook](mission1/notebook/MISSION1.ipynb)

## Mission 2. Caller or dispatcher, per utterance: 93.14%

**The ceiling is about 95.2%.** 12% of utterances are only a privacy-masking tone with no voice, and the best guess for all of them is the caller. eGeMAPS + LR reaches 82.22%.

**Speaker-recognition CNNs: 92.11%.** ResNetSE34V2 and ECAPA-TDNN trained from scratch, fine-tuned from VoxCeleb, or frozen with only the classifier trained (Val accuracy, 3 seeds).

<p align="center"><img src="figures/m2_cnn_table.png" width="560"></p>

**Short utterances are the bottleneck: HuBERT 92.90%.** A third of the utterances are shorter than 1 s, and that is where the errors are. HuBERT-base gains most there: 92.61% for the English model and 92.90% for the Korean one.

<p align="center"><img src="figures/m2_error_rate_by_length.png" width="560"></p>

**Word information explains it.** Models whose representation carries more word information do better on short utterances: PWCCA between the representation and the identity of short phrases is 0.09, 0.15, 0.19 and 0.30 for ECAPA-TDNN, ResNetSE34V2, HuBERT English and HuBERT Korean, the same order as their accuracy under 1 s. Layer by layer in HuBERT-base, word information (left) rises toward the upper layers while acoustic information (eGeMAPS, right) falls. Fine-tuned for this task (solid), the English model loses most of its word information in the top layers (0.19 at layer 12) while the Korean model keeps it (0.30).

<p align="center"><img src="figures/m2_cca_layers.png" width="600"></p>

**HuBERT-large-korean: 93.15%.** The larger Korean model adds 0.25%p, almost all of it on utterances under 2 s. The submitted checkpoint (seed 42) scores 93.14%. Of the final model's 6.85%p error, 4.75%p is masked utterances and most of the rest is voice under 2 s.

<p align="center"><img src="figures/m2_large_vs_base_table.png" width="420"></p>

[notebook](mission2/notebook/MISSION2.ipynb)

## Mission 3. Patient symptoms: macro F1 0.668

**TF-IDF + LR: 0.415.** Precision is higher than recall for every symptom, and the model predicts only 0.38× as many positives as there are.

**Korean encoders: 0.597–0.612.** KLUE-RoBERTa, KoELECTRA, KcELECTRA and A.X-Encoder fine-tuned with plain BCE still predict only 0.73–0.76× as many positives as there are.

**Fix the loss, not the threshold: 0.643–0.646.** Weighting positives by √(neg/pos) in the loss, with the threshold left at 0.5, brings predicted/true to about 1 and adds 0.03–0.05 macro F1. Plain neg/pos overshoots (1.3–1.5×).

<p align="center"><img src="figures/m3_weighted_bce_table.png" width="760"></p>

**LLMs: 0.668 with Kanana-1.5-8B.** Going from base to large encoders adds 0.004. Korean LLMs with LoRA and a classification head add another 0.010–0.013, and averaging Kanana's three seeds gives 0.668.

<p align="center"><img src="figures/m3_final_table.png" width="620"></p>

**Behavior test.** Both trained models are kept fixed and the Validation transcripts are shuffled in three ways that keep every word (below, `/` marks utterance boundaries). For the positives each model gets right on the original text, we count how many it still gets right.

<p align="center"><img src="figures/m3_behavior_method_table.png" width="760"></p>

Positives that only Kanana gets right survive full shuffling 44.1% of the time, against 53.4% for positives only KLUE-RoBERTa-large gets right, so the LLM's extra hits depend more on word order.

<p align="center"><img src="figures/m3_behavior_test.png" width="560"></p>

Many of the remaining errors are calls whose label does not match what was said, and symptoms that often come together (nausea, dizziness, vomiting) are confused with each other. [notebook](mission3/notebook/MISSION3.ipynb)

## Mission 4. Symptoms while the call is in progress: 4-1 0.537, 4-2 0.520

The transcript arrives piece by piece and the model sees only the call so far, while the label is the one for the whole call.

### 4-1. A prediction at every piece (IoU, averaged over pieces)

**Analysis.** The Mission 3 model scores 0.627 on the whole call but 0.490 over all pieces. Early in the call no symptom reaches 0.5 and the empty answer scores 0, although the probabilities still rank the true symptoms higher (ROC-AUC 0.589 at the empty moments).

**Design: calibration head.** With the LLM frozen, a 769-parameter MLP reads a symptom's logit, the other eight logits and log t, and corrects the logit. The threshold stays at 0.5. The 0/1 answer cannot be differentiated, so the head is trained to maximize the expected IoU of the answer (Nowozin, 2014).

<p align="center"><img src="mission4/notebook/figures/iou_head_structure.png" width="340"></p>

**Design: per-piece training.** The LLM is causal, so one forward pass gives a prediction at the end of every piece. The Mission 3 loss is averaged over the pieces, and the LoRA updates of three seeds are averaged into one adapter.

**Result.** The head adds 0.034, per-piece training adds 0.010 only together with the head, and the seed ensemble gives 0.5373.

<p align="center"><img src="figures/m4_per_piece_table.png" width="700"></p>

With the head, the empty answers at pieces 1–3 (43–53%, hatched) disappear, and the score rises most early in the call.

<p align="center"><img src="figures/m4_calibration_head.png" width="440"></p>

### 4-2. One answer per call, and when to give it (macro F1 × earliness)

The model stops once per call, with a 0.5 rule and without knowing the length of the call. Stopping every call at the same piece gives 0.446 at best.

**Design: stop head.** With the LLM frozen, an MLP outputs a stop probability at every piece, and the call stops when it first reaches 0.5 (from the 5th piece on). Head ① reads log t and the nine symptom probabilities, and head ② also reads the LLM's hidden state. The loss follows ELECTS (Rußwurm et al., 2023): the symptom loss where the head is likely to stop, minus a reward for stopping early and correctly.

<p align="center"><img src="mission4/notebook/figures/stop_head_structure.png" width="400"></p>

**Result.** 0.507 with head ①, 0.518 with head ②, and 0.520 with the seed ensemble.

<p align="center"><img src="figures/m4_stop_head_table.png" width="700"></p>

**Analysis: what the hidden state adds.** Head ② gains most in the calls it stops one piece later than head ① (below). We then took the direction in the hidden state that predicts whether waiting is better than stopping, after removing what the probabilities and log t explain (the delay score; its label uses the answer, so it is for analysis only). Erasing it from the input of head ② lowers 0.518 to 0.511, while erasing a control direction changes nothing. The delayed calls are those where the caller is still describing a medical history or how the accident happened.

<p align="center"><img src="figures/m4_stop_time_shift.png" width="560"></p>

[notebook](mission4/notebook/MISSION4.ipynb)

## Run

```
mission{1,2,3,4}/
  inference.py, model.py       submitted inference, one command per task
  requirements.txt, README.md  environment, command, model size and inference time
  notebook/MISSION{N}.ipynb    experiments, executed, in the order of the slides
  notebook/code/               training and analysis scripts (missions 2, 3 and 4)
  notebook/figures/            model diagrams (mission 4)
```

```bash
cd mission2
pip install -r requirements.txt
python inference.py --audio_dir <wav folder> --label_dir <json folder> --ckpt_path model.pt --output ./outputs/mission2.csv
```

The data (AI-Hub) and the trained weights are not in this repository. All paths are relative to the repository: put the competition data (its `Training/` and `Validation/` folders) in `data/`. The Mission 2 training scripts read the utterances from a decoded 8 kHz cache in `mission2/notebook/audio_cache/` (`{split}.int16.bin` with `{split}.index.npz`). Pretrained models are downloaded from Hugging Face by the training scripts (`team-lucid/hubert-large-korean`, `kakaocorp/kanana-1.5-8b-base`, ...). Mission 3 inference loads Kanana from `mission3/kanana-1.5-8b-base/`, and Mission 4 from `mission4/kanana-1.5-8b-base/`:

```bash
huggingface-cli download kakaocorp/kanana-1.5-8b-base --local-dir mission3/kanana-1.5-8b-base
```

Mission 4 inference takes `--mission 4-1` or `--mission 4-2`, and its training scripts take the data folder as `--data_dir` ([mission4/README.md](mission4/README.md)).

Mission 1 includes model code from [WeSpeaker](https://github.com/wenet-e2e/wespeaker) (Apache-2.0, `mission1/licenses/`), and Mission 2 the ResNetSE34V2 code from [voxceleb_trainer](https://github.com/clovaai/voxceleb_trainer) (MIT).

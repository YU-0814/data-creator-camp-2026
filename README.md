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

The transcript arrives piece by piece and the model sees only the call so far. The label is the one for the whole call, so a symptom mentioned later is already part of the answer at the first piece.

### 4-1. A prediction at every piece

The score of a piece is the IoU between the predicted and the true symptom sets. It is averaged over the pieces of a call and then over calls.

**Mission 3 models give no answer early in the call: 0.490.** Kanana scores 0.627 on the whole call but 0.490 averaged over all pieces. Early on no symptom reaches 0.5, so the prediction is empty and the piece scores 0 (43–53% of the predictions at pieces 1–3). The probabilities still rank the symptoms at those moments (ROC-AUC 0.589, average of three LLMs). Below, the score at piece t (solid), its average over pieces (dashed) and the score on the whole call (dotted).

<p align="center"><img src="figures/m4_score_by_piece.png" width="760"></p>

**Calibration head: 0.524.** A 769-parameter MLP takes the nine logits and log t and corrects the logits. Symptoms with a corrected probability of 0.5 or more are selected, so the threshold stays at 0.5. The LLM is frozen and the head is trained on the Train set to maximize the expected IoU (Nowozin, 2014). Empty predictions at pieces 1–3 go to 0%. Top: the answers at piece t (empty, all wrong, partly right, all right) without the head (hatched) and with it (solid). Bottom: the score at piece t.

<p align="center"><img src="figures/m4_calibration_head.png" width="440"></p>

**Per-piece training with the head: 0.534, seed ensemble 0.537.** Training the LLM with the loss averaged over every piece changes little by itself (0.489) and adds 0.010 together with the head. Averaging the LoRA weights of the three seeds gives 0.537. Rows: the Mission 3 model and per-piece training, each without and with the head, and the seed ensemble.

<p align="center"><img src="figures/m4_per_piece_table.png" width="700"></p>

### 4-2. One answer per call, and when to give it

The model stops once per call and only the answer at that piece is scored: macro F1 × earliness, where earliness is higher the earlier the stop (a stop before piece 5 counts as piece 5). The stop decision also uses 0.5, and the total length of the call cannot be used. The answer is the symptoms with probability 0.5 or more from the per-piece LLM, without the calibration head.

**The same stop time for every call: 0.446.** With a later stop, macro F1 (blue) rises and earliness (gray) falls. Their product (red) is highest at piece 11 (average of three LLMs).

<p align="center"><img src="figures/m4_fixed_stop_time.png" width="560"></p>

**Stop head: 0.507 with the probabilities, 0.518 with the hidden state.** An MLP outputs a stop probability at each piece and the call stops at the first piece from the 5th on where it is 0.5 or more. One head sees log t and the nine symptom probabilities, the other also sees the LLM's hidden state. The LLM and its classifier are frozen. The loss follows ELECTS (Rußwurm et al., 2023): the BCE of the symptom prediction weighted by the probability of first stopping at each piece, plus a reward for stopping early and correctly. The seed ensemble of the hidden-state head gives 0.520. Columns: fixed stop time, stop head with the probabilities, stop head with the hidden state and the probabilities, and its seed ensemble (Val, 3 seeds, mean ± std).

<p align="center"><img src="figures/m4_stop_head_table.png" width="700"></p>

**What the hidden state adds.** Compared with the probability head, the gain is largest in calls stopped one piece later and disappears when the stop is much later. Below, the change in the 4-2 score (red) by how many pieces later (right) or earlier (left) the hidden-state head stops.

<p align="center"><img src="figures/m4_stop_time_shift.png" width="560"></p>

To see what the head reads, every moment is labeled by whether waiting or stopping gives the higher 4-2 score (for analysis only: the label uses the answer and the length of the call), the part explained by the probabilities and log t is removed, and the direction in the hidden state that predicts the label is taken as a delay score (TCAV, Kim et al., 2018; LEACE, Belrose et al., 2023). Erasing the delay score from the hidden state lowers the head from 0.518 to 0.511, while erasing a control score built from shuffled labels leaves it at 0.518. In the calls where it delays the stop, the caller is often still describing a medical history or how the accident happened.

<p align="center"><img src="figures/m4_delay_score_table.png" width="420"></p>

[notebook](mission4/notebook/MISSION4.ipynb), model diagrams in [mission4/notebook/figures](mission4/notebook/figures)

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

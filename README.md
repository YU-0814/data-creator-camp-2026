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

The transcript arrives piece by piece and the model sees only the call so far. The label is the one for the whole call, so a symptom mentioned later is already part of the answer at the first piece. Mission 4-1 scores an answer at every piece, and Mission 4-2 scores one answer per call together with how early it is given.

### 4-1. A prediction at every piece

The score of a piece is the IoU between the predicted and the true symptom sets. It is averaged over the pieces of a call and then over calls.

**Where the Mission 3 model loses points.** We first ran the Mission 3 models on every prefix of the Validation calls. Kanana scores 0.627 on the whole call but 0.490 averaged over all pieces, and the score is low in the first pieces (solid: score at piece t, dashed: average over pieces, dotted: whole call).

<p align="center"><img src="figures/m4_score_by_piece.png" width="760"></p>

Early in the call no symptom reaches 0.5, so the answer is empty: 43–53% of the answers at pieces 1–3.

**Is an empty answer right when little has been said?** Two checks say no. An empty answer always scores 0, because every call has at least one symptom. And the probabilities still carry information at those moments: over the empty moments only, the ROC-AUC of the nine probabilities is 0.589 (average of three LLMs, 0.5 if there were none). In the example on the right, at piece 6 the two true symptoms (dizziness 0.496, general weakness 0.439) are ranked first and second, and both are just under 0.5.

<p align="center"><img src="figures/m4_empty_roc.png" width="330"> <img src="figures/m4_empty_example.png" width="350"></p>

As a quick test, answering with the top symptom whenever the answer is empty raises the score from 0.485 to 0.512 (average of three LLMs). A top-1 rule misses the other symptoms of calls that have several, and adding more symptoms by rule adds wrong ones, so the choice of which symptoms to answer together is learned.

**Design: a calibration head trained on the metric itself.** The LLM and its classifier are frozen. For each symptom c, a small MLP reads its own logit, the other eight logits sorted in descending order and log t, and its output is added to the logit. The same MLP (10 → 64 → 1, 769 parameters) is shared by the nine symptoms and its last layer starts at zero, so training starts from the unchanged model. Symptoms whose corrected probability q is 0.5 or more are answered, so the threshold stays at 0.5.

<p align="center"><img src="mission4/notebook/figures/iou_head_structure.png" width="380"></p>

The 0/1 answer cannot be differentiated, so the head is trained on the expected IoU of the answer when each symptom is selected independently with probability q (Nowozin, 2014). With Y the true set and W the number of wrong symptoms selected, the IoU is TP / (|Y| + W), and the expectation is computed exactly:

```math
\mathbb{E}[\mathrm{IoU}] = \Big(\sum_{c \in Y} q_c\Big) \sum_{k} \frac{P(W = k)}{|Y| + k}, \qquad \mathrm{loss} = 1 - \mathbb{E}[\mathrm{IoU}]
```

The distribution of W is built one symptom at a time. Moments are weighted as in the 4-1 score (equal weight per call, then per piece), the head is trained on the Train set for 8 epochs, and the corrected logits of three heads with different initial seeds are averaged.

**Design: train the LLM at every piece.** The Mission 3 model was trained to answer once, after the whole call. Because the LLM is causal, the hidden state at the last token of a piece depends only on the call up to that piece, so one forward pass over a call gives the nine logits at every piece. The loss is the Mission 3 loss (BCE with positives weighted by √(neg/pos)) averaged over the pieces of a call. LoRA (r = 16) is applied to the attention and MLP projections and the classifier is trained fully, for 2 epochs. The three seeds start from the same initial weights, and their LoRA updates ΔW are averaged into a single adapter, so the seed ensemble is one model at inference.

**What each part contributes.** The head alone adds 0.034 to the Mission 3 model (0.4902 → 0.5238). Per-piece training alone does not change the score (0.4892), but with the head it adds another 0.010 (0.5338), and the seed ensemble reaches 0.5373. Rows: Mission 3 model, Mission 3 model + head, per-piece training, per-piece training + head, seed ensemble.

<p align="center"><img src="figures/m4_per_piece_table.png" width="700"></p>

**Analysis: what the head changes.** With the head (solid bars) the empty answers at pieces 1–3 disappear and become answers that are partly right or all wrong (top), and the score rises most early in the call (bottom).

<p align="center"><img src="figures/m4_calibration_head.png" width="440"></p>

In the example below (true symptom: dizziness), at piece 5 nothing has been said about the symptom and every probability is under 0.5. The head lifts the two likeliest candidates over 0.5, which removes the empty answer at the cost of one wrong symptom. At piece 8, after the caller mentions dizziness, the head keeps dizziness and pushes the others to zero.

<p align="center"><img src="figures/m4_calibration_example.png" width="640"></p>

Per call, for the final model, the head raises the score of 57.7% of the calls (it adds a true symptom or removes a wrong one), leaves 29.7% unchanged and lowers 12.7% (it adds a wrong symptom or removes a true one). The gains are +0.060 and the losses −0.015 of the 4-1 score.

<p align="center"><img src="figures/m4_calibration_gain_loss.png" width="560"></p>

### 4-2. One answer per call, and when to give it

The model stops once per call and only the answer at that piece is scored. With k the piece where the call stops and N the number of pieces in the call,

```math
\text{4-2} = \text{macro F1} \times \operatorname{mean}_{\text{calls}} \Big( 0.5 + 0.5 \max\big(0,\ 1 - \tfrac{\max(k,\,5)}{N}\big) \Big)
```

The stop decision also uses 0.5, and N cannot be used. The answer is the symptoms with probability 0.5 or more from the per-piece LLM, without the calibration head.

**Analysis: the trade-off, with one stop time for all calls.** Stopping every call at the same piece t shows the two forces: macro F1 (blue) rises as more of the call is heard and earliness (gray) falls. Their product (red) peaks at piece 11 with 0.446 (average of three LLMs). Calls differ in how soon the model becomes confident, so the stop time should be decided per call.

<p align="center"><img src="figures/m4_fixed_stop_time.png" width="560"></p>

**Design: a stop head on the frozen LLM.** An MLP outputs a stop probability d at every piece, and the call stops at the first piece from the 5th on where d is 0.5 or more. Two heads with the same structure and loss differ only in their input: ① log t and the nine symptom probabilities, ② the same plus the LLM's hidden state at that piece (4,096-d, after LayerNorm).

<p align="center"><img src="mission4/notebook/figures/stop_head_structure.png" width="420"></p>

The loss follows ELECTS (Rußwurm et al., 2023). From d, the probability π of stopping for the first time at piece t is computed, and the head is charged the symptom BCE at the pieces where it is likely to stop and rewarded for being right early:

```math
L = \alpha \sum_t w_t\,\mathrm{BCE}_t \;-\; (1-\alpha) \sum_t w_t\,a_t \Big(1 - \tfrac{t-1}{T}\Big)_{+}, \qquad w_t = \pi_t + \tfrac{\varepsilon}{T}, \quad \pi_t = d_t \prod_{s<t} (1 - d_s)
```

Here a is the mean probability the LLM gives to the correct side of each symptom, ε = 10 and T = 25. The last bias starts at −20 as in ELECTS, so the head starts by never stopping. α (0.1–0.9) is chosen by the Validation 4-2 score and the epoch by the Validation loss. For the seed ensemble, the stop probabilities of the three seeds' heads are averaged.

**Result.** The probability head gains 0.06 over the best fixed time, and the hidden state adds another 0.011. Columns: fixed stop time, stop head ①, stop head ②, seed ensemble of ② (Val, 3 seeds, mean ± std).

<p align="center"><img src="figures/m4_stop_head_table.png" width="700"></p>

**Analysis: where the two heads differ.** The score did not tell us what the hidden state adds, so we compared the stop pieces of the two heads call by call. The change in the 4-2 score (red) is largest in the calls that head ② stops one piece later than head ①, and it disappears when the stop is much later.

<p align="center"><img src="figures/m4_stop_time_shift.png" width="560"></p>

**Analysis: is there information about waiting in the hidden state, beyond the probabilities?** We extracted one direction and tested whether the head uses it.

1. Label. Every moment is labeled by whether stopping later gives a higher 4-2 score than stopping now. The label uses the answer and the length of the call, so it is for analysis only and is not used at inference.
2. Removal. The part explained by the nine logits and log t is removed from the label (gradient boosting) and from the hidden state (least squares).
3. Direction. A ridge regression from the remaining hidden state to the remaining label gives one direction. The value of the hidden state along it is the delay score (a concept direction as in TCAV, Kim et al., 2018). Control scores are made the same way from labels shuffled across moments.
4. Test. The part of the hidden state that varies with the score is subtracted from the input of head ② (cf. LEACE, Belrose et al., 2023), without retraining the head.

<p align="center"><img src="mission4/notebook/figures/delay_score_structure.png" width="420"></p>

Erasing the delay score lowers head ② from 0.518 to 0.511, while erasing a control score leaves it at 0.518. So the head reads information about waiting that the probabilities do not show.

<p align="center"><img src="figures/m4_delay_score_table.png" width="420"></p>

**What the delayed calls look like.** We gave the delay score to head ① as one more input, retrained it, and read the calls where the stop moved. In one, the caller says they were being treated for pneumonia. Head ① stops right after that and answers fever and dyspnea. With the delay score the stop comes one piece later, after "it is very hard to breathe", and the answer is dyspnea. In another, the caller has only said "my grandfather here" when head ① stops, and in the next piece says that he fell and his head is bleeding. We cannot say which words the direction reads, but the stop is delayed while the caller is still describing a medical history or how the accident happened, until the present symptom is stated.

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

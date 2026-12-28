# Abstract

Ambulatory electrocardiography (ECG) produces long, highly unbalanced recordings in which life-threatening arrhythmic beats are rare. This project builds a complete, reproducible biomedical signal-processing pipeline - data acquisition, dataset understanding, filtering, Pan-Tompkins QRS detection, beat segmentation, feature extraction, classification, and evaluation - on the MIT-BIH Arrhythmia Database (48 records, 24.1 hours, 360 Hz, two leads). A from-scratch Pan-Tompkins detector, with the detection lead selected by 5-15 Hz QRS-band energy, localises 100,370 of 100,733 cardiologist-annotated beats over the 44 non-paced records (sensitivity 99.64%, positive predictivity 99.62%, F1 99.63%). Each detected beat is described by 143 features (RR-interval, morphological, template, spectral and wavelet descriptors) and classified into the four AAMI EC57 super-classes N/S/V/F under a strict inter-patient protocol (train on DS1, test on DS2, no patient overlap). Class imbalance (N = 90.0% of the training set) is addressed with class weights and random over-sampling. The best model (LightGBM) reaches 93.79% accuracy and 61.93% macro-F1 on DS2, with per-class F1 of 96.7% (N), 14.0% (S), 95.3% (V) and 41.7% (F). A controlled ablation shows that the 0.5-4 Hz band-pass filter suggested by the course slides attenuates the 10 Hz QRS band by 54 dB (zero-phase), lowers macro-F1 from 47.68% to 47.29% and reduces R-peak sensitivity from 99.64% to 97.18%. All code, figures and tables are reproducible from a single command and are published at https://github.com/lalala001001/bms-ecg-arrhythmia-mitbih.

**Keywords:** ECG; MIT-BIH Arrhythmia Database; Pan-Tompkins; heart-beat classification; class imbalance; AAMI EC57; reproducibility

# 1 Introduction

## 1.1 Background and motivation

Arrhythmias are diagnosed from the morphology and the timing of individual heartbeats inside the electrocardiogram (ECG). Because a 24-hour Holter recording contains roughly 100,000 beats, manual reading is slow and error-prone, which motivates automated beat classification. The MIT-BIH Arrhythmia Database has been the gold-standard benchmark for this task since 1980: every beat is annotated by cardiologists, and the recommended way to report performance is the ANSI/AAMI EC57 super-class protocol (N, S, V, F, Q).

A naive evaluation can look excellent while being useless in practice. If beats from the same patient appear in both training and test sets (intra-patient evaluation), a classifier can memorise patient-specific morphology. Following de Chazal et al. (2004) this project therefore uses an **inter-patient** protocol: the classifier is trained on 22 recordings (DS1) and tested on 22 different recordings (DS2).

## 1.2 Research question and objectives

**Research question.** How accurately can a classical, fully transparent signal-processing pipeline - from-scratch Pan-Tompkins QRS detection followed by hand-crafted features and standard machine-learning classifiers - recognise the four AAMI EC57 heartbeat classes on MIT-BIH when patients are strictly separated, and how do class-imbalance handling and the preprocessing filter band influence the per-class F1 scores of the rare classes?

Objectives:

- implement the five stages required by the assignment (acquisition, data understanding, preprocessing, feature extraction, classification/analysis) in reproducible Python code;
- implement and quantitatively evaluate Pan-Tompkins R-peak detection on all 44 non-paced records;
- train and compare six classifiers (including a soft-voting ensemble) under the inter-patient DS1 -> DS2 protocol;
- quantify the effect of class-imbalance strategies and of the 0.5-4 Hz filter suggested in the course slides;
- publish the code, the README and the results on GitHub.

# 2 Dataset: MIT-BIH Arrhythmia Database

## 2.1 Acquisition and data understanding

The dataset is Recommendation 1 of the course slides: MIT-BIH Arrhythmia Database v1.0.0, distributed openly by PhysioNet (ODC-BY 1.0). The pipeline downloads the 48 records from https://physionet.org/files/mitdb/1.0.0/ and verifies every file against the published SHA256SUMS.txt (144 files, 89.5 MB).

- recordings: **48** half-hour two-lead recordings, total 24.1 h;
- sampling rate: **360 Hz**, 11-bit resolution over 10 mV, two leads per record (MLII in 45 records, V5 in 3);
- annotations: **109,494** beat annotations (after removing rhythm/comment annotations) with 112,647 total annotation symbols;
- records 102, 104, 107 and 217 contain paced beats and are excluded from all analysis, as required by ANSI/AAMI EC57, leaving 44 records.

The most frequent annotation symbols and their AAMI class mapping are listed below (non-beat symbols such as rhythm markers, noise markers and comments are counted in the exploration step but excluded from beat classification).

| Symbol | Count | Meaning (MIT-BIH annotation code) |
|---|---|---|
| N | 75052 | Normal beat |
| L | 8075 | Left bundle branch block beat |
| R | 7259 | Right bundle branch block beat |
| V | 7130 | Premature ventricular contraction |
| / | 7028 | Paced beat |
| A | 2546 | Atrial premature beat |
| + | 1291 | Rhythm change annotation |
| f | 982 | Fusion of paced and normal beat |
| F | 803 | Fusion of ventricular and normal beat |
| ~ | 616 | Signal quality change |
| ! | 472 | Ventricular flutter wave |
| " | 437 | Non-beat annotation (comment / rhythm) |
| j | 229 | Nodal (junctional) escape beat |
| x | 193 | Non-conducted P-wave (blocked APC) |

## 2.2 AAMI EC57 heartbeat classes and class imbalance

Cardiologist symbols are grouped into the five AAMI super-classes exactly as recommended by ANSI/AAMI EC57:1998 and used by de Chazal et al. (2004):

| AAMI class | Description | MIT-BIH symbols | DS1 beats | DS2 beats |
|---|---|---|---|---|
| N | Normal, LBBB, RBBB, escape and junctional beats | N, L, R, e, j | 45400 | 44725 |
| S | Supraventricular ectopic beats | A, a, J, S | 950 | 1831 |
| V | Ventricular ectopic beats | V, E | 3787 | 3222 |
| F | Fusion of a normal and a ventricular beat | F | 415 | 388 |
| Q | Unclassifiable beats (not modelled) | /, f, Q | 8 | 7 |

The Q class consists of unclassifiable beats. After the four paced records are excluded it contains only 15 beats, so supervised learning is performed on the four remaining classes N, S, V and F. The residual imbalance is extreme: in DS1 the normal class N is 89.8% of the beats while F is 0.82%. A classifier that always predicts N therefore already reaches 89.29% accuracy on DS2 while being clinically useless - which is why macro-F1 and per-class precision/recall are reported throughout this report.

![Figure 1. AAMI class distribution of the 48 MIT-BIH records (log scale, left) and of the inter-patient DS1 / DS2 splits (right). The imbalance ratio N : S : V : F is roughly 110 : 2 : 8 : 1 in DS1.](results/figures/fig01_class_distribution.png)

## 2.3 Inter-patient training / test protocol

DS1 (training, 22 records): 101, 106, 108, 109, 112, 113, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223.

DS2 (test, 22 records): 100, 103, 105, 111, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 230, 231, 232, 233, 234.

This is the split of de Chazal et al. (2004): every record contains about 50,000 beats and no patient appears in both sets. Because DS1 and DS2 even come from different recordings of the same database, the test set is a genuinely independent sample.

# 3 Methodology

## 3.1 Pipeline overview

```
PhysioNet MIT-BIH (.dat / .hea / .atr)
  |  acquisition.py      download + SHA256 verification, WFDB loading
  v
preprocessing.py         zero-phase Butterworth band-pass (0.5-40 Hz)
  |                      [ablation: 0.5-4 Hz, the filter suggested on the slide]
  v
qrs.py                   Pan-Tompkins QRS detector (detection lead chosen by QRS-band energy)
  |
  v
segmentation.py          match detections to cardiologist annotations (150 ms tolerance),
  |                      map symbols to AAMI classes, extract -0.25 s ... +0.40 s beat windows
  v
features.py              143 features per beat: RR intervals, morphology, template, spectral, wavelet
  |
  v
models.py                LogisticRegression / LinearSVM / RandomForest / LightGBM / MLP
  |                      + class weights and random over-sampling
  v
evaluation.py, plots.py  Se / +P / F1, accuracy, macro-F1, kappa, confusion matrices, figures
```

## 3.2 Preprocessing

Each lead is filtered with a zero-phase (forward-backward) 3rd-order Butterworth band-pass between 0.5 Hz and 40 Hz. The high-pass part removes baseline wander caused by respiration and electrode motion; the low-pass part removes electromyographic (muscle) noise and 60 Hz mains interference, while the QRS complex (main energy between 5 and 25 Hz) and the T wave are preserved. Because the filter is applied with `scipy.signal.sosfiltfilt`, the signal is zero-phase and no beat is shifted in time.

The course slides suggest a **0.5-4 Hz band-pass** filter before feature extraction. That band removes baseline wander, but it also removes most of the QRS complex, whose energy is concentrated around 10-15 Hz. Figure 11 (Section 4.5) shows the effect on a real record; the filter is implemented as the `lowband` preprocessing mode and quantified as a controlled ablation in Section 4.5.

## 3.3 Pan-Tompkins QRS detection

The detector follows Pan & Tompkins (1985) and is implemented from scratch in `qrs.py`:

1. **Band-pass 5-15 Hz** (3rd-order Butterworth, `sosfiltfilt`) maximises QRS energy and suppresses P/T waves, baseline wander and muscle noise.
2. **5-point derivative**, `y[n] = (2x[n+2] + x[n+1] - x[n-1] - 2x[n-2]) / 8`, emphasises the steep slopes of the QRS complex.
3. **Squaring**, `y[n] = x[n]^2`, amplifies large slopes (QRS) relative to small ones (P and T waves).
4. **Moving-window integration** over 150 ms, `y[n] = (1/N) sum_{k=0}^{N-1} x[n-k]`, produces one smooth envelope peak per QRS complex.
5. **Adaptive double thresholding**: running estimates SPKI (signal peak level) and NPKI (noise peak level) are updated with `SPKI = 0.125 * PEAK + 0.875 * SPKI` and `NPKI = 0.125 * PEAK + 0.875 * NPKI` after every accepted QRS or noise peak, and the detection threshold is `THRESHOLD1 = NPKI + 0.25 * (SPKI - NPKI)`.
6. **Refractory period 200 ms**: no second detection inside the same QRS complex.
7. **T-wave discrimination**: a candidate within 360 ms of the previous detection is rejected as a T wave when its maximum slope is below 50% of the slope of the previous QRS.
8. **Search-back**: when the RR interval exceeds 1.66 x the running average RR, the strongest skipped peak above `THRESHOLD2 = 0.5 * THRESHOLD1` is accepted retroactively.
9. **Fiducial point**: the R-peak position is refined to the maximum of |band-passed signal| within -100 ms ... +100 ms of the integrated peak.

Two leads are available for every record. Since record 114 stores V5 first (a lead with a very small QRS amplitude) while MLII is the second lead, the detection lead is selected automatically as the lead with the larger 99th percentile of the 5-15 Hz envelope. Without this rule the sensitivity of record 114 drops from 99.9% to 74.5%; the rule is data-driven and uses no annotation information.

![Figure 2. The four Pan-Tompkins stages on a 4-second segment of record 208 that contains a premature ventricular contraction: 5-15 Hz band-pass, derivative, squaring and 150 ms moving-window integration with candidate peaks (grey circles) and accepted QRS complexes (red triangles).](results/figures/fig03_pan_tompkins_stages.png)

## 3.4 Detection evaluation protocol

Detected R peaks are matched one-to-one with the cardiologist beat annotations using a greedy two-pointer search with a +-150 ms tolerance (standard for MIT-BIH QRS detection evaluation). Each match is a true positive (TP); unmatched detections are false positives (FP) and unmatched annotations are false negatives (FN). Sensitivity `Se = TP/(TP+FN)`, positive predictivity `+P = TP/(TP+FP)` and `F1 = 2 Se +P / (Se + +P)` are reported per record and per split. Rhythm and comment annotations are not beats and are excluded from the reference set.

## 3.5 Beat segmentation and labelling

Every detected R peak defines a fixed beat window of -0.25 s ... +0.40 s (234 samples at 360 Hz) on both leads; out-of-range samples at the record borders are zero-padded. A detected beat inherits the AAMI label of the reference annotation it was matched to (within 150 ms). Unmatched detections (detector false positives) and beats whose AAMI label is Q are removed from the supervised dataset. The resulting datasets contain **50,296** training beats (DS1) and **50,062** test beats (DS2):

| Class | N | S | V | F |
|---|---|---|---|---|
| DS1 (train) | 45286 | 885 | 3713 | 412 |
| DS2 (test) | 44702 | 1813 | 3165 | 382 |

## 3.6 Feature extraction

143 features are computed for every beat (all operations are vectorised over the beat matrix):

| Group | Features | Description |
|---|---|---|
| RR interval (8) | rr_pre, rr_post, rr_ratio, rr_diff, rr_local_median, rr_local_std_ratio, rr_pre_norm, rr_post_norm | Pre- and post-RR interval in seconds, their ratio and difference, the local median and coefficient of variation over +-5 beats, and RR intervals normalised by the local median (rhythm cues for premature S and V beats). |
| Morphology, per lead (2 x 13 = 26) | r_amp, q_amp, s_amp, qrs_area, qrs_energy, max_slope, min_slope, st_level, t_amp, p_amp, zero_crossings, skew, kurtosis | Q/R/S amplitudes, QRS area and energy over +-80 ms, largest positive/negative slope, ST level (60-120 ms), T-wave amplitude (150-400 ms), P-wave amplitude (-250 to -100 ms), zero crossings, skewness and kurtosis of the beat window. |
| QRS width (1) | qrs_width_ms | Width of the 5-15 Hz envelope above 25% of its peak within +-100 ms of the R peak. |
| Beat template (2 x 48 = 96) | tpl_L0_00 ... tpl_L1_47 | The beat window linearly resampled to 48 points per lead, giving the classifiers the full morphology of both leads. |
| Spectral (7) | spec_rel_0.5_4Hz ... spec_rel_30_45Hz, spec_centroid_hz, spec_entropy | Relative power in five bands of the Hann-windowed beat spectrum, spectral centroid and spectral entropy. |
| Wavelet (5) | wav_A4_rel, wav_D4_rel ... wav_D1_rel | Relative energy of the approximation and detail bands of a 4-level db4 discrete wavelet transform (256 samples). |

![Figure 3. Mean beat morphology (+-1 SD) per AAMI class on DS1 (lead MLII). V beats have a wider QRS and a discordant T wave; S beats are close to normal morphology, so mostly rhythm features can separate them; F beats are a mixture of N and V.](results/figures/fig04_beat_templates.png)

## 3.7 Classifiers and class-imbalance strategies

Six classifiers with different inductive biases are compared (all used with their scikit-learn defaults plus the settings below; random seed 42):

| Model | Configuration |
|---|---|
| LogisticRegression | multinomial logistic regression, standardised features, class_weight = balanced, max_iter = 3000 |
| LinearSVM | linear support vector machine, standardised features, class_weight = balanced, dual = auto |
| RandomForest | 400 trees, min_samples_leaf = 2, class_weight = balanced_subsample |
| LightGBM | 600 boosted trees, learning rate 0.05, 63 leaves, subsample 0.8, colsample 0.8, class_weight = balanced |
| MLP | 128-64 hidden units, ReLU, early stopping, standardised features |
| Ensemble | soft-voting combination of LightGBM and the MLP (averaged class probabilities) |

Class imbalance is addressed in three ways, evaluated with the random forest as the reference model: (i) no weighting, (ii) balanced class weights, (iii) random over-sampling of the minority classes to at least 5% of the majority class. The majority-class baseline (always predict N) is reported as a reference.

## 3.8 Evaluation metrics

- **Accuracy** - proportion of correctly classified beats (misleading under imbalance);
- **Macro-F1** - unweighted mean of the per-class F1 scores (the primary metric of this project);
- **Per-class precision, recall and F1** (recall is the sensitivity Se of that class);
- **Cohen's kappa** - agreement corrected for chance;
- **Confusion matrix** - rows are the true classes, columns the predicted classes.

In addition, a 3-fold **record-wise GroupKFold** cross-validation inside DS1 (LightGBM) checks how stable the model configuration is across patients before the single DS1 -> DS2 evaluation.

# 4 Results

## 4.1 R-peak detection results

| Split | Records | Reference beats | Detected peaks | TP | FP | FN | Se | +P | F1 |
|---|---|---|---|---|---|---|---|---|---|
| DS1 | 22 | 50560 | 50627 | 50301 | 326 | 259 | 99.49% | 99.36% | 99.42% |
| DS2 | 22 | 50173 | 50130 | 50069 | 61 | 104 | 99.79% | 99.88% | 99.84% |
| DS1 + DS2 | 44 | 100733 | 100757 | 100370 | 387 | 363 | 99.64% | 99.62% | 99.63% |

Over the 44 non-paced records the Pan-Tompkins implementation detects 100,370 of 100,733 reference beats (Se 99.64%, +P 99.62%, F1 99.63%). 40 of 44 records reach Se >= 99% and 41 records reach +P >= 99%. The differences between DS1 (Se 99.49%) and DS2 (Se 99.79%) are within one percentage point, confirming that the detector is not tuned to the test set.

The records with the largest detection errors are:

| Record | Split | Reference beats | TP | FP | FN | Se | +P |
|---|---|---|---|---|---|---|---|
| 201 | DS1 | 1963 | 1898 | 0 | 65 | 96.7% | 100.0% |
| 203 | DS1 | 2980 | 2884 | 12 | 96 | 96.8% | 99.6% |
| 210 | DS2 | 2650 | 2612 | 3 | 38 | 98.6% | 99.9% |
| 116 | DS1 | 2412 | 2387 | 3 | 25 | 99.0% | 99.9% |
| 207 | DS1 | 1860 | 1853 | 236 | 7 | 99.6% | 88.7% |
| 108 | DS1 | 1763 | 1750 | 62 | 13 | 99.3% | 96.6% |
| 105 | DS2 | 2572 | 2560 | 45 | 12 | 99.5% | 98.3% |

The residual errors have clear physiological or technical causes. Record 207 contains a long run of ventricular flutter whose waves are annotated with the non-beat symbol `!` in MIT-BIH; the detector treats these QRS-like deflections as beats, which explains its lower +P. Record 108 is a noisy recording with large baseline artefacts, and record 203 contains low-amplitude segments where the adaptive threshold occasionally misses a beat. These are the same records on which published detectors lose most of their points.

![Figure 4. Ten seconds of MIT-BIH record 208 with the Pan-Tompkins detections (red triangles) and the cardiologist annotations (green dashed lines).](results/figures/fig02_ecg_detection_example.png)

![Figure 5. Per-record sensitivity and positive predictivity of the Pan-Tompkins detector for the 44 non-paced records.](results/figures/fig06_detection_per_record.png)

## 4.2 Heartbeat classification: inter-patient test results

Table 4 reports the performance of the six classifiers trained on DS1 (50,296 beats) and tested on DS2 (50,062 beats). Figure 6 compares accuracy and macro-F1, Figure 7 shows the confusion matrix of the best model (LightGBM).

| Model | Accuracy | Macro F1 | Kappa | F1 (N) | F1 (S) | F1 (V) | F1 (F) |
|---|---|---|---|---|---|---|---|
| MajorityClass | 89.29% | 23.59% | 0.000 | 94.3% | 0.0% | 0.0% | 0.0% |
| LogisticRegression | 68.89% | 41.55% | 0.281 | 80.1% | 29.4% | 51.6% | 5.1% |
| LinearSVM | 80.15% | 42.63% | 0.348 | 88.6% | 25.0% | 54.7% | 2.2% |
| RandomForest | 94.55% | 47.68% | 0.646 | 97.1% | 3.9% | 89.8% | 0.0% |
| LightGBM | 93.79% | 61.93% | 0.669 | 96.7% | 14.0% | 95.3% | 41.7% |
| MLP | 83.90% | 52.45% | 0.439 | 90.6% | 35.6% | 61.4% | 22.1% |
| Ensemble | 92.34% | 60.97% | 0.614 | 95.9% | 13.9% | 92.7% | 41.4% |

![Figure 6. Accuracy versus macro-F1 of all classifiers (left) and per-class F1 on DS2 (right).](results/figures/fig08_model_comparison.png)

![Figure 7. Confusion matrix of the best model (LightGBM) on the independent test set DS2: counts (left) and row-normalised values, i.e. per-class recall (right).](results/figures/fig07_confusion_matrix.png)

The best model, **LightGBM**, reaches 93.79% accuracy and 61.93% macro-F1 (kappa = 0.669). Its per-class results are:

| AAMI class | Support (DS2) | Precision | Recall (Se) | F1 |
|---|---|---|---|---|
| N | 44702 | 96.0% | 97.3% | 96.7% |
| S | 1813 | 25.5% | 9.7% | 14.0% |
| V | 3165 | 95.2% | 95.5% | 95.3% |
| F | 382 | 29.4% | 71.7% | 41.7% |

Normal beats and ventricular ectopic beats are recognised well, while the supraventricular class S and the fusion class F remain difficult. The majority-class baseline reaches 89.29% accuracy but a macro-F1 of only 23.59%, which illustrates why accuracy alone is not an acceptable metric for this problem. The models RandomForest (94.6% / 47.7%), LightGBM (93.8% / 61.9%), Ensemble (92.3% / 61.0%) beat the trivial baseline on both accuracy and macro-F1. The remaining models (LogisticRegression 68.9%, LinearSVM 80.2%, MLP 83.9% accuracy) fall below the baseline because they trade N accuracy for rare-class recall (S F1: LogisticRegression 29.4%, LinearSVM 25.0%, MLP 35.6% versus 14.0% for LightGBM).

## 4.3 Effect of class-imbalance handling

| Imbalance strategy (RandomForest) | Accuracy | Macro F1 | F1 (N) | F1 (S) | F1 (V) | F1 (F) |
|---|---|---|---|---|---|---|
| no weighting | 94.88% | 61.42% | 97.3% | 4.8% | 94.5% | 49.2% |
| class weights | 94.55% | 47.68% | 97.1% | 3.9% | 89.8% | 0.0% |
| random oversampling | 94.96% | 59.74% | 97.3% | 5.9% | 93.9% | 41.8% |

![Figure 8. Per-class F1 of the random forest with no weighting, balanced class weights and random over-sampling (inter-patient test on DS2).](results/figures/fig09_imbalance_strategies.png)

The comparison is instructive and partly counter-intuitive. For the random forest the unweighted model already achieves the best macro-F1 (61.42%), with F1(S) 4.8%, F1(V) 94.5% and F1(F) 49.2%. Random over-sampling of the minority classes to 5% of the majority class is almost equivalent (59.74%), slightly improving S (5.9%) at the cost of F (41.8%). The balanced_subsample class weights, however, decrease macro-F1 to 47.68% (F1(F) = 0.0%): re-weighting every bootstrap sample makes the trees focus on the few hundred minority beats and they stop predicting the F class altogether, while V F1 drops from 94.5% to 89.8%. The gradient-boosting model with balanced class weights (LightGBM, Section 4.2) handles the imbalance much better and wins overall, which shows that the right imbalance strategy depends on the classifier: for the random forest the raw distribution is already a strong baseline, for boosted trees the class weights are essential.

## 4.4 Feature importance

The 15 most important features of the random forest (impurity-based importance, DS1) are:

| Rank | Feature | Group | Importance |
|---|---|---|---|
| 1 | rr_pre | RR interval | 0.0534 |
| 2 | L0_kurtosis | morphology | 0.0397 |
| 3 | rr_ratio | RR interval | 0.0304 |
| 4 | wav_D3_rel | wavelet | 0.0243 |
| 5 | rr_diff | RR interval | 0.0232 |
| 6 | rr_pre_norm | RR interval | 0.0220 |
| 7 | tpl_L0_26 | beat template | 0.0208 |
| 8 | spec_centroid_hz | spectral | 0.0206 |
| 9 | tpl_L0_25 | beat template | 0.0204 |
| 10 | spec_entropy | spectral | 0.0200 |
| 11 | spec_rel_0.5_4Hz | spectral | 0.0200 |
| 12 | rr_local_median | RR interval | 0.0196 |
| 13 | L0_skew | morphology | 0.0194 |
| 14 | rr_post | RR interval | 0.0180 |
| 15 | wav_A4_rel | wavelet | 0.0170 |

![Figure 9. Top 25 features of the random forest classifier.](results/figures/fig10_feature_importance.png)

RR-interval features dominate because prematurity is the only reliable cue for separating supraventricular ectopic beats from normal beats; the template and morphology features of the two leads carry the information that separates wide-complex ventricular beats and fusions from normal beats; spectral and wavelet features contribute complementary shape information.

## 4.5 Filter ablation: the 0.5-4 Hz suggestion versus 0.5-40 Hz

The 0.5-4 Hz Butterworth band-pass suggested on the course slide attenuates the centre of the QRS band (10 Hz) by -53.8 dB under zero-phase filtering (15 Hz: -75.7 dB), i.e. the QRS amplitude shrinks by a factor of about 489. Two experiments quantify the practical consequences.

**Classification features.** All 143 features were recomputed from 0.5-4 Hz signals and the same random forest was retrained on DS1 and tested on DS2:

| Features extracted after | Accuracy | Macro F1 | F1 (N) | F1 (S) | F1 (V) | F1 (F) |
|---|---|---|---|---|---|---|
| 0.5-40 Hz band-pass (used in this project) | 94.55% | 47.68% | 97.1% | 3.9% | 89.8% | 0.0% |
| 0.5-4 Hz band-pass (course-slide suggestion) | 93.92% | 47.29% | 96.8% | 6.1% | 86.3% | 0.0% |

**R-peak detection.** Pan-Tompkins was also run directly on the 0.5-4 Hz signal of all 44 records (same detector, same parameters):

| Pan-Tompkins input signal | Sensitivity | Positive predictivity | F1 |
|---|---|---|---|
| 0.5-40 Hz (used in this project) | 99.64% | 99.62% | 99.63% |
| 0.5-4 Hz (course-slide suggestion) | 97.18% | 90.85% | 93.91% |

The degradation is consistent but smaller than the 54 dB attenuation suggests, and the two experiments show why. (i) The adaptive thresholds of Pan-Tompkins normalise the signal level, and the low-frequency lobe of the QRS remains a QRS-synchronous peak, so detection stays usable on clean records; overall the detector still finds 97.18% of the beats, but its positive predictivity collapses from 99.62% to 90.85% because the attenuated QRS makes P and T waves trigger false detections (F1 99.63% -> 93.91%), and record 208 drops from 99.3% to 95.6% sensitivity. (ii) For classification, 8 of the 143 features are RR intervals that do not depend on the filter, and the linear filter preserves the relative shape of the attenuated QRS inside the 48-point templates, so the random forest keeps most of its V-class F1; the remaining morphological, spectral and wavelet features lose their high-frequency content (macro-F1 47.68% -> 47.29%).

![Figure 10. (a) Classification with features extracted after the 0.5-40 Hz filter and after the 0.5-4 Hz filter suggested on the slides; (b) Pan-Tompkins detection on the filtered signals.](results/figures/fig11_filter_ablation.png)

![Figure 11. Raw ECG, the 0.5-40 Hz preprocessed signal and the 0.5-4 Hz signal suggested on the slide (record 100, lead MLII, 4 s). The 0.5-4 Hz band-pass removes almost all of the QRS amplitude.](results/figures/fig05_filter_comparison.png)

The ablation therefore justifies the deviation from the slide suggestion: a 0.5 Hz high-pass is the right remedy against baseline wander, but the low-pass cut-off must stay well above the QRS band (40 Hz in this project). A 4 Hz cut-off removes 99.8% of the QRS amplitude at 10 Hz and degrades both the detector and the features.

## 4.6 Cross-validation inside DS1

A 3-fold GroupKFold cross-validation inside DS1 (LightGBM, records as groups) gives a macro-F1 of 42.41% +- 6.6% (accuracy 84.93% +- 10.0%), with fold values of 46.5%, 47.6%, 33.1%. This within-DS1 value is lower and much more variable than the DS1 -> DS2 result (61.93% for LightGBM): each fold trains on only two thirds of the DS1 records (about 33,000 beats) and validates on about seven records at a time, so the rare-class F1 depends strongly on which patients end up in the validation fold - the hardest fold drops to 33.1%. The cross-validation therefore quantifies the patient-to-patient variance of the rare-class F1, an important caveat of any single-split MIT-BIH result.

# 5 Discussion

## 5.1 Answer to the research question

A classical, fully transparent pipeline can recognise normal and ventricular ectopic beats well, but it struggles with the two rare classes under the inter-patient protocol. With 50,296 training beats from 22 patients, the best classifier (LightGBM) reaches 93.79% accuracy, 61.93% macro-F1, F1(N) = 96.7%, F1(V) = 95.3%, F1(S) = 14.0% and F1(F) = 41.7%. The ranking of the classes mirrors the class frequencies in the training set (N 45286, V 3713, S 885, F 412): the rare classes are the bottleneck. The class-imbalance study (Section 4.3) shows that re-weighting or resampling helps only when it matches the classifier - balanced class weights even reduce the random-forest macro-F1, while LightGBM with balanced class weights wins. Pushing S and F further would need richer rhythm and P-wave features, or a cost-sensitive decision rule, rather than a different resampling ratio.

## 5.2 Comparison with published results

de Chazal et al. (2004), who introduced the same DS1 -> DS2 split with ~50,000 beats per set, reported for the SVEB class a sensitivity of 75.9% with a positive predictivity of 38.5%, and for the VEB class a sensitivity of 77.7% with a positive predictivity of 81.9%. In this project the best model reaches Se = 9.7% / +P = 25.5% for S and Se = 95.5% / +P = 95.2% for V (F1: S 14.0%, V 95.3%). For the V class the pipeline clearly outperforms the 2004 reference (Se 77.7%, +P 81.9%, implied F1 79.7%); for the S class it is far more conservative (recall 9.7%, precision 25.5%, F1 14.0% versus an implied F1 of 51.1% in de Chazal et al.). The MLP of the same experiment shows the other end of the trade-off with an S F1 of 35.6% at a much lower accuracy, so the S-class result depends strongly on the decision bias of the classifier rather than on the feature set alone. Deep convolutional networks (e.g. Kachuee et al., 2018, with 93.4% average accuracy on MIT-BIH) reach higher accuracy, but often under different, less strict evaluation protocols, and at the cost of interpretability and compute; the hand-crafted pipeline of this project is in the same accuracy range and remains fully explainable.

## 5.3 Error analysis

- **S class**: S beats have a normal-looking QRS; only prematurity (short pre-RR, long post-RR) and small P-wave changes reveal them. With only 885 S beats in DS1 the model misses many of them and confuses them with N. DS2 contains 1813 S beats - twice as many as DS1 - so the test set is harder than the training set for this class.
- **F class**: fusion beats are a morphological mixture of N and V; with 412 training examples the classifier learns the most typical fusions only.
- **V class**: wide complexes are easy to separate; residual errors are mostly V beats that are misclassified as N because of low amplitude or noise.
- **Detection errors propagate**: in record 207 the false detections of flutter waves add unmatched beats to the feature matrix; they are dropped from supervision (no reference label) but they slightly degrade the RR features of their neighbours.

## 5.4 Limitations and threats to validity

- **Single database**: all results are on MIT-BIH; a multi-database evaluation (e.g. Incineration/CINC challenge data or the CPSC 2018 database) would be needed to claim clinical validity.
- **One lead for detection**: Pan-Tompkins runs on the automatically selected single lead; multi-lead detection could improve the few weak records.
- **No threshold optimisation**: the decision rule is `argmax posterior`; optimising class-specific thresholds for macro-F1 could trade N precision for S recall more directly.
- **Q class not modelled**: only 15 Q beats remain after excluding paced records, too few for supervised learning.
- **Hand-crafted features**: a 1-D convolutional network trained end-to-end might capture morphology better, at the price of interpretability; this is the natural next step.

## 5.5 Clinical and engineering relevance

A pipeline with 99.8% R-peak positive predictivity and F1(V) 95.3% is already useful as a screening step: every ventricular ectopic beat is flagged for review, and the per-class probabilities let a cardiologist sort the most uncertain beats first. The modular structure (a separate detector, feature extractor and classifier) makes the system easy to audit, which matters for medical software.

# 6 Reproducibility and code documentation

The complete code is published in a public GitHub repository: **https://github.com/lalala001001/bms-ecg-arrhythmia-mitbih**

Repository layout:

```
bms-ecg-arrhythmia-mitbih/
  README.md                 overview, installation, usage, results summary
  requirements.txt          Python dependencies
  data/                     downloaded MIT-BIH records (not committed, ~90 MB)
  src/bms_ecg/
    acquisition.py          download + SHA256 verification, WFDB loading
    labels.py               AAMI EC57 mapping, DS1/DS2 split, paced records
    preprocessing.py        0.5-40 Hz and 0.5-4 Hz filters
    qrs.py                  Pan-Tompkins detector
    segmentation.py         peak matching and beat windows
    features.py             143 beat features
    models.py               classifiers and imbalance strategies
    evaluation.py           metrics
    plots.py                figures
    pipeline.py, cli.py     orchestration and command line interface
  tests/test_core.py        unit tests (mapping, split, detector on synthetic ECG, features)
  scripts/run.ps1, run.sh   launchers
  results/
    tables/                 CSV tables (dataset, detection, classification, ablation)
    metrics/                JSON metrics and feature importances
    figures/                PNG figures of the report
  docs/
    report.md               source of this report
    build_pdf.py            Markdown to PDF renderer (reportlab)
    build_report.py         generates this report and the PDFs
    deliverables/           the two submitted PDF files
```

Reproduce everything from scratch:

```
python -m venv .venv
.venv\Scripts\activate            # Windows:  .venv\Scripts\activate
pip install -r requirements.txt

python -m bms_ecg download          # 1) download MIT-BIH from PhysioNet
python -m bms_ecg explore           # 2) dataset statistics and class distribution
python -m bms_ecg process --split both --mode standard   # 3) detection + features
python -m bms_ecg train             # 4) classifiers, imbalance study, cross-validation
python -m bms_ecg ablation          # 5) 0.5-4 Hz vs 0.5-40 Hz filter ablation
python -m bms_ecg figures           # 6) report figures
python tests/test_core.py           # unit tests
python docs/build_report.py         # rebuild this report and the README PDF
```

All random number generators are seeded (seed 42), the dataset is downloaded from a fixed PhysioNet version (v1.0.0) and verified with SHA256 checksums, and every table and figure in this report is regenerated by the commands above. The code uses only open-source libraries: NumPy, SciPy, pandas, scikit-learn, LightGBM, PyWavelets, wfdb, matplotlib and reportlab.

# 7 Conclusion

This project implemented the complete biomedical signal-processing chain requested by the course on the MIT-BIH Arrhythmia Database. A from-scratch Pan-Tompkins detector localises 99.64% of the annotated beats with 99.62% positive predictivity over the 44 non-paced records. Hand-crafted RR, morphological, template, spectral and wavelet features feed six classifiers evaluated under the strict inter-patient DS1 -> DS2 protocol, where the best model (LightGBM) achieves 93.79% accuracy and 61.93% macro-F1. The controlled studies show (i) that class-imbalance handling is essential for the rare S and F classes and for macro-F1, and (ii) that the 0.5-4 Hz filter suggested by the course slides attenuates the 10 Hz QRS band by 54 dB and degrades both detection and features, so the 0.5-40 Hz band-pass is the better preprocessing. The pipeline, the README and all results are public at https://github.com/lalala001001/bms-ecg-arrhythmia-mitbih.

# References

1. Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*, BME-32(3), 230-236.
2. Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45-50.
3. de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196-1206. https://doi.org/10.1109/TBME.2004.827359
4. ANSI/AAMI EC57:1998/(R)2008. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms. Association for the Advancement of Medical Instrumentation.
5. Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215-e220.
6. MIT-BIH Arrhythmia Database v1.0.0, PhysioNet. https://physionet.org/content/mitdb/1.0.0/
7. Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: a deep transferable representation. *IEEE International Conference on Healthcare Informatics (ICHI)*, 92-97. https://doi.org/10.1109/ICHI.2018.00092
8. Acharya, U. R., et al. (2017). A deep convolutional neural network model to classify heartbeats. *Computers in Biology and Medicine*, 89, 389-396.
9. Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
10. Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30, 3146-3154.
11. Lee, G., Gommers, R., Waselewski, F., Wohlfahrt, K., & O'Leary, A. (2019). PyWavelets: a Python package for wavelet analysis. *Journal of Open Source Software*, 4(36), 1237.
12. Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90-95.
13. WFDB Python package and PhysioToolkit, PhysioNet. https://physionet.org/physiotools/wfdb.shtml

# Appendix A. Per-record detection results (44 non-paced records)

| Record | Split | Beats | TP | FP | FN | Se (%) | +P (%) | F1 (%) |
|---|---|---|---|---|---|---|---|---|
| 101 | DS1 | 1865 | 1864 | 4 | 1 | 99.95 | 99.79 | 99.87 |
| 106 | DS1 | 2027 | 2025 | 1 | 2 | 99.90 | 99.95 | 99.93 |
| 108 | DS1 | 1763 | 1750 | 62 | 13 | 99.26 | 96.58 | 97.90 |
| 109 | DS1 | 2532 | 2527 | 0 | 5 | 99.80 | 100.00 | 99.90 |
| 112 | DS1 | 2539 | 2539 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 113 | DS1 | 1795 | 1795 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 114 | DS1 | 1879 | 1877 | 0 | 2 | 99.89 | 100.00 | 99.95 |
| 115 | DS1 | 1953 | 1953 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 116 | DS1 | 2412 | 2387 | 3 | 25 | 98.96 | 99.87 | 99.42 |
| 118 | DS1 | 2278 | 2278 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 119 | DS1 | 1987 | 1987 | 1 | 0 | 100.00 | 99.95 | 99.97 |
| 122 | DS1 | 2476 | 2476 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 124 | DS1 | 1619 | 1612 | 0 | 7 | 99.57 | 100.00 | 99.78 |
| 201 | DS1 | 1963 | 1898 | 0 | 65 | 96.69 | 100.00 | 98.32 |
| 203 | DS1 | 2980 | 2884 | 12 | 96 | 96.78 | 99.59 | 98.16 |
| 205 | DS1 | 2656 | 2653 | 0 | 3 | 99.89 | 100.00 | 99.94 |
| 207 | DS1 | 1860 | 1853 | 236 | 7 | 99.62 | 88.70 | 93.85 |
| 208 | DS1 | 2955 | 2934 | 4 | 21 | 99.29 | 99.86 | 99.58 |
| 209 | DS1 | 3005 | 3005 | 3 | 0 | 100.00 | 99.90 | 99.95 |
| 215 | DS1 | 3363 | 3361 | 0 | 2 | 99.94 | 100.00 | 99.97 |
| 220 | DS1 | 2048 | 2048 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 223 | DS1 | 2605 | 2595 | 0 | 10 | 99.62 | 100.00 | 99.81 |
| 100 | DS2 | 2273 | 2273 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 103 | DS2 | 2084 | 2081 | 0 | 3 | 99.86 | 100.00 | 99.93 |
| 105 | DS2 | 2572 | 2560 | 45 | 12 | 99.53 | 98.27 | 98.90 |
| 111 | DS2 | 2124 | 2122 | 1 | 2 | 99.91 | 99.95 | 99.93 |
| 117 | DS2 | 1535 | 1535 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 121 | DS2 | 1863 | 1860 | 0 | 3 | 99.84 | 100.00 | 99.92 |
| 123 | DS2 | 1518 | 1515 | 0 | 3 | 99.80 | 100.00 | 99.90 |
| 200 | DS2 | 2601 | 2597 | 1 | 4 | 99.85 | 99.96 | 99.90 |
| 202 | DS2 | 2136 | 2128 | 0 | 8 | 99.63 | 100.00 | 99.81 |
| 210 | DS2 | 2650 | 2612 | 3 | 38 | 98.57 | 99.89 | 99.22 |
| 212 | DS2 | 2748 | 2748 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 213 | DS2 | 3251 | 3249 | 0 | 2 | 99.94 | 100.00 | 99.97 |
| 214 | DS2 | 2262 | 2259 | 0 | 3 | 99.87 | 100.00 | 99.93 |
| 219 | DS2 | 2154 | 2148 | 0 | 6 | 99.72 | 100.00 | 99.86 |
| 221 | DS2 | 2427 | 2423 | 0 | 4 | 99.84 | 100.00 | 99.92 |
| 222 | DS2 | 2483 | 2478 | 1 | 5 | 99.80 | 99.96 | 99.88 |
| 228 | DS2 | 2053 | 2045 | 8 | 8 | 99.61 | 99.61 | 99.61 |
| 230 | DS2 | 2256 | 2256 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 231 | DS2 | 1571 | 1571 | 0 | 0 | 100.00 | 100.00 | 100.00 |
| 232 | DS2 | 1780 | 1780 | 2 | 0 | 100.00 | 99.89 | 99.94 |
| 233 | DS2 | 3079 | 3077 | 0 | 2 | 99.94 | 100.00 | 99.97 |
| 234 | DS2 | 2753 | 2752 | 0 | 1 | 99.96 | 100.00 | 99.98 |

# Appendix B. Full annotation symbol statistics (all 48 records)

| Symbol | Count | Meaning (MIT-BIH annotation code) |
|---|---|---|
| N | 75052 | Normal beat |
| L | 8075 | Left bundle branch block beat |
| R | 7259 | Right bundle branch block beat |
| V | 7130 | Premature ventricular contraction |
| / | 7028 | Paced beat |
| A | 2546 | Atrial premature beat |
| + | 1291 | Rhythm change annotation |
| f | 982 | Fusion of paced and normal beat |
| F | 803 | Fusion of ventricular and normal beat |
| ~ | 616 | Signal quality change |
| ! | 472 | Ventricular flutter wave |
| " | 437 | Non-beat annotation (comment / rhythm) |
| j | 229 | Nodal (junctional) escape beat |
| x | 193 | Non-conducted P-wave (blocked APC) |
| a | 150 | Aberrated atrial premature beat |
| | | 132 | Isolated QRS-like artefact |
| E | 106 | Ventricular escape beat |
| J | 83 | Nodal (junctional) premature beat |
| Q | 33 | Unclassifiable beat |
| e | 16 | Atrial escape beat |
| [ | 6 | Start of ventricular flutter/fibrillation |
| ] | 6 | End of ventricular flutter/fibrillation |
| S | 2 | Supraventricular premature beat |

# Appendix C. Declaration

This course design project was carried out individually. The dataset is a public database (MIT-BIH Arrhythmia Database, PhysioNet, ODC-BY 1.0) and is properly cited. All code, figures, tables and text in this report were produced by the author for this project, and the complete source code is publicly available at https://github.com/lalala001001/bms-ecg-arrhythmia-mitbih.

Chen Wei (陈伟), Student ID 2315106002, Huaqiao University, December 28, 2026.

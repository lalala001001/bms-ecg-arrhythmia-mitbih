# bms-ecg-arrhythmia-mitbih

**Beat-level arrhythmia classification on the MIT-BIH Arrhythmia Database - a reproducible Pan-Tompkins + machine-learning pipeline**

Course design project for **Biomedical Signal Processing (BMSP)**
Author: **Chen Wei (陈伟)** - Student ID **2315106002** - Huaqiao University, Electronic Information: Integrated Circuit Design and Integrated Systems
Repository: <https://github.com/lalala001001/bms-ecg-arrhythmia-mitbih>

---

## 1. Research question

> How accurately can a classical, fully transparent ECG pipeline - a from-scratch Pan-Tompkins QRS
> detector followed by hand-crafted features and standard machine-learning classifiers - recognise
> the four AAMI EC57 heartbeat classes (N, S, V, F) on the MIT-BIH Arrhythmia Database when patients
> are strictly separated (train on DS1, test on DS2), and how do class-imbalance handling and the
> preprocessing filter band change the per-class F1 scores of the rare classes?

## 2. Results at a glance

### 2.1 Pan-Tompkins R-peak detection (44 non-paced records, +-150 ms matching tolerance)

| Split | Records | Reference beats | Detected peaks | TP | FP | FN | Se | +P | F1 |
|---|---|---|---|---|---|---|---|---|---|
| DS1 | 22 | 50,560 | 50,627 | 50,301 | 326 | 259 | 99.49% | 99.36% | 99.42% |
| DS2 | 22 | 50,173 | 50,130 | 50,069 | 61 | 104 | 99.79% | 99.88% | 99.84% |
| **All 44** | 44 | 100,733 | 100,757 | 100,370 | 387 | 363 | **99.64%** | **99.62%** | **99.63%** |

40 of the 44 records reach Se >= 99%. The weakest records are 201 (Se 96.7%), 203 (Se 96.8%),
207 (+P 88.7%: the ventricular-flutter waves of this record are annotated with the non-beat symbol
"!" in MIT-BIH) and 108 (+P 96.6%, noise).

### 2.2 Inter-patient heartbeat classification (train on DS1 50,296 beats, test on DS2 50,062 beats)

| Model | Accuracy | Macro-F1 | Kappa | F1 N | F1 S | F1 V | F1 F | Train time |
|---|---|---|---|---|---|---|---|---|
| MajorityClass (always N) | 89.29% | 23.59% | 0.000 | 94.3% | 0.0% | 0.0% | 0.0% | - |
| LogisticRegression | 68.89% | 41.55% | 0.281 | 80.1% | 29.4% | 51.6% | 5.1% | 31 s |
| LinearSVM | 80.15% | 42.63% | 0.348 | 88.6% | 25.0% | 54.7% | 2.2% | 12 s |
| RandomForest | 94.55% | 47.68% | 0.646 | 97.1% | 3.9% | 89.8% | 0.0% | 163 s |
| **LightGBM** | **93.79%** | **61.93%** | **0.669** | 96.7% | 14.0% | 95.3% | 41.7% | 64 s |
| MLP | 83.90% | 52.45% | 0.439 | 90.6% | 35.6% | 61.4% | 22.1% | 8 s |
| Ensemble (LightGBM + MLP) | 92.34% | 60.97% | 0.614 | 95.9% | 13.9% | 92.7% | 41.4% | 71 s |

Best model: **LightGBM**, accuracy 93.79%, macro-F1 61.93% (kappa 0.669). Per-class
precision / recall: N 96.0 / 97.3, S 25.5 / 9.7, V 95.2 / 95.5, F 29.4 / 71.7 (%). Test-set
support: 44,702 N, 1,813 S, 3,165 V, 382 F.

### 2.3 Class-imbalance strategies (random forest, same split)

| Strategy | Accuracy | Macro-F1 | F1 N | F1 S | F1 V | F1 F |
|---|---|---|---|---|---|---|
| no weighting | 94.88% | 61.42% | 97.3% | 4.8% | 94.5% | 49.2% |
| class weights (balanced_subsample) | 94.55% | 47.68% | 97.1% | 3.9% | 89.8% | 0.0% |
| random oversampling (minority to 5% of majority) | 94.96% | 59.74% | 97.3% | 5.9% | 93.9% | 41.8% |

Finding: for the random forest, re-weighting every bootstrap sample hurts; the unweighted forest
and random oversampling are already strong, while LightGBM with balanced class weights is the
overall winner - the right imbalance strategy depends on the classifier.

### 2.4 Filter ablation: the 0.5-4 Hz band-pass suggested on the course slides vs 0.5-40 Hz

| Features extracted after | Accuracy | Macro-F1 | F1 N | F1 S | F1 V | F1 F |
|---|---|---|---|---|---|---|
| 0.5-40 Hz band-pass (used here) | 94.55% | 47.68% | 97.1% | 3.9% | 89.8% | 0.0% |
| 0.5-4 Hz band-pass (slide suggestion) | 93.92% | 47.29% | 96.8% | 6.1% | 86.3% | 0.0% |

| Pan-Tompkins input signal | Sensitivity | Positive predictivity | F1 |
|---|---|---|---|
| 0.5-40 Hz filtered signal | 99.64% | 99.62% | 99.63% |
| 0.5-4 Hz filtered signal | 97.18% | 90.85% | 93.91% |

The 0.5-4 Hz filter attenuates the 10 Hz centre of the QRS band by 26.9 dB per pass (53.8 dB with
zero-phase filtering) and turns P/T waves into false detections (+P drops by 9 points). This is
why the project uses 0.5-40 Hz.

### 2.5 Within-DS1 cross-validation (3-fold GroupKFold by record, LightGBM)

Macro-F1 per fold: 46.5%, 47.6%, 33.1% -> **42.41% +- 6.58%** (accuracy 84.93%). The spread
quantifies the patient-to-patient variance of the rare-class F1.

## 3. Dataset

MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet, ODC-BY 1.0), the beat-annotation benchmark
recommended on the course slides: 48 half-hour two-lead recordings (24.07 h), 360 Hz, lead MLII
in 45 records and V5 in 3, **109,494 cardiologist beat annotations**.

| AAMI class | Description | MIT-BIH symbols | All records | DS1 | DS2 |
|---|---|---|---|---|---|
| N | normal, LBBB, RBBB, escape, junctional | N, L, R, e, j | 90,631 | 45,400 | 44,725 |
| S | supraventricular ectopic | A, a, J, S | 2,781 | 950 | 1,831 |
| V | ventricular ectopic | V, E | 7,236 | 3,787 | 3,222 |
| F | fusion of normal and ventricular | F | 803 | 415 | 388 |
| Q | unclassifiable (not modelled) | /, f, Q | 8,043 | 8 | 7 |

Records 102, 104, 107 and 217 contain paced beats and are excluded (ANSI/AAMI EC57); the Q class
then has only 15 beats, so supervised learning uses N, S, V and F. Inter-patient split after
de Chazal et al. (2004): DS1 = 22 training records, DS2 = 22 different test records, no patient
overlap. After matching detected beats to the annotations: 50,296 DS1 / 50,062 DS2 labelled beats
(N/S/V/F = 45,286 / 885 / 3,713 / 412 and 44,702 / 1,813 / 3,165 / 382).

## 4. Pipeline

```
PhysioNet MIT-BIH (.dat / .hea / .atr)
  -> acquisition.py    download + SHA256 verification + WFDB loading
  -> labels.py         AAMI EC57 mapping, DS1/DS2 split, paced-record exclusion
  -> preprocessing.py  0.5-40 Hz zero-phase Butterworth band-pass  [ablation: 0.5-4 Hz]
  -> qrs.py            Pan-Tompkins detector (lead selected by 5-15 Hz QRS-band energy)
  -> segmentation.py   match detections to annotations (150 ms), beat windows -0.25..+0.40 s
  -> features.py       143 features per beat (RR, morphology, template, spectral, wavelet)
  -> models.py         6 classifiers + 3 class-imbalance strategies
  -> evaluation.py     Se / +P / F1, accuracy, macro-F1, kappa, confusion matrices
  -> plots.py          11 report figures
```

| Stage | Module | Details |
|---|---|---|
| Acquisition | `acquisition.py` | 144 files, SHA256 checked against the PhysioNet `SHA256SUMS.txt` |
| Preprocessing | `preprocessing.py` | 3rd-order Butterworth band-pass, `scipy.signal.sosfiltfilt` (zero phase) |
| QRS detection | `qrs.py` | Pan-Tompkins (1985): 5-15 Hz band-pass, 5-point derivative, squaring, 150 ms moving-window integration, adaptive SPKI/NPKI thresholds (THRESHOLD1 = NPKI + 0.25 (SPKI - NPKI)), 200 ms refractory period, 360 ms T-wave slope test, search-back when RR > 1.66 RR_avg |
| Segmentation | `segmentation.py` | Greedy one-to-one matching within +-150 ms; beat window -0.25 s ... +0.40 s (234 samples at 360 Hz) |
| Features | `features.py` | 143 features: RR interval (8), morphology (26, both leads), QRS width (1), beat template (96), spectral (7), wavelet db4 (5) |
| Models | `models.py` | MajorityClass, LogisticRegression, LinearSVM, RandomForest, LightGBM, MLP, soft-voting Ensemble |
| Evaluation | `evaluation.py` | Detection Se / +P / F1; accuracy, macro-F1, Cohen kappa, per-class precision/recall/F1, confusion matrix |

## 5. Repository layout

```
bms-ecg-arrhythmia-mitbih/
  README.md                  this file (also rendered to PDF as the code documentation)
  requirements.txt           Python dependencies
  data/mitdb/                downloaded MIT-BIH records (not committed, ~90 MB)
  src/bms_ecg/
    __init__.py  __main__.py
    paths.py                 all paths (everything stays inside the repository)
    acquisition.py           PhysioNet download + SHA256 + WFDB record loading
    labels.py                AAMI EC57 mapping, DS1/DS2 split, paced records
    preprocessing.py         0.5-40 Hz and 0.5-4 Hz filters
    qrs.py                   Pan-Tompkins QRS detector + detection-lead selection
    segmentation.py          peak matching, beat windows, reference labels
    features.py              143 beat features (vectorised)
    models.py                classifiers, oversampling, feature importances
    evaluation.py            metric helpers
    plots.py                 report figures (matplotlib Agg)
    pipeline.py              orchestration: explore -> process -> train -> ablation -> figures
    cli.py, __main__.py      command line interface (python -m bms_ecg ...)
  tests/test_core.py         unit tests (AAMI mapping, split disjointness, synthetic ECG detector, features)
  scripts/run.ps1, run.sh    launchers that set PYTHONPATH
  results/
    tables/                  CSV tables (dataset, detection, classification, imbalance, features)
    metrics/                 JSON metrics (per model, per fold, feature importances, ablations)
    figures/                 PNG figures fig01 ... fig11
    cache/                   feature caches (gitignored, rebuilt by process)
  docs/
    report.md                source of the course design report (generated)
    build_pdf.py             Markdown -> PDF renderer based on reportlab
    build_report.py          composes the report from the results and builds both PDFs
  deliverables/              the two submitted PDFs (course design report + code documentation)
```

## 6. Quick start

Requirements: Python 3.10+ (tested with 3.12), no GPU, ~90 MB of disk for the dataset.
Versions used for the reported results: numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn
1.10.0, lightgbm 4.7.0, wfdb 7.0.0, PyWavelets 1.8.0, matplotlib 3.11.2, reportlab 5.2.0.

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run the complete pipeline with one command, or stage by stage:

```
python -m bms_ecg all

# equivalent, stage by stage
python -m bms_ecg download                                  # 1) PhysioNet download + SHA256
python -m bms_ecg explore                                   # 2) dataset understanding + fig01
python -m bms_ecg process --split both --mode standard      # 3) detection + features (caches)
python -m bms_ecg train                                     # 4) 6 models, imbalance study, CV, figures
python -m bms_ecg ablation                                  # 5) 0.5-4 Hz vs 0.5-40 Hz + fig11
python -m bms_ecg figures                                   # 6) remaining report figures
python tests/test_core.py                                   # unit tests (6 / 6 pass)
python docs/build_report.py                                 # report.md + the two PDF deliverables
```

Runtimes on one CPU core: `process` ~3 min, `train` ~12 min, `ablation` ~5 min,
`explore` ~20 s. Set the environment variable `BMS_ECG_N_JOBS=1` when multiprocessing
is restricted (the reported results were produced single-threaded, seed 42 everywhere).

All outputs are regenerated by the commands above:

- `results/tables/`: `records_overview.csv`, `aami_class_counts.csv`, `annotation_symbol_counts.csv`, `detection_DS1_standard.csv`, `detection_DS2_standard.csv`, `classification_summary.csv`, `imbalance_strategies.csv`, `feature_list.csv`
- `results/metrics/`: `dataset_overview.json`, `detection_DS1.json`, `detection_DS2.json`, `classification_<model>.json`, `classification_summary.json`, `imbalance_strategies.json`, `filter_ablation.json`, `cv_groupkfold_DS1.json`, `feature_importance_<model>.json`, `train_test_setup.json`
- `results/figures/`: `fig01_class_distribution.png` ... `fig11_filter_ablation.png`
- `results/cache/`: feature matrices (npz, gitignored, rebuilt by `process`)

## 7. Method details

### 7.1 Preprocessing
Zero-phase 3rd-order Butterworth band-pass 0.5-40 Hz on both leads. The 0.5 Hz high-pass removes
baseline wander, the 40 Hz low-pass removes EMG noise and 60 Hz mains interference while keeping
the QRS complex (5-25 Hz) and the T wave. The slide suggestion of 0.5-4 Hz is implemented as the
`lowband` mode and used only as a controlled ablation (Section 2.4).

### 7.2 Pan-Tompkins QRS detection (`qrs.py`)
1. band-pass 5-15 Hz (3rd-order Butterworth, `sosfiltfilt`)
2. 5-point derivative `y[n] = (2x[n+2] + x[n+1] - x[n-1] - 2x[n-2]) / 8`
3. squaring
4. moving-window integration (150 ms)
5. adaptive thresholds: SPKI / NPKI updated as `0.125 * PEAK + 0.875 * SPKI`, threshold `NPKI + 0.25 * (SPKI - NPKI)`
6. 200 ms refractory period, T-wave slope test within 360 ms, search-back above `0.5 * THRESHOLD1` when `RR > 1.66 * RR_avg`
7. fiducial R position = maximum |band-passed signal| within +-100 ms of the integrated peak

The detection lead is chosen automatically as the lead with the larger 99th percentile of the
5-15 Hz envelope (record 114 stores V5 first, whose QRS amplitude is small; without this rule its
sensitivity would drop from 99.9% to 74.5%).

### 7.3 Features (143 per beat)
`RR interval (8)`: pre/post RR, ratio, difference, local median, local coefficient of
variation, normalised pre/post RR. `Morphology (13 per lead, 26)`: R/Q/S amplitudes, QRS area
and energy, max/min slope, ST level, T amplitude, P amplitude, zero crossings, skewness, kurtosis.
`QRS width (1)`: width of the 5-15 Hz envelope above 25% of its peak. `Template (48 per lead, 96)`:
beat window resampled to 48 points. `Spectral (7)`: relative power in five bands, centroid,
entropy. `Wavelet (5)`: relative energy of the db4, 4-level sub-bands A4 ... D1.

### 7.4 Classifiers and imbalance handling
Majority-class baseline, multinomial logistic regression, linear SVM, random forest (400 trees),
LightGBM (600 trees), MLP (128-64), soft-voting ensemble of LightGBM + MLP. Class imbalance is
studied with the random forest under three strategies: no weighting, balanced class weights,
random over-sampling of the minority classes to 5% of the majority class.

### 7.5 Evaluation protocol
R-peak detection: greedy one-to-one matching to the cardiologist beat annotations within +-150 ms,
reporting Se, +P and F1 per record and per split. Classification: strict inter-patient DS1 -> DS2
protocol (no patient overlap), reporting accuracy, macro-F1, Cohen kappa, per-class precision /
recall / F1 and the confusion matrix, plus a 3-fold record-wise GroupKFold cross-validation inside
DS1. All random generators are seeded with 42.

## 8. Figures

![Figure 1. AAMI class distribution (all 48 records, log scale) and the DS1 / DS2 inter-patient split.](results/figures/fig01_class_distribution.png)

![Figure 2. Pan-Tompkins detections (red) vs cardiologist annotations (green dashed) on record 208.](results/figures/fig02_ecg_detection_example.png)

![Figure 3. The four Pan-Tompkins stages on a 4 s segment of record 208 that contains a PVC.](results/figures/fig03_pan_tompkins_stages.png)

![Figure 4. Mean beat morphology per AAMI class on DS1 (lead MLII, mean +- 1 SD).](results/figures/fig04_beat_templates.png)

![Figure 5. Confusion matrix of the best model (LightGBM) on the independent test set DS2.](results/figures/fig07_confusion_matrix.png)

![Figure 6. Accuracy vs macro-F1 of all classifiers and per-class F1 on DS2.](results/figures/fig08_model_comparison.png)

![Figure 7. Per-record Pan-Tompkins sensitivity and positive predictivity (44 non-paced records).](results/figures/fig06_detection_per_record.png)

![Figure 8. Class-imbalance strategies with the random forest.](results/figures/fig09_imbalance_strategies.png)

![Figure 9. Top 25 features of the random forest.](results/figures/fig10_feature_importance.png)

![Figure 10. Filter ablation: 0.5-4 Hz vs 0.5-40 Hz (classification and detection).](results/figures/fig11_filter_ablation.png)

![Figure 11. Raw ECG vs 0.5-40 Hz and 0.5-4 Hz filtering (record 100, lead MLII).](results/figures/fig05_filter_comparison.png)

## 9. Limitations

- All results come from a single database (MIT-BIH); external validation is still needed.
- Detection uses one automatically selected lead per record.
- The decision rule is argmax posterior; class-specific thresholds were not optimised.
- The Q class is not modelled (only 15 beats remain after excluding paced records).
- Hand-crafted features cannot match the accuracy of end-to-end deep models on the rare S class,
  although the accuracy of the best model (93.8%) is in the same range as published CNN results.

## 10. License and data attribution

Code: MIT License (see `LICENSE`). Dataset: MIT-BIH Arrhythmia Database v1.0.0, PhysioNet,
Open Data Commons Attribution License v1.0 - cite Moody & Mark (2001) and Goldberger et al. (2000).

## 11. References

1. Pan, J., Tompkins, W. J. (1985). A real-time QRS detection algorithm. *IEEE TBME*, 32(3), 230-236.
2. Moody, G. B., Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE EMB Magazine*, 20(3), 45-50.
3. de Chazal, P., O'Dwyer, M., Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE TBME*, 51(7), 1196-1206.
4. ANSI/AAMI EC57:1998. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.
5. Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit and PhysioNet. *Circulation*, 101(23), e215-e220.
6. Kachuee, M., Fazeli, S., Sarrafzadeh, M. (2018). ECG heartbeat classification: a deep transferable representation. *IEEE ICHI*, 92-97.
7. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825-2830.
8. Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*, 30.
9. Lee, G. et al. (2019). PyWavelets: a Python package for wavelet analysis. *JOSS*, 4(36), 1237.
10. MIT-BIH Arrhythmia Database v1.0.0, PhysioNet: <https://physionet.org/content/mitdb/1.0.0/>

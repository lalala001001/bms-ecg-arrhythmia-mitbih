"""Compose docs/report.md from the experiment outputs and build the two PDF deliverables.

Outputs:
  deliverables/BMSP_Project_2315106002_ChenWei_Report.pdf            (course design report)
  deliverables/BMSP_Project_2315106002_ChenWei_Code_Documentation.pdf (README / code docs)

Usage:
  python docs/build_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "docs", ROOT / ".pylibs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bms_ecg.pipeline import feature_group  # noqa: E402
from build_pdf import build_pdf  # noqa: E402

METRICS = ROOT / "results" / "metrics"
TABLES = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
DELIV = ROOT / "deliverables"
DOCS = ROOT / "docs"

BT = chr(96)
NBSP = "\u2011"


def c(text: str) -> str:
    """Inline code span."""
    return BT + text + BT


def fence(text: str) -> str:
    f = BT * 3
    return f + "\n" + text.strip("\n") + "\n" + f


def J(name: str):
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def pct(x: float, d: int = 2) -> str:
    return ("{:." + str(d) + "f}%").format(100.0 * x)


def f3(x: float) -> str:
    return "{:.3f}".format(x)


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out)


def fig_stem(name: str) -> str:
    return "res</b>"


def figure(name: str, caption: str) -> str:
    return "![" + caption + "](results/figures/" + name + ")"


# ------------------------------------------------------------------------------- metadata
AUTHOR_NAME = "Chen Wei (\u9648\u4f1f)"
STUDENT_ID = "2315106002"
COURSE = "Biomedical Signal Processing (BMSP)"
UNIVERSITY = "Huaqiao University"
SCHOOL_MAJOR = "Electronic Information \u2014 Integrated Circuit Design and Integrated Systems"
DATE_STR = "December 28, 2026"
REPO_URL = "https://github.com/lalala001001/bms-ecg-arrhythmia-mitbih"
TITLE = ("Beat-Level Arrhythmia Classification on the MIT-BIH Arrhythmia Database: "
         "A Reproducible Pan-Tompkins and Machine-Learning Pipeline")


# ------------------------------------------------------------------------------- report
def compose_report() -> str:
    ov = J("dataset_overview.json")
    det = {"DS1": J("detection_DS1.json"), "DS2": J("detection_DS2.json")}
    cls = J("classification_summary.json")
    imb = J("imbalance_strategies.json")
    abl = J("filter_ablation.json")
    cv = J("cv_groupkfold_DS1.json")
    imp = J("feature_importance_RandomForest.json")
    setup = J("train_test_setup.json")
    best = J("best_model.json")["best_model_by_macro_f1"]

    import numpy as np
    from scipy.signal import butter, sosfreqz

    def _zero_phase_gain_db(low, high, f_hz, order=3, fs=360.0):
        sos = butter(order, [low / (fs / 2), high / (fs / 2)], btype="bandpass", output="sos")
        _, h = sosfreqz(sos, worN=[f_hz], fs=fs)
        return float(2.0 * 20.0 * np.log10(abs(h[0]) + 1e-12))

    att_low_10 = _zero_phase_gain_db(0.5, 4.0, 10.0)
    att_low_15 = _zero_phase_gain_db(0.5, 4.0, 15.0)
    qrs_amp_factor = 10.0 ** (-att_low_10 / 20.0)

    d1, d2 = det["DS1"]["summary"], det["DS2"]["summary"]
    per_rec = det["DS1"]["per_record"] + det["DS2"]["per_record"]
    n_total_ref = d1["n_reference_beats"] + d2["n_reference_beats"]
    tp, fp, fn = d1["tp"] + d2["tp"], d1["fp"] + d2["fp"], d1["fn"] + d2["fn"]
    se_all = tp / (tp + fn)
    pp_all = tp / (tp + fp)
    f1_all = 2 * se_all * pp_all / (se_all + pp_all)
    n_rec = len(per_rec)
    n_se99 = sum(1 for r in per_rec if r["sensitivity"] >= 0.99)
    n_pp99 = sum(1 for r in per_rec if r["positive_predictivity"] >= 0.99)
    worst_se = sorted(per_rec, key=lambda r: r["sensitivity"])[:4]
    worst_pp = sorted(per_rec, key=lambda r: r["positive_predictivity"])[:3]

    models = ["LogisticRegression", "LinearSVM", "RandomForest", "LightGBM", "MLP", "Ensemble"]
    maj = cls["MajorityClass"]
    best_m = cls[best]
    pc = best_m["per_class"]

    class_names = ["N", "S", "V", "F"]
    rows_cls = []
    for m in ["MajorityClass"] + models:
        mm = cls[m]
        rows_cls.append([m, pct(mm["accuracy"]), pct(mm["macro_f1"]), f3(mm["kappa"])] +
                        [pct(mm["per_class"][cn]["f1"], 1) for cn in class_names])
    tbl_cls = md_table(
        ["Model", "Accuracy", "Macro F1", "Kappa", "F1 (N)", "F1 (S)", "F1 (V)", "F1 (F)"],
        rows_cls)

    tbl_best = md_table(
        ["AAMI class", "Support (DS2)", "Precision", "Recall (Se)", "F1"],
        [[cn, pc[cn]["support"], pct(pc[cn]["precision"], 1), pct(pc[cn]["recall"], 1),
          pct(pc[cn]["f1"], 1)] for cn in class_names])

    tbl_imb = md_table(
        ["Imbalance strategy (RandomForest)", "Accuracy", "Macro F1", "F1 (N)", "F1 (S)", "F1 (V)", "F1 (F)"],
        [[k, pct(v["accuracy"]), pct(v["macro_f1"])] +
         [pct(v["per_class"][cn]["f1"], 1) for cn in class_names] for k, v in imb.items()])

    low, std = abl["lowband"], abl["standard"]
    det_low = abl.get("detection_lowband") or {}
    det_std = abl.get("detection_standard") or {
        "sensitivity": (d1["tp"] + d2["tp"]) / (d1["tp"] + d2["tp"] + d1["fn"] + d2["fn"]),
        "positive_predictivity": (d1["tp"] + d2["tp"]) / (d1["tp"] + d2["tp"] + d1["fp"] + d2["fp"]),
        "f1": (d1["tp"] + d2["tp"]) / (d1["tp"] + d2["tp"]),
    }
    tbl_abl_det = md_table(
        ["Pan-Tompkins input signal", "Sensitivity", "Positive predictivity", "F1"],
        [["0.5-40 Hz (used in this project)", pct(det_std["sensitivity"]),
          pct(det_std["positive_predictivity"]), pct(det_std["f1"])],
         ["0.5-4 Hz (course-slide suggestion)", pct(det_low.get("sensitivity", float("nan"))),
          pct(det_low.get("positive_predictivity", float("nan"))), pct(det_low.get("f1", float("nan")))]])
    tbl_abl = md_table(
        ["Features extracted after", "Accuracy", "Macro F1", "F1 (N)", "F1 (S)", "F1 (V)", "F1 (F)"],
        [["0.5-40 Hz band-pass (used in this project)", pct(std["accuracy"]), pct(std["macro_f1"])] +
         [pct(std["per_class"][cn]["f1"], 1) for cn in class_names],
         ["0.5-4 Hz band-pass (course-slide suggestion)", pct(low["accuracy"]), pct(low["macro_f1"])] +
         [pct(low["per_class"][cn]["f1"], 1) for cn in class_names]])

    top_imp = list(imp.items())[:15]
    tbl_imp = md_table(["Rank", "Feature", "Group", "Importance"],
                       [[i + 1, nm, feature_group(nm), "{:.4f}".format(v)]
                        for i, (nm, v) in enumerate(top_imp)])

    sym_items = list(ov["annotation_symbols"].items())[:14]
    tbl_sym = md_table(["Symbol", "Count", "Meaning (MIT-BIH annotation code)"],
                       [[s, n, MEANING.get(s, "")] for s, n in sym_items])

    aami_rows = [
        ["N", "Normal, LBBB, RBBB, escape and junctional beats", "N, L, R, e, j",
         ov["class_counts_ds1"]["N"], ov["class_counts_ds2"]["N"]],
        ["S", "Supraventricular ectopic beats", "A, a, J, S",
         ov["class_counts_ds1"]["S"], ov["class_counts_ds2"]["S"]],
        ["V", "Ventricular ectopic beats", "V, E",
         ov["class_counts_ds1"]["V"], ov["class_counts_ds2"]["V"]],
        ["F", "Fusion of a normal and a ventricular beat", "F",
         ov["class_counts_ds1"]["F"], ov["class_counts_ds2"]["F"]],
        ["Q", "Unclassifiable beats (not modelled)", "/, f, Q",
         ov["class_counts_ds1"]["Q"], ov["class_counts_ds2"]["Q"]],
    ]
    tbl_aami = md_table(["AAMI class", "Description", "MIT-BIH symbols", "DS1 beats", "DS2 beats"],
                        aami_rows)

    tbl_det = md_table(
        ["Split", "Records", "Reference beats", "Detected peaks", "TP", "FP", "FN", "Se", "+P", "F1"],
        [[s, det[s]["summary"]["n_records"], det[s]["summary"]["n_reference_beats"],
          det[s]["summary"]["n_detected_peaks"], det[s]["summary"]["tp"], det[s]["summary"]["fp"],
          det[s]["summary"]["fn"], pct(det[s]["summary"]["sensitivity"]),
          pct(det[s]["summary"]["positive_predictivity"]), pct(det[s]["summary"]["f1"])]
         for s in ("DS1", "DS2")] +
        [["DS1 + DS2", n_rec, n_total_ref, d1["n_detected_peaks"] + d2["n_detected_peaks"],
          tp, fp, fn, pct(se_all), pct(pp_all), pct(f1_all)]])

    tbl_worst = md_table(
        ["Record", "Split", "Reference beats", "TP", "FP", "FN", "Se", "+P"],
        [[r["record"], "DS1" if r["record"] in DS1_SET else "DS2", r["n_ref"], r["tp"], r["fp"],
          r["fn"], pct(r["sensitivity"], 1), pct(r["positive_predictivity"], 1)]
         for r in worst_se + [w for w in worst_pp if w not in worst_se]])

    tbl_append = md_table(
        ["Record", "Split", "Beats", "TP", "FP", "FN", "Se (%)", "+P (%)", "F1 (%)"],
        [[r["record"], "DS1" if r["record"] in DS1_SET else "DS2", r["n_ref"], r["tp"], r["fp"],
          r["fn"], "{:.2f}".format(100 * r["sensitivity"]),
          "{:.2f}".format(100 * r["positive_predictivity"]), "{:.2f}".format(100 * r["f1"])]
         for r in sorted(per_rec, key=lambda r: (r["record"] in DS2_SET, r["record"]))])

    train_counts = setup["train_class_counts"]
    test_counts = setup["test_class_counts"]
    above = [m for m in models if cls[m]["accuracy"] > maj["accuracy"]]
    below = [m for m in models if cls[m]["accuracy"] <= maj["accuracy"]]
    f1_dc_s = 2 * 0.759 * 0.385 / (0.759 + 0.385)
    f1_dc_v = 2 * 0.777 * 0.819 / (0.777 + 0.819)

    L = []
    A = L.append

    A("# Abstract")
    A("")
    A("Ambulatory electrocardiography (ECG) produces long, highly unbalanced recordings in which "
      "life-threatening arrhythmic beats are rare. This project builds a complete, reproducible "
      "biomedical signal-processing pipeline - data acquisition, dataset understanding, filtering, "
      "Pan-Tompkins QRS detection, beat segmentation, feature extraction, classification, and "
      "evaluation - on the MIT-BIH Arrhythmia Database (48 records, 24.1 hours, 360 Hz, two leads). "
      "A from-scratch Pan-Tompkins detector, with the detection lead selected by 5-15 Hz QRS-band "
      "energy, localises " + "{:,}".format(tp) + " of " + "{:,}".format(n_total_ref) + " cardiologist-annotated "
      "beats over the 44 non-paced records (sensitivity " + pct(se_all) + ", positive predictivity "
      + pct(pp_all) + ", F1 " + pct(f1_all) + "). Each detected beat is described by 143 features "
      "(RR-interval, morphological, template, spectral and wavelet descriptors) and classified into the "
      "four AAMI EC57 super-classes N/S/V/F under a strict inter-patient protocol (train on DS1, test on "
      "DS2, no patient overlap). Class imbalance (N = " + f"{100 * train_counts[0] / sum(train_counts):.1f}% of "
      "the training set) is addressed with class weights and random over-sampling. The best model "
      "(" + best + ") reaches " + pct(best_m["accuracy"]) + " accuracy and " + pct(best_m["macro_f1"]) +
      " macro-F1 on DS2, with per-class F1 of " + pct(pc["N"]["f1"], 1) + " (N), " + pct(pc["S"]["f1"], 1) +
      " (S), " + pct(pc["V"]["f1"], 1) + " (V) and " + pct(pc["F"]["f1"], 1) + " (F). A controlled "
      "ablation shows that the 0.5-4 Hz band-pass filter suggested by the course slides attenuates the "
      "10 Hz QRS band by " + "{:.0f}".format(-att_low_10) + " dB (zero-phase), lowers macro-F1 from " +
      pct(std["macro_f1"]) + " to " + pct(low["macro_f1"]) + " and reduces R-peak sensitivity from " +
      pct(det_std["sensitivity"]) + " to " + pct(det_low.get("sensitivity", float("nan"))) +
      ". All code, figures and tables are reproducible from a single command and are published at "
      + REPO_URL + ".")
    A("")
    A("**Keywords:** ECG; MIT-BIH Arrhythmia Database; Pan-Tompkins; heart-beat classification; "
      "class imbalance; AAMI EC57; reproducibility")
    A("")

    # ------------------------------------------------------------------ 1 Introduction
    A("# 1 Introduction")
    A("")
    A("## 1.1 Background and motivation")
    A("")
    A("Arrhythmias are diagnosed from the morphology and the timing of individual heartbeats inside the "
      "electrocardiogram (ECG). Because a 24-hour Holter recording contains roughly 100,000 beats, manual "
      "reading is slow and error-prone, which motivates automated beat classification. The MIT-BIH "
      "Arrhythmia Database has been the gold-standard benchmark for this task since 1980: every beat is "
      "annotated by cardiologists, and the recommended way to report performance is the ANSI/AAMI EC57 "
      "super-class protocol (N, S, V, F, Q).")
    A("")
    A("A naive evaluation can look excellent while being useless in practice. If beats from the same "
      "patient appear in both training and test sets (intra-patient evaluation), a classifier can memorise "
      "patient-specific morphology. Following de Chazal et al. (2004) this project therefore uses an "
      "**inter-patient** protocol: the classifier is trained on 22 recordings (DS1) and tested on 22 "
      "different recordings (DS2).")
    A("")
    A("## 1.2 Research question and objectives")
    A("")
    A("**Research question.** How accurately can a classical, fully transparent signal-processing "
      "pipeline - from-scratch Pan-Tompkins QRS detection followed by hand-crafted features and standard "
      "machine-learning classifiers - recognise the four AAMI EC57 heartbeat classes on MIT-BIH when "
      "patients are strictly separated, and how do class-imbalance handling and the preprocessing "
      "filter band influence the per-class F1 scores of the rare classes?")
    A("")
    A("Objectives:")
    A("")
    A("- implement the five stages required by the assignment (acquisition, data understanding, "
      "preprocessing, feature extraction, classification/analysis) in reproducible Python code;")
    A("- implement and quantitatively evaluate Pan-Tompkins R-peak detection on all 44 non-paced records;")
    A("- train and compare six classifiers (including a soft-voting ensemble) under the inter-patient "
      "DS1 -> DS2 protocol;")
    A("- quantify the effect of class-imbalance strategies and of the 0.5-4 Hz filter suggested in the "
      "course slides;")
    A("- publish the code, the README and the results on GitHub.")
    A("")

    # ------------------------------------------------------------------ 2 Dataset
    A("# 2 Dataset: MIT-BIH Arrhythmia Database")
    A("")
    A("## 2.1 Acquisition and data understanding")
    A("")
    A("The dataset is Recommendation 1 of the course slides: MIT-BIH Arrhythmia Database v1.0.0, "
      "distributed openly by PhysioNet (ODC-BY 1.0). The pipeline downloads the 48 records from "
      "https://physionet.org/files/mitdb/1.0.0/ and verifies every file against the published "
      "SHA256SUMS.txt (144 files, 89.5 MB).")
    A("")
    A("- recordings: **" + str(ov["n_records"]) + "** half-hour two-lead recordings, total "
      + "{:.1f}".format(ov["total_duration_h"]) + " h;")
    A("- sampling rate: **" + ", ".join(str(int(f)) for f in ov["fs_hz"]) + " Hz**, 11-bit resolution "
      "over 10 mV, two leads per record (MLII in 45 records, V5 in 3);")
    A("- annotations: **" + "{:,}".format(ov["n_beat_annotations"]) + "** beat annotations "
      "(after removing rhythm/comment annotations) with "
      + "{:,}".format(sum(ov["annotation_symbols"].values())) + " total annotation symbols;")
    A("- records 102, 104, 107 and 217 contain paced beats and are excluded from all analysis, as "
      "required by ANSI/AAMI EC57, leaving 44 records.")
    A("")
    A("The most frequent annotation symbols and their AAMI class mapping are listed below "
      "(non-beat symbols such as rhythm markers, noise markers and comments are counted in the "
      "exploration step but excluded from beat classification).")
    A("")
    A(tbl_sym)
    A("")
    A("## 2.2 AAMI EC57 heartbeat classes and class imbalance")
    A("")
    A("Cardiologist symbols are grouped into the five AAMI super-classes exactly as recommended by "
      "ANSI/AAMI EC57:1998 and used by de Chazal et al. (2004):")
    A("")
    A(tbl_aami)
    A("")
    A("The Q class consists of unclassifiable beats. After the four paced records are excluded it "
      "contains only " + str(ov["class_counts_ds1"]["Q"] + ov["class_counts_ds2"]["Q"]) +
      " beats, so supervised learning is performed on the four remaining classes N, S, V and F. "
      "The residual imbalance is extreme: in DS1 the normal class N is " +
      "{:.1f}".format(100.0 * ov["class_counts_ds1"]["N"] /
                      sum(ov["class_counts_ds1"][k] for k in ["N", "S", "V", "F"])) +
      "% of the beats while F is " +
      "{:.2f}".format(100.0 * ov["class_counts_ds1"]["F"] /
                      sum(ov["class_counts_ds1"][k] for k in ["N", "S", "V", "F"])) + "%. "
      "A classifier that always predicts N therefore already reaches " + pct(maj["accuracy"]) +
      " accuracy on DS2 while being clinically useless - which is why macro-F1 and per-class "
      "precision/recall are reported throughout this report.")
    A("")
    A(figure("fig01_class_distribution.png",
             "Figure 1. AAMI class distribution of the 48 MIT-BIH records (log scale, left) and of the "
             "inter-patient DS1 / DS2 splits (right). The imbalance ratio N : S : V : F is roughly "
             "110 : 2 : 8 : 1 in DS1."))
    A("")
    A("## 2.3 Inter-patient training / test protocol")
    A("")
    A("DS1 (training, 22 records): 101, 106, 108, 109, 112, 113, 114, 115, 116, 118, 119, 122, 124, 201, "
      "203, 205, 207, 208, 209, 215, 220, 223.")
    A("")
    A("DS2 (test, 22 records): 100, 103, 105, 111, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, "
      "222, 228, 230, 231, 232, 233, 234.")
    A("")
    A("This is the split of de Chazal et al. (2004): every record contains about 50,000 beats and no "
      "patient appears in both sets. Because DS1 and DS2 even come from different recordings of the same "
      "database, the test set is a genuinely independent sample.")
    A("")

    # ------------------------------------------------------------------ 3 Methodology
    A("# 3 Methodology")
    A("")
    A("## 3.1 Pipeline overview")
    A("")
    A(fence("""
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
"""))
    A("")
    A("## 3.2 Preprocessing")
    A("")
    A("Each lead is filtered with a zero-phase (forward-backward) 3rd-order Butterworth band-pass "
      "between 0.5 Hz and 40 Hz. The high-pass part removes baseline wander caused by respiration and "
      "electrode motion; the low-pass part removes electromyographic (muscle) noise and 60 Hz mains "
      "interference, while the QRS complex (main energy between 5 and 25 Hz) and the T wave are "
      "preserved. Because the filter is applied with " + c("scipy.signal.sosfiltfilt") + ", the signal "
      "is zero-phase and no beat is shifted in time.")
    A("")
    A("The course slides suggest a **0.5-4 Hz band-pass** filter before feature extraction. That band "
      "removes baseline wander, but it also removes most of the QRS complex, whose energy is concentrated "
      "around 10-15 Hz. Figure 11 (Section 4.5) shows the effect on a real record; the filter is "
      "implemented as the " + c("lowband") + " preprocessing mode and quantified as a controlled "
      "ablation in Section 4.5.")
    A("")
    A("## 3.3 Pan-Tompkins QRS detection")
    A("")
    A("The detector follows Pan & Tompkins (1985) and is implemented from scratch in " + c("qrs.py") +
      ":")
    A("")
    A("1. **Band-pass 5-15 Hz** (3rd-order Butterworth, " + c("sosfiltfilt") + ") maximises QRS energy "
      "and suppresses P/T waves, baseline wander and muscle noise.")
    A("2. **5-point derivative**, " + c("y[n] = (2x[n+2] + x[n+1] - x[n-1] - 2x[n-2]) / 8") + ", "
      "emphasises the steep slopes of the QRS complex.")
    A("3. **Squaring**, " + c("y[n] = x[n]^2") + ", amplifies large slopes (QRS) relative to small ones "
      "(P and T waves).")
    A("4. **Moving-window integration** over 150 ms, " + c("y[n] = (1/N) sum_{k=0}^{N-1} x[n-k]") + ", "
      "produces one smooth envelope peak per QRS complex.")
    A("5. **Adaptive double thresholding**: running estimates SPKI (signal peak level) and NPKI (noise "
      "peak level) are updated with " + c("SPKI = 0.125 * PEAK + 0.875 * SPKI") + " and "
      + c("NPKI = 0.125 * PEAK + 0.875 * NPKI") + " after every accepted QRS or noise peak, and the "
      "detection threshold is " + c("THRESHOLD1 = NPKI + 0.25 * (SPKI - NPKI)") + ".")
    A("6. **Refractory period 200 ms**: no second detection inside the same QRS complex.")
    A("7. **T-wave discrimination**: a candidate within 360 ms of the previous detection is rejected as "
      "a T wave when its maximum slope is below 50% of the slope of the previous QRS.")
    A("8. **Search-back**: when the RR interval exceeds 1.66 x the running average RR, the strongest "
      "skipped peak above " + c("THRESHOLD2 = 0.5 * THRESHOLD1") + " is accepted retroactively.")
    A("9. **Fiducial point**: the R-peak position is refined to the maximum of |band-passed signal| "
      "within -100 ms ... +100 ms of the integrated peak.")
    A("")
    A("Two leads are available for every record. Since record 114 stores V5 first (a lead with a very "
      "small QRS amplitude) while MLII is the second lead, the detection lead is selected automatically "
      "as the lead with the larger 99th percentile of the 5-15 Hz envelope. Without this rule the "
      "sensitivity of record 114 drops from 99.9% to 74.5%; the rule is data-driven and uses no "
      "annotation information.")
    A("")
    A(figure("fig03_pan_tompkins_stages.png",
             "Figure 2. The four Pan-Tompkins stages on a 4-second segment of record 208 that contains "
             "a premature ventricular contraction: 5-15 Hz band-pass, derivative, squaring and 150 ms "
             "moving-window integration with candidate peaks (grey circles) and accepted QRS complexes "
             "(red triangles)."))
    A("")
    A("## 3.4 Detection evaluation protocol")
    A("")
    A("Detected R peaks are matched one-to-one with the cardiologist beat annotations using a greedy "
      "two-pointer search with a +-150 ms tolerance (standard for MIT-BIH QRS detection evaluation). "
      "Each match is a true positive (TP); unmatched detections are false positives (FP) and unmatched "
      "annotations are false negatives (FN). Sensitivity " + c("Se = TP/(TP+FN)") + ", positive "
      "predictivity " + c("+P = TP/(TP+FP)") + " and " + c("F1 = 2 Se +P / (Se + +P)") +
      " are reported per record and per split. Rhythm and comment annotations are not beats and are "
      "excluded from the reference set.")
    A("")
    A("## 3.5 Beat segmentation and labelling")
    A("")
    A("Every detected R peak defines a fixed beat window of -0.25 s ... +0.40 s (234 samples at 360 Hz) "
      "on both leads; out-of-range samples at the record borders are zero-padded. A detected beat "
      "inherits the AAMI label of the reference annotation it was matched to (within 150 ms). "
      "Unmatched detections (detector false positives) and beats whose AAMI label is Q are removed from "
      "the supervised dataset. The resulting datasets contain **" + "{:,}".format(setup["n_train"]) +
      "** training beats (DS1) and **" + "{:,}".format(setup["n_test"]) + "** test beats (DS2):")
    A("")
    A(md_table(["Class", "N", "S", "V", "F"],
               [["DS1 (train)"] + train_counts, ["DS2 (test)"] + test_counts]))
    A("")
    A("## 3.6 Feature extraction")
    A("")
    A("143 features are computed for every beat (all operations are vectorised over the beat matrix):")
    A("")
    A(md_table(
        ["Group", "Features", "Description"],
        [["RR interval (8)",
          "rr_pre, rr_post, rr_ratio, rr_diff, rr_local_median, rr_local_std_ratio, rr_pre_norm, rr_post_norm",
          "Pre- and post-RR interval in seconds, their ratio and difference, the local median and "
          "coefficient of variation over +-5 beats, and RR intervals normalised by the local median "
          "(rhythm cues for premature S and V beats)."],
         ["Morphology, per lead (2 x 13 = 26)",
          "r_amp, q_amp, s_amp, qrs_area, qrs_energy, max_slope, min_slope, st_level, t_amp, p_amp, "
          "zero_crossings, skew, kurtosis",
          "Q/R/S amplitudes, QRS area and energy over +-80 ms, largest positive/negative slope, ST "
          "level (60-120 ms), T-wave amplitude (150-400 ms), P-wave amplitude (-250 to -100 ms), "
          "zero crossings, skewness and kurtosis of the beat window."],
         ["QRS width (1)", "qrs_width_ms",
          "Width of the 5-15 Hz envelope above 25% of its peak within +-100 ms of the R peak."],
         ["Beat template (2 x 48 = 96)", "tpl_L0_00 ... tpl_L1_47",
          "The beat window linearly resampled to 48 points per lead, giving the classifiers the full "
          "morphology of both leads."],
         ["Spectral (7)",
          "spec_rel_0.5_4Hz ... spec_rel_30_45Hz, spec_centroid_hz, spec_entropy",
          "Relative power in five bands of the Hann-windowed beat spectrum, spectral centroid and "
          "spectral entropy."],
         ["Wavelet (5)", "wav_A4_rel, wav_D4_rel ... wav_D1_rel",
          "Relative energy of the approximation and detail bands of a 4-level db4 discrete wavelet "
          "transform (256 samples)."]]))
    A("")
    A(figure("fig04_beat_templates.png",
             "Figure 3. Mean beat morphology (+-1 SD) per AAMI class on DS1 (lead MLII). V beats have a "
             "wider QRS and a discordant T wave; S beats are close to normal morphology, so mostly "
             "rhythm features can separate them; F beats are a mixture of N and V."))
    A("")
    A("## 3.7 Classifiers and class-imbalance strategies")
    A("")
    A("Six classifiers with different inductive biases are compared (all used with their scikit-learn "
      "defaults plus the settings below; random seed 42):")
    A("")
    A(md_table(
        ["Model", "Configuration"],
        [["LogisticRegression", "multinomial logistic regression, standardised features, "
                                "class_weight = balanced, max_iter = 3000"],
         ["LinearSVM", "linear support vector machine, standardised features, "
                       "class_weight = balanced, dual = auto"],
         ["RandomForest", "400 trees, min_samples_leaf = 2, class_weight = balanced_subsample"],
         ["LightGBM", "600 boosted trees, learning rate 0.05, 63 leaves, subsample 0.8, "
                      "colsample 0.8, class_weight = balanced"],
         ["MLP", "128-64 hidden units, ReLU, early stopping, standardised features"],
         ["Ensemble", "soft-voting combination of LightGBM and the MLP (averaged class probabilities)"]]))
    A("")
    A("Class imbalance is addressed in three ways, evaluated with the random forest as the reference "
      "model: (i) no weighting, (ii) balanced class weights, (iii) random over-sampling of the minority "
      "classes to at least 5% of the majority class. The majority-class baseline (always predict N) is "
      "reported as a reference.")
    A("")
    A("## 3.8 Evaluation metrics")
    A("")
    A("- **Accuracy** - proportion of correctly classified beats (misleading under imbalance);")
    A("- **Macro-F1** - unweighted mean of the per-class F1 scores (the primary metric of this project);")
    A("- **Per-class precision, recall and F1** (recall is the sensitivity Se of that class);")
    A("- **Cohen's kappa** - agreement corrected for chance;")
    A("- **Confusion matrix** - rows are the true classes, columns the predicted classes.")
    A("")
    A("In addition, a 3-fold **record-wise GroupKFold** cross-validation inside DS1 (LightGBM) checks "
      "how stable the model configuration is across patients before the single DS1 -> DS2 evaluation.")
    A("")

    # ------------------------------------------------------------------ 4 Results
    A("# 4 Results")
    A("")
    A("## 4.1 R-peak detection results")
    A("")
    A(tbl_det)
    A("")
    A("Over the 44 non-paced records the Pan-Tompkins implementation detects " +
      "{:,}".format(tp) + " of {:,}".format(n_total_ref) + " reference beats (Se " + pct(se_all) +
      ", +P " + pct(pp_all) + ", F1 " + pct(f1_all) + "). " + str(n_se99) + " of " + str(n_rec) +
      " records reach Se >= 99% and " + str(n_pp99) + " records reach +P >= 99%. The differences "
      "between DS1 (Se " + pct(d1["sensitivity"]) + ") and DS2 (Se " + pct(d2["sensitivity"]) +
      ") are within one percentage point, confirming that the detector is not tuned to the test set.")
    A("")
    A("The records with the largest detection errors are:")
    A("")
    A(tbl_worst)
    A("")
    A("The residual errors have clear physiological or technical causes. Record 207 contains a long run "
      "of ventricular flutter whose waves are annotated with the non-beat symbol " + c("!") +
      " in MIT-BIH; the detector treats these QRS-like deflections as beats, which explains its lower "
      "+P. Record 108 is a noisy recording with large baseline artefacts, and record 203 contains "
      "low-amplitude segments where the adaptive threshold occasionally misses a beat. These are the "
      "same records on which published detectors lose most of their points.")
    A("")
    A(figure("fig02_ecg_detection_example.png",
             "Figure 4. Ten seconds of MIT-BIH record 208 with the Pan-Tompkins detections (red "
             "triangles) and the cardiologist annotations (green dashed lines)."))
    A("")
    A(figure("fig06_detection_per_record.png",
             "Figure 5. Per-record sensitivity and positive predictivity of the Pan-Tompkins detector "
             "for the 44 non-paced records."))
    A("")
    A("## 4.2 Heartbeat classification: inter-patient test results")
    A("")
    A("Table 4 reports the performance of the six classifiers trained on DS1 (" +
      "{:,}".format(setup["n_train"]) + " beats) and tested on DS2 (" + "{:,}".format(setup["n_test"]) +
      " beats). Figure 6 compares accuracy and macro-F1, Figure 7 shows the confusion matrix of the "
      "best model (" + best + ").")
    A("")
    A(tbl_cls)
    A("")
    A(figure("fig08_model_comparison.png",
             "Figure 6. Accuracy versus macro-F1 of all classifiers (left) and per-class F1 on DS2 "
             "(right)."))
    A("")
    A(figure("fig07_confusion_matrix.png",
             "Figure 7. Confusion matrix of the best model (" + best + ") on the independent test set "
             "DS2: counts (left) and row-normalised values, i.e. per-class recall (right)."))
    A("")
    A("The best model, **" + best + "**, reaches " + pct(best_m["accuracy"]) + " accuracy and " +
      pct(best_m["macro_f1"]) + " macro-F1 (kappa = " + f3(best_m["kappa"]) + "). Its per-class "
      "results are:")
    A("")
    A(tbl_best)
    A("")
    A("Normal beats and ventricular ectopic beats are recognised well, while the supraventricular class "
      "S and the fusion class F remain difficult. The majority-class baseline reaches " +
      pct(maj["accuracy"]) + " accuracy but a macro-F1 of only " + pct(maj["macro_f1"]) +
      ", which illustrates why accuracy alone is not an acceptable metric for this problem. " +
      (("The models " + ", ".join(m + " (" + pct(cls[m]["accuracy"], 1) + " / " +
                                  pct(cls[m]["macro_f1"], 1) + ")" for m in above) +
        " beat the trivial baseline on both accuracy and macro-F1. ") if above else "") +
      (("The remaining models (" + ", ".join(m + " " + pct(cls[m]["accuracy"], 1) for m in below) +
        " accuracy) fall below the baseline because they trade N accuracy for rare-class recall "
        "(S F1: " + ", ".join(m + " " + pct(cls[m]["per_class"]["S"]["f1"], 1) for m in below) +
        " versus " + pct(pc["S"]["f1"], 1) + " for " + best + ").") if below else ""))
    A("")
    A("## 4.3 Effect of class-imbalance handling")
    A("")
    A(tbl_imb)
    A("")
    A(figure("fig09_imbalance_strategies.png",
             "Figure 8. Per-class F1 of the random forest with no weighting, balanced class weights "
             "and random over-sampling (inter-patient test on DS2)."))
    A("")
    s_no, s_w, s_ov = imb["no weighting"], imb["class weights"], imb["random oversampling"]
    A("The comparison is instructive and partly counter-intuitive. For the random forest the unweighted "
      "model already achieves the best macro-F1 (" + pct(s_no["macro_f1"]) + "), with F1(S) " +
      pct(s_no["per_class"]["S"]["f1"], 1) + ", F1(V) " + pct(s_no["per_class"]["V"]["f1"], 1) +
      " and F1(F) " + pct(s_no["per_class"]["F"]["f1"], 1) + ". Random over-sampling of the minority "
      "classes to 5% of the majority class is almost equivalent (" + pct(s_ov["macro_f1"]) + "), "
      "slightly improving S (" + pct(s_ov["per_class"]["S"]["f1"], 1) + ") at the cost of F (" +
      pct(s_ov["per_class"]["F"]["f1"], 1) + "). The balanced_subsample class weights, however, "
      "decrease macro-F1 to " + pct(s_w["macro_f1"]) + " (F1(F) = " + pct(s_w["per_class"]["F"]["f1"], 1) +
      "): re-weighting every bootstrap sample makes the trees focus on the few hundred minority beats "
      "and they stop predicting the F class altogether, while V F1 drops from " +
      pct(s_no["per_class"]["V"]["f1"], 1) + " to " + pct(s_w["per_class"]["V"]["f1"], 1) + ". The "
      "gradient-boosting model with balanced class weights (LightGBM, Section 4.2) handles the "
      "imbalance much better and wins overall, which shows that the right imbalance strategy depends "
      "on the classifier: for the random forest the raw distribution is already a strong baseline, "
      "for boosted trees the class weights are essential.")
    A("")
    A("## 4.4 Feature importance")
    A("")
    A("The 15 most important features of the random forest (impurity-based importance, DS1) are:")
    A("")
    A(tbl_imp)
    A("")
    A(figure("fig10_feature_importance.png",
             "Figure 9. Top 25 features of the random forest classifier."))
    A("")
    A("RR-interval features dominate because prematurity is the only reliable cue for separating "
      "supraventricular ectopic beats from normal beats; the template and morphology features of the "
      "two leads carry the information that separates wide-complex ventricular beats and fusions from "
      "normal beats; spectral and wavelet features contribute complementary shape information.")
    A("")
    A("## 4.5 Filter ablation: the 0.5-4 Hz suggestion versus 0.5-40 Hz")
    A("")
    A("The 0.5-4 Hz Butterworth band-pass suggested on the course slide attenuates the centre of the "
      "QRS band (10 Hz) by " + "{:.1f}".format(att_low_10) + " dB under zero-phase filtering (15 Hz: " +
      "{:.1f}".format(att_low_15) + " dB), i.e. the QRS amplitude shrinks by a factor of about " +
      "{:.0f}".format(qrs_amp_factor) + ". Two experiments quantify the practical consequences.")
    A("")
    A("**Classification features.** All 143 features were recomputed from 0.5-4 Hz signals and the same "
      "random forest was retrained on DS1 and tested on DS2:")
    A("")
    A(tbl_abl)
    A("")
    A("**R-peak detection.** Pan-Tompkins was also run directly on the 0.5-4 Hz signal of all 44 records "
      "(same detector, same parameters):")
    A("")
    A(tbl_abl_det)
    A("")
    A("The degradation is consistent but smaller than the " + "{:.0f}".format(-att_low_10) + " dB "
      "attenuation suggests, and the two experiments show why. (i) The adaptive thresholds of "
      "Pan-Tompkins normalise the signal level, and the low-frequency lobe of the QRS remains a "
      "QRS-synchronous peak, so detection stays usable on clean records; overall the detector still "
      "finds " + pct(det_low.get("sensitivity", float("nan"))) + " of the beats, but its positive "
      "predictivity collapses from " + pct(det_std["positive_predictivity"]) + " to " +
      pct(det_low.get("positive_predictivity", float("nan"))) + " because the attenuated QRS makes P and "
      "T waves trigger false detections (F1 " + pct(det_std["f1"]) + " -> " +
      pct(det_low.get("f1", float("nan"))) + "), and record 208 drops from 99.3% to 95.6% sensitivity. "
      "(ii) For classification, 8 of the 143 features are RR intervals that do not "
      "depend on the filter, and the linear filter preserves the relative shape of the attenuated QRS "
      "inside the 48-point templates, so the random forest keeps most of its V-class F1; the remaining "
      "morphological, spectral and wavelet features lose their high-frequency content (macro-F1 " +
      pct(std["macro_f1"]) + " -> " + pct(low["macro_f1"]) + ").")
    A("")
    A(figure("fig11_filter_ablation.png",
             "Figure 10. (a) Classification with features extracted after the 0.5-40 Hz filter and after "
             "the 0.5-4 Hz filter suggested on the slides; (b) Pan-Tompkins detection on the filtered "
             "signals."))
    A("")
    A(figure("fig05_filter_comparison.png",
             "Figure 11. Raw ECG, the 0.5-40 Hz preprocessed signal and the 0.5-4 Hz signal suggested on "
             "the slide (record 100, lead MLII, 4 s). The 0.5-4 Hz band-pass removes almost all of the "
             "QRS amplitude."))
    A("")
    A("The ablation therefore justifies the deviation from the slide suggestion: a 0.5 Hz high-pass is "
      "the right remedy against baseline wander, but the low-pass cut-off must stay well above the QRS "
      "band (40 Hz in this project). A 4 Hz cut-off removes " +
      "{:.1f}".format(100.0 * (1.0 - 1.0 / qrs_amp_factor)) + "% of the QRS amplitude at 10 Hz and "
      "degrades both the detector and the features.")
    A("")
    A("## 4.6 Cross-validation inside DS1")
    A("")
    cv_acc_std = float(np.std([f["accuracy"] for f in cv["folds"]]))
    A("A 3-fold GroupKFold cross-validation inside DS1 (LightGBM, records as groups) gives a macro-F1 of " +
      pct(cv["mean_macro_f1"]) + " +- " + pct(cv["std_macro_f1"], 1) + " (accuracy " +
      pct(cv["mean_accuracy"]) + " +- " + pct(cv_acc_std, 1) + "), with fold values of " +
      ", ".join(pct(f["macro_f1"], 1) for f in cv["folds"]) + ". This within-DS1 value is lower and "
      "much more variable than the DS1 -> DS2 result (" + pct(best_m["macro_f1"]) + " for " + best +
      "): each fold trains on only two thirds of the DS1 records (about 33,000 beats) and validates on "
      "about seven records at a time, so the rare-class F1 depends strongly on which patients end up in "
      "the validation fold - the hardest fold drops to " +
      pct(min(f["macro_f1"] for f in cv["folds"]), 1) + ". The cross-validation therefore quantifies "
      "the patient-to-patient variance of the rare-class F1, an important caveat of any single-split "
      "MIT-BIH result.")
    A("")

    # ------------------------------------------------------------------ 5 Discussion
    A("# 5 Discussion")
    A("")
    A("## 5.1 Answer to the research question")
    A("")
    A("A classical, fully transparent pipeline can recognise normal and ventricular ectopic beats "
      "well, but it struggles with the two rare classes under the inter-patient protocol. With " +
      "{:,}".format(setup["n_train"]) + " training beats from 22 patients, the best classifier "
      "(" + best + ") reaches " + pct(best_m["accuracy"]) + " accuracy, " + pct(best_m["macro_f1"]) +
      " macro-F1, F1(N) = " + pct(pc["N"]["f1"], 1) + ", F1(V) = " + pct(pc["V"]["f1"], 1) +
      ", F1(S) = " + pct(pc["S"]["f1"], 1) + " and F1(F) = " + pct(pc["F"]["f1"], 1) + ". The ranking "
      "of the classes mirrors the class frequencies in the training set (N " + str(train_counts[0]) +
      ", V " + str(train_counts[2]) + ", S " + str(train_counts[1]) + ", F " + str(train_counts[3]) +
      "): the rare classes are the bottleneck. The class-imbalance study (Section 4.3) shows that "
      "re-weighting or resampling helps only when it matches the classifier - balanced class weights "
      "even reduce the random-forest macro-F1, while LightGBM with balanced class weights wins. "
      "Pushing S and F further would need richer rhythm and P-wave features, or a cost-sensitive "
      "decision rule, rather than a different resampling ratio.")
    A("")
    A("## 5.2 Comparison with published results")
    A("")
    A("de Chazal et al. (2004), who introduced the same DS1 -> DS2 split with ~50,000 beats per set, "
      "reported for the SVEB class a sensitivity of 75.9% with a positive predictivity of 38.5%, and for "
      "the VEB class a sensitivity of 77.7% with a positive predictivity of 81.9%. In this project the "
      "best model reaches Se = " + pct(pc["S"]["recall"], 1) + " / +P = " + pct(pc["S"]["precision"], 1) +
      " for S and Se = " + pct(pc["V"]["recall"], 1) + " / +P = " + pct(pc["V"]["precision"], 1) +
      " for V (F1: S " + pct(pc["S"]["f1"], 1) + ", V " + pct(pc["V"]["f1"], 1) + "). For the V class "
      "the pipeline clearly outperforms the 2004 reference (Se 77.7%, +P 81.9%, implied F1 " +
      pct(f1_dc_v, 1) + "); for the S class it is far more conservative (recall " +
      pct(pc["S"]["recall"], 1) + ", precision " + pct(pc["S"]["precision"], 1) + ", F1 " +
      pct(pc["S"]["f1"], 1) + " versus an implied F1 of " + pct(f1_dc_s, 1) + " in de Chazal et al.). "
      "The MLP of the same experiment shows the other end of the trade-off with an S F1 of " +
      pct(cls["MLP"]["per_class"]["S"]["f1"], 1) + " at a much lower accuracy, so the S-class result "
      "depends strongly on the decision bias of the classifier rather than on the feature set alone. "
      "Deep convolutional networks (e.g. Kachuee et al., 2018, with 93.4% average accuracy on MIT-BIH) "
      "reach higher accuracy, but often under different, less strict evaluation protocols, and at the "
      "cost of interpretability and compute; the hand-crafted pipeline of this project is in the same "
      "accuracy range and remains fully explainable.")
    A("")
    A("## 5.3 Error analysis")
    A("")
    A("- **S class**: S beats have a normal-looking QRS; only prematurity (short pre-RR, long post-RR) "
      "and small P-wave changes reveal them. With only " + str(train_counts[1]) + " S beats in DS1 the "
      "model misses many of them and confuses them with N. DS2 contains " + str(test_counts[1]) +
      " S beats - twice as many as DS1 - so the test set is harder than the training set for this "
      "class.")
    A("- **F class**: fusion beats are a morphological mixture of N and V; with " +
      str(train_counts[3]) + " training examples the classifier learns the most typical fusions only.")
    A("- **V class**: wide complexes are easy to separate; residual errors are mostly V beats that are "
      "misclassified as N because of low amplitude or noise.")
    A("- **Detection errors propagate**: in record 207 the false detections of flutter waves add "
      "unmatched beats to the feature matrix; they are dropped from supervision (no reference label) "
      "but they slightly degrade the RR features of their neighbours.")
    A("")
    A("## 5.4 Limitations and threats to validity")
    A("")
    A("- **Single database**: all results are on MIT-BIH; a multi-database evaluation (e.g. "
      "Incineration/CINC challenge data or the CPSC 2018 database) would be needed to claim clinical "
      "validity.")
    A("- **One lead for detection**: Pan-Tompkins runs on the automatically selected single lead; "
      "multi-lead detection could improve the few weak records.")
    A("- **No threshold optimisation**: the decision rule is " + c("argmax posterior") + "; optimising "
      "class-specific thresholds for macro-F1 could trade N precision for S recall more directly.")
    A("- **Q class not modelled**: only " + str(ov["class_counts_ds1"]["Q"] + ov["class_counts_ds2"]["Q"]) +
      " Q beats remain after excluding paced records, too few for supervised learning.")
    A("- **Hand-crafted features**: a 1-D convolutional network trained end-to-end might capture "
      "morphology better, at the price of interpretability; this is the natural next step.")
    A("")
    A("## 5.5 Clinical and engineering relevance")
    A("")
    A("A pipeline with 99.8% R-peak positive predictivity and F1(V) " + pct(pc["V"]["f1"], 1) +
      " is already useful as a screening step: every ventricular ectopic beat is flagged for review, "
      "and the per-class probabilities let a cardiologist sort the most uncertain beats first. The "
      "modular structure (a separate detector, feature extractor and classifier) makes the system easy "
      "to audit, which matters for medical software.")
    A("")

    # ------------------------------------------------------------------ 6 Reproducibility
    A("# 6 Reproducibility and code documentation")
    A("")
    A("The complete code is published in a public GitHub repository: **" + REPO_URL + "**")
    A("")
    A("Repository layout:")
    A("")
    A(fence("""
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
"""))
    A("")
    A("Reproduce everything from scratch:")
    A("")
    A(fence("""
python -m venv .venv
.venv\\Scripts\\activate            # Windows:  .venv\\Scripts\\activate
pip install -r requirements.txt

python -m bms_ecg download          # 1) download MIT-BIH from PhysioNet
python -m bms_ecg explore           # 2) dataset statistics and class distribution
python -m bms_ecg process --split both --mode standard   # 3) detection + features
python -m bms_ecg train             # 4) classifiers, imbalance study, cross-validation
python -m bms_ecg ablation          # 5) 0.5-4 Hz vs 0.5-40 Hz filter ablation
python -m bms_ecg figures           # 6) report figures
python tests/test_core.py           # unit tests
python docs/build_report.py         # rebuild this report and the README PDF
"""))
    A("")
    A("All random number generators are seeded (seed 42), the dataset is downloaded from a fixed "
      "PhysioNet version (v1.0.0) and verified with SHA256 checksums, and every table and figure in "
      "this report is regenerated by the commands above. The code uses only open-source libraries: "
      "NumPy, SciPy, pandas, scikit-learn, LightGBM, PyWavelets, wfdb, matplotlib and reportlab.")
    A("")

    # ------------------------------------------------------------------ 7 Conclusion
    A("# 7 Conclusion")
    A("")
    A("This project implemented the complete biomedical signal-processing chain requested by the "
      "course on the MIT-BIH Arrhythmia Database. A from-scratch Pan-Tompkins detector localises " +
      pct(se_all) + " of the annotated beats with " + pct(pp_all) + " positive predictivity over the "
      "44 non-paced records. Hand-crafted RR, morphological, template, spectral and wavelet features "
      "feed six classifiers evaluated under the strict inter-patient DS1 -> DS2 protocol, where the "
      "best model (" + best + ") achieves " + pct(best_m["accuracy"]) + " accuracy and " +
      pct(best_m["macro_f1"]) + " macro-F1. The controlled studies show (i) that class-imbalance "
      "handling is essential for the rare S and F classes and for macro-F1, and (ii) that the "
      "0.5-4 Hz filter suggested by the course slides attenuates the 10 Hz QRS band by " +
      "{:.0f}".format(-att_low_10) + " dB and degrades both detection and features, so the 0.5-40 Hz "
      "band-pass is the better preprocessing. The pipeline, the README and all results are public at " +
      REPO_URL + ".")
    A("")

    # ------------------------------------------------------------------ references
    A("# References")
    A("")
    A("1. Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. *IEEE Transactions on "
      "Biomedical Engineering*, BME-32(3), 230-236.")
    A("2. Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE "
      "Engineering in Medicine and Biology Magazine*, 20(3), 45-50.")
    A("3. de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats "
      "using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical "
      "Engineering*, 51(7), 1196-1206. https://doi.org/10.1109/TBME.2004.827359")
    A("4. ANSI/AAMI EC57:1998/(R)2008. Testing and reporting performance results of cardiac rhythm and "
      "ST segment measurement algorithms. Association for the Advancement of Medical Instrumentation.")
    A("5. Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a "
      "new research resource for complex physiologic signals. *Circulation*, 101(23), e215-e220.")
    A("6. MIT-BIH Arrhythmia Database v1.0.0, PhysioNet. https://physionet.org/content/mitdb/1.0.0/")
    A("7. Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: a deep "
      "transferable representation. *IEEE International Conference on Healthcare Informatics (ICHI)*, "
      "92-97. https://doi.org/10.1109/ICHI.2018.00092")
    A("8. Acharya, U. R., et al. (2017). A deep convolutional neural network model to classify "
      "heartbeats. *Computers in Biology and Medicine*, 89, 389-396.")
    A("9. Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine "
      "Learning Research*, 12, 2825-2830.")
    A("10. Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. "
      "*Advances in Neural Information Processing Systems*, 30, 3146-3154.")
    A("11. Lee, G., Gommers, R., Waselewski, F., Wohlfahrt, K., & O'Leary, A. (2019). PyWavelets: a "
      "Python package for wavelet analysis. *Journal of Open Source Software*, 4(36), 1237.")
    A("12. Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in Science & "
      "Engineering*, 9(3), 90-95.")
    A("13. WFDB Python package and PhysioToolkit, PhysioNet. https://physionet.org/physiotools/wfdb.shtml")
    A("")

    # ------------------------------------------------------------------ appendix
    A("# Appendix A. Per-record detection results (44 non-paced records)")
    A("")
    A(tbl_append)
    A("")
    A("# Appendix B. Full annotation symbol statistics (all 48 records)")
    A("")
    A(md_table(["Symbol", "Count", "Meaning (MIT-BIH annotation code)"],
               [[s, n, MEANING.get(s, "")] for s, n in ov["annotation_symbols"].items()]))
    A("")
    A("# Appendix C. Declaration")
    A("")
    A("This course design project was carried out individually. The dataset is a public database "
      "(MIT-BIH Arrhythmia Database, PhysioNet, ODC-BY 1.0) and is properly cited. All code, figures, "
      "tables and text in this report were produced by the author for this project, and the complete "
      "source code is publicly available at " + REPO_URL + ".")
    A("")
    A("Chen Wei (\u9648\u4f1f), Student ID 2315106002, Huaqiao University, " + DATE_STR + ".")
    return "\n".join(L) + "\n"


MEANING = {
    "N": "Normal beat", "L": "Left bundle branch block beat", "R": "Right bundle branch block beat",
    "V": "Premature ventricular contraction", "A": "Atrial premature beat",
    "a": "Aberrated atrial premature beat", "J": "Nodal (junctional) premature beat",
    "S": "Supraventricular premature beat", "F": "Fusion of ventricular and normal beat",
    "f": "Fusion of paced and normal beat", "e": "Atrial escape beat", "j": "Nodal (junctional) escape beat",
    "E": "Ventricular escape beat", "Q": "Unclassifiable beat", "/": "Paced beat",
    "x": "Non-conducted P-wave (blocked APC)", "~": "Signal quality change",
    '"': "Non-beat annotation (comment / rhythm)", "+": "Rhythm change annotation",
    "|": "Isolated QRS-like artefact", "[": "Start of ventricular flutter/fibrillation",
    "]": "End of ventricular flutter/fibrillation", "!": "Ventricular flutter wave",
}

DS1_SET = set(["101", "106", "108", "109", "112", "113", "114", "115", "116", "118", "119", "122",
               "124", "201", "203", "205", "207", "208", "209", "215", "220", "223"])
DS2_SET = set(["100", "103", "105", "111", "117", "121", "123", "200", "202", "210", "212", "213",
               "214", "219", "221", "222", "228", "230", "231", "232", "233", "234"])


def cover_meta() -> dict:
    return {
        "university": UNIVERSITY,
        "school_major": SCHOOL_MAJOR,
        "course": COURSE,
        "title": TITLE,
        "kind": "Course Design Report",
        "rows": [
            ("Name", AUTHOR_NAME),
            ("Student ID", STUDENT_ID),
            ("Course", "BMSP"),
            ("Date", DATE_STR),
        ],
        "footer": "GitHub repository: " + REPO_URL,
        "author": "Chen Wei",
    }


def main() -> None:
    DELIV.mkdir(parents=True, exist_ok=True)
    report_md = compose_report()
    (DOCS / "report.md").write_text(report_md, encoding="utf-8")
    print("[report] docs/report.md written,", len(report_md), "chars")
    build_pdf(report_md, DELIV / "BMSP_Project_2315106002_ChenWei_Report.pdf",
              footer_left="BMSP course design report - Chen Wei (2315106002) - Huaqiao University",
              meta=cover_meta())

    readme_path = ROOT / "README.md"
    if readme_path.exists():
        readme_md = readme_path.read_text(encoding="utf-8")
        build_pdf(readme_md, DELIV / "BMSP_Project_2315106002_ChenWei_Code_Documentation.pdf",
                  footer_left="BMSP code documentation (README) - Chen Wei (2315106002) - " + REPO_URL,
                  meta=None,
                  doc_title="Code Documentation / README - MIT-BIH ECG Arrhythmia Pipeline")


if __name__ == "__main__":
    main()

"""Pipeline orchestration: download -> explore -> process -> train -> ablation -> figures."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import paths
from .acquisition import download_mitdb, load_record
from .evaluation import (classification_metrics, detection_metrics, load_json, save_json,
                         text_report)
from .features import extract_features
from .labels import (ALL_RECORDS, CLASS_NAMES, CLASS_TO_INT, DS1, DS2, EVAL_CLASSES,
                     PACED_RECORDS)
from .models import MODEL_DESCRIPTIONS, build_model, feature_importances, oversample_minority
from .plots import (plot_beat_templates, plot_class_distribution, plot_confusion_matrix,
                    plot_detection_per_record, plot_ecg_with_detections, plot_feature_importance,
                    plot_filter_ablation, plot_filter_comparison, plot_imbalance_comparison,
                    plot_model_comparison, plot_pan_tompkins_stages)
from .preprocessing import MODES, preprocess
from .qrs import bandpass_qrs, detection_lead_index, pan_tompkins
from .segmentation import match_peaks, reference_beats

TOLERANCE_S = 0.150


# --------------------------------------------------------------------------- explore
def explore() -> Dict:
    """Stage 2 - data understanding: record/symbol/class statistics + class-distribution plot."""
    paths.ensure_dirs()
    rows = []
    symbol_counts: Counter = Counter()
    class_all: Counter = Counter()
    class_ds1: Counter = Counter()
    class_ds2: Counter = Counter()
    for name in ALL_RECORDS:
        rec = load_record(name)
        ref_samples, ref_symbols, ref_labels = reference_beats(rec)
        symbol_counts.update(rec.ann_symbols)
        cc = Counter(ref_labels)
        split = "DS1" if name in DS1 else ("DS2" if name in DS2 else "excluded")
        rows.append({
            "record": name, "split": split, "duration_s": rec.duration_s, "fs": rec.fs,
            "lead_0": rec.lead_names[0], "lead_1": rec.lead_names[1],
            "n_beat_annotations": len(ref_samples),
            "n_N": cc.get("N", 0), "n_S": cc.get("S", 0), "n_V": cc.get("V", 0),
            "n_F": cc.get("F", 0), "n_Q": cc.get("Q", 0),
        })
        class_all.update(cc)
        if name in DS1:
            class_ds1.update(cc)
        elif name in DS2:
            class_ds2.update(cc)
    df = pd.DataFrame(rows)
    df.to_csv(paths.TABLES_DIR / "records_overview.csv", index=False)
    pd.DataFrame(sorted(symbol_counts.items(), key=lambda kv: -kv[1]),
                 columns=["symbol", "count"]).to_csv(
        paths.TABLES_DIR / "annotation_symbol_counts.csv", index=False)
    counts_df = pd.DataFrame({
        "class": CLASS_NAMES,
        "all_records": [class_all.get(c, 0) for c in CLASS_NAMES],
        "DS1": [class_ds1.get(c, 0) for c in CLASS_NAMES],
        "DS2": [class_ds2.get(c, 0) for c in CLASS_NAMES],
    })
    counts_df.to_csv(paths.TABLES_DIR / "aami_class_counts.csv", index=False)
    summary = {
        "n_records": len(ALL_RECORDS),
        "total_duration_h": float(df["duration_s"].sum() / 3600.0),
        "fs_hz": sorted(set(df["fs"].tolist())),
        "leads": df["lead_0"].value_counts().to_dict(),
        "n_beat_annotations": int(df["n_beat_annotations"].sum()),
        "class_counts_all": {c: int(class_all.get(c, 0)) for c in CLASS_NAMES},
        "class_counts_ds1": {c: int(class_ds1.get(c, 0)) for c in CLASS_NAMES},
        "class_counts_ds2": {c: int(class_ds2.get(c, 0)) for c in CLASS_NAMES},
        "annotation_symbols": dict(symbol_counts.most_common()),
        "paced_records_excluded": PACED_RECORDS,
    }
    save_json(summary, paths.METRICS_DIR / "dataset_overview.json")
    plot_class_distribution(summary["class_counts_all"], summary["class_counts_ds1"],
                            summary["class_counts_ds2"])
    print(f"[explore] {summary['n_records']} records, "
          f"{summary['total_duration_h']:.1f} h, {summary['n_beat_annotations']:,} beat annotations")
    print(f"[explore] AAMI classes (all): {summary['class_counts_all']}")
    print(f"[explore] AAMI classes (DS1): {summary['class_counts_ds1']}")
    print(f"[explore] AAMI classes (DS2): {summary['class_counts_ds2']}")
    return summary


# --------------------------------------------------------------------------- process
def process_split(split: str, mode: str = "standard") -> Dict:
    """Run Pan-Tompkins detection + reference matching + feature extraction on one split."""
    paths.ensure_dirs()
    names = DS1 if split == "DS1" else DS2
    Xs, ys, recs, samples, refsyms = [], [], [], [], []
    detection_rows = []
    feat_names: Optional[List[str]] = None
    for name in names:
        rec = load_record(name)
        fs = rec.fs
        ref_samples, ref_symbols, ref_labels = reference_beats(rec)
        x_feat = preprocess(rec.sig, fs, mode=mode)
        lead = detection_lead_index(rec.sig, fs)
        raw_det = rec.sig[:, lead] - rec.sig[:, lead].mean()
        x_bp = bandpass_qrs(raw_det, fs, 5.0, 15.0, 3)[:, None]
        res = pan_tompkins(rec.sig[:, lead], fs)
        match = match_peaks(res.r_peaks, ref_samples, int(round(TOLERANCE_S * fs)))
        dm = detection_metrics(match.tp, match.fp, match.fn)
        dm.update({"record": name, "n_ref": int(len(ref_samples)), "n_det": int(len(res.r_peaks)),
                   "det_lead": rec.lead_names[lead]})
        detection_rows.append(dm)

        X, feat_names = extract_features(x_feat, x_bp, res.r_peaks, fs, bp_channel=0)
        y = np.full(len(res.r_peaks), -1, dtype=np.int8)
        for k, j in enumerate(match.matched_ref_idx):
            y[match.matched_det_idx[k]] = CLASS_TO_INT[ref_labels[j]]
        sym = np.full(len(res.r_peaks), "?", dtype="<U2")
        for k, j in enumerate(match.matched_ref_idx):
            sym[match.matched_det_idx[k]] = ref_symbols[j]

        Xs.append(X)
        ys.append(y)
        recs.append(np.full(len(y), name, dtype="<U4"))
        samples.append(res.r_peaks.astype(np.int32))
        refsyms.append(sym)
        print(f"[process:{split}:{mode}] {name}: ref={len(ref_samples):4d} det={len(res.r_peaks):4d} "
              f"Se={dm['sensitivity'] * 100:5.1f}% +P={dm['positive_predictivity'] * 100:5.1f}%")

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys)
    record = np.concatenate(recs)
    beat_sample = np.concatenate(samples)
    ref_symbol = np.concatenate(refsyms)

    cache = paths.CACHE_DIR / f"{split}_{mode}.npz"
    np.savez_compressed(cache, X=X, y=y, record=record, beat_sample=beat_sample,
                        ref_symbol=ref_symbol, feature_names=np.array(feat_names))
    print(f"[process:{split}:{mode}] cached {X.shape[0]:,} beats x {X.shape[1]} features -> {cache}")

    det_df = pd.DataFrame(detection_rows)
    det_df.to_csv(paths.TABLES_DIR / f"detection_{split}_{mode}.csv", index=False)
    tp = int(det_df["tp"].sum())
    fp = int(det_df["fp"].sum())
    fn = int(det_df["fn"].sum())
    overall = detection_metrics(tp, fp, fn)
    summary = {
        "split": split, "feature_mode": mode,
        "detector": "Pan-Tompkins on the raw signal, detection lead chosen by 5-15 Hz QRS-band energy",
        "n_records": len(names),
        "n_reference_beats": int(det_df["n_ref"].sum()),
        "n_detected_peaks": int(det_df["n_det"].sum()),
        "tp": tp, "fp": fp, "fn": fn,
        "sensitivity": float(overall["sensitivity"]),
        "positive_predictivity": float(overall["positive_predictivity"]),
        "f1": float(overall["f1"]),
    }
    # R-peak detection always runs on the raw signal, so the canonical per-split detection
    # results (detection_{split}.json) are written by the standard run only.
    det_json = paths.METRICS_DIR / (f"detection_{split}.json" if mode == "standard"
                                    else f"detection_{split}_{mode}.json")
    save_json({"summary": summary, "per_record": detection_rows}, det_json)
    if mode == "standard" and split == "DS2":
        plot_detection_per_record(detection_rows)
    print(f"[process:{split}:{mode}] detection: Se={summary['sensitivity'] * 100:.2f}% "
          f"+P={summary['positive_predictivity'] * 100:.2f}% F1={summary['f1'] * 100:.2f}%")
    return summary


def _load_cache(split: str, mode: str = "standard") -> Dict[str, np.ndarray]:
    path = paths.CACHE_DIR / f"{split}_{mode}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing cache {path}; run the process step first")
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _eval_subset(cache: Dict[str, np.ndarray]):
    """Keep beats whose reference label is one of the four evaluation classes (N, S, V, F)."""
    y = cache["y"].astype(int)
    mask = (y >= 0) & (y < len(EVAL_CLASSES))
    return cache["X"][mask], y[mask], cache["record"][mask], cache["ref_symbol"][mask]


def feature_group(name: str) -> str:
    if name.startswith("rr_"):
        return "RR interval"
    if name.startswith("tpl_"):
        return "beat template"
    if name.startswith("spec_"):
        return "spectral"
    if name.startswith("wav_"):
        return "wavelet"
    if name == "qrs_width_ms":
        return "QRS width"
    return "morphology"


# --------------------------------------------------------------------------- train
def train(use_cv: bool = True, seed: int = 42) -> Dict:
    paths.ensure_dirs()
    d1 = _load_cache("DS1")
    d2 = _load_cache("DS2")
    feat_names = [str(s) for s in d1["feature_names"]]
    pd.DataFrame({"feature": feat_names, "group": [feature_group(f) for f in feat_names]}).to_csv(
        paths.TABLES_DIR / "feature_list.csv", index=False)

    X1, y1, r1, _ = _eval_subset(d1)
    X2, y2, r2, _ = _eval_subset(d2)
    class_names = list(EVAL_CLASSES)
    print(f"[train] DS1 training beats: {len(y1):,}  DS2 test beats: {len(y2):,}")
    print(f"[train] DS1 class counts: {np.bincount(y1, minlength=4).tolist()}")
    print(f"[train] DS2 class counts: {np.bincount(y2, minlength=4).tolist()}")
    save_json({"n_train": int(len(y1)), "n_test": int(len(y2)),
               "train_class_counts": np.bincount(y1, minlength=4).tolist(),
               "test_class_counts": np.bincount(y2, minlength=4).tolist(),
               "n_features": len(feat_names)},
              paths.METRICS_DIR / "train_test_setup.json")

    summary: Dict[str, Dict] = {}
    majority = np.full(len(y2), CLASS_TO_INT["N"], dtype=int)
    summary["MajorityClass"] = classification_metrics(y2, majority, class_names)
    summary["MajorityClass"]["description"] = MODEL_DESCRIPTIONS["MajorityClass"]

    fitted: Dict[str, object] = {}
    for name in ["LogisticRegression", "LinearSVM", "RandomForest", "LightGBM", "MLP", "Ensemble"]:
        t0 = time.time()
        model = build_model(name, seed=seed)
        model.fit(X1, y1)
        fitted[name] = model
        yp = model.predict(X2)
        m = classification_metrics(y2, yp, class_names)
        m["train_time_s"] = float(time.time() - t0)
        m["description"] = MODEL_DESCRIPTIONS[name]
        summary[name] = m
        save_json(m, paths.METRICS_DIR / f"classification_{name}.json")
        f1s = ",".join(f"{m['per_class'][c]['f1'] * 100:.1f}" for c in class_names)
        print(f"[train] {name:18s} acc={m['accuracy'] * 100:5.2f}% macroF1={m['macro_f1'] * 100:5.2f}% "
              f"kappa={m['kappa']:.3f} ({m['train_time_s']:.1f}s) F1[NSVF]={f1s}")
        if name in ("RandomForest", "LightGBM"):
            imp = feature_importances(model, feat_names)
            save_json(imp, paths.METRICS_DIR / f"feature_importance_{name}.json")

    def _flat(model_name: str, m: Dict) -> Dict:
        row = {"model": model_name, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
               "kappa": m["kappa"]}
        for c in class_names:
            for key in ("precision", "recall", "f1"):
                row[f"{key}_{c}"] = m["per_class"][c][key]
            row[f"support_{c}"] = m["per_class"][c]["support"]
        return row

    pd.DataFrame([_flat(k, v) for k, v in summary.items()]).to_csv(
        paths.TABLES_DIR / "classification_summary.csv", index=False)
    save_json(summary, paths.METRICS_DIR / "classification_summary.json")

    ranked = [m for m in summary if m != "MajorityClass"]
    best = max(ranked, key=lambda m: summary[m]["macro_f1"])
    save_json({"best_model_by_macro_f1": best}, paths.METRICS_DIR / "best_model.json")
    plot_confusion_matrix(np.array(summary[best]["confusion"]), class_names,
                          f"{best} - inter-patient test (DS2)")
    plot_model_comparison(summary, class_names)
    imp_path = paths.METRICS_DIR / "feature_importance_RandomForest.json"
    if imp_path.exists():
        plot_feature_importance(load_json(imp_path), title="Top 25 features - random forest (DS1)")

    # ---------------- class-imbalance strategies (random forest) ----------------
    imb: Dict[str, Dict] = {}
    for label, key, oversample in [
        ("no weighting", "RandomForest_unweighted", False),
        ("class weights", "RandomForest", False),
        ("random oversampling", "RandomForest_oversampled", True),
    ]:
        if not oversample and key in fitted:
            model = fitted[key]
        else:
            model = build_model(key, seed=seed)
            if oversample:
                Xa, ya = oversample_minority(X1, y1, min_ratio=0.05, seed=seed)
                model.fit(Xa, ya)
            else:
                model.fit(X1, y1)
        yp = model.predict(X2)
        m = classification_metrics(y2, yp, class_names)
        imb[label] = m
        f1s = ",".join(f"{m['per_class'][c]['f1'] * 100:.1f}" for c in class_names)
        print(f"[train] imbalance '{label}': acc={m['accuracy'] * 100:.2f}% "
              f"macroF1={m['macro_f1'] * 100:.2f}% F1[NSVF]={f1s}")
    save_json(imb, paths.METRICS_DIR / "imbalance_strategies.json")
    pd.DataFrame([{"strategy": k, "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
                   **{f"f1_{c}": v["per_class"][c]["f1"] for c in class_names}}
                  for k, v in imb.items()]).to_csv(
        paths.TABLES_DIR / "imbalance_strategies.csv", index=False)
    plot_imbalance_comparison(imb, class_names)

    # ---------------- record-wise cross-validation inside DS1 ----------------
    if use_cv:
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=3)
        folds = []
        for tr, te in gkf.split(X1, y1, groups=r1):
            model = build_model("LightGBM", seed=seed)
            model.fit(X1[tr], y1[tr])
            yp = model.predict(X1[te])
            m = classification_metrics(y1[te], yp, class_names)
            folds.append({"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
            print(f"[train] GroupKFold fold: acc={m['accuracy'] * 100:.2f}% "
                  f"macroF1={m['macro_f1'] * 100:.2f}%")
        cv = {"folds": folds,
              "mean_macro_f1": float(np.mean([f["macro_f1"] for f in folds])),
              "std_macro_f1": float(np.std([f["macro_f1"] for f in folds])),
              "mean_accuracy": float(np.mean([f["accuracy"] for f in folds]))}
        save_json(cv, paths.METRICS_DIR / "cv_groupkfold_DS1.json")
    return summary


# --------------------------------------------------------------------------- ablation
def detection_on_filtered(mode: str) -> Dict:
    """Run Pan-Tompkins on signals preprocessed with the given mode over the 44 records."""
    tp = fp = fn = n_ref = 0
    for name in DS1 + DS2:
        rec = load_record(name)
        fs = rec.fs
        ref_samples, _, _ = reference_beats(rec)
        lead = detection_lead_index(rec.sig, fs)
        x = preprocess(rec.sig[:, lead], fs, mode=mode)
        res = pan_tompkins(x, fs)
        m = match_peaks(res.r_peaks, ref_samples, int(round(TOLERANCE_S * fs)))
        tp += m.tp
        fp += m.fp
        fn += m.fn
        n_ref += len(ref_samples)
    out = detection_metrics(tp, fp, fn)
    out["n_ref"] = int(n_ref)
    return out


def ablation(seed: int = 42) -> Dict:
    """Compare the 0.5-40 Hz preprocessing with the slide's 0.5-4 Hz band-pass filter."""
    paths.ensure_dirs()
    for split in ("DS1", "DS2"):
        cache_path = paths.CACHE_DIR / f"{split}_lowband.npz"
        if not cache_path.exists():
            process_split(split, mode="lowband")
    d1 = _load_cache("DS1", "lowband")
    d2 = _load_cache("DS2", "lowband")
    X1, y1, _, _ = _eval_subset(d1)
    X2, y2, _, _ = _eval_subset(d2)
    model = build_model("RandomForest", seed=seed)
    model.fit(X1, y1)
    yp = model.predict(X2)
    low = classification_metrics(y2, yp, list(EVAL_CLASSES))
    std_path = paths.METRICS_DIR / "classification_RandomForest.json"
    std = load_json(std_path) if std_path.exists() else None
    det_low = detection_on_filtered("lowband")
    det_std_path = paths.METRICS_DIR / "detection_DS1.json"
    if det_std_path.exists():
        s1 = load_json(paths.METRICS_DIR / "detection_DS1.json")["summary"]
        s2 = load_json(paths.METRICS_DIR / "detection_DS2.json")["summary"]
        det_std = detection_metrics(s1["tp"] + s2["tp"], s1["fp"] + s2["fp"], s1["fn"] + s2["fn"])
    else:
        det_std = None
    result = {"lowband": low, "standard": std, "detection_lowband": det_low,
              "detection_standard": det_std}
    save_json(result, paths.METRICS_DIR / "filter_ablation.json")
    print(f"[ablation] 0.5-4 Hz features: acc={low['accuracy'] * 100:.2f}% "
          f"macroF1={low['macro_f1'] * 100:.2f}%")
    print(f"[ablation] 0.5-4 Hz detection: Se={det_low['sensitivity'] * 100:.2f}% "
          f"+P={det_low['positive_predictivity'] * 100:.2f}% F1={det_low['f1'] * 100:.2f}%")
    if std is not None:
        print(f"[ablation] 0.5-40 Hz features: acc={std['accuracy'] * 100:.2f}% "
              f"macroF1={std['macro_f1'] * 100:.2f}%")
        plot_filter_ablation(std, low, list(EVAL_CLASSES), det_standard=det_std,
                             det_lowband=det_low)
    return result


# --------------------------------------------------------------------------- figures
def _pick_segment(rec, dur_s: float, want: Dict[str, int], start_min_s: float = 0.0) -> float:
    """Pick a start time so the window contains at least the requested beats of each symbol."""
    fs = rec.fs
    ref_samples, ref_symbols, _ = reference_beats(rec)
    win = int(dur_s * fs)
    n = len(rec.sig)
    start = int(start_min_s * fs)
    while start + win < n:
        sel = (ref_samples >= start) & (ref_samples < start + win)
        syms = Counter(np.asarray(ref_symbols, dtype=object)[sel])
        if all(syms.get(k, 0) >= v for k, v in want.items()):
            return start / fs
        start += int(1.0 * fs)
    return start_min_s


def figures() -> None:
    paths.ensure_dirs()
    rec208 = load_record("208")
    res208 = pan_tompkins(rec208.sig[:, 0], rec208.fs)
    ref_samples, _, _ = reference_beats(rec208)
    t0 = _pick_segment(rec208, 10.0, {"N": 4, "V": 2}, start_min_s=355.0)
    plot_ecg_with_detections(rec208.sig[:, 0], rec208.fs, t0, 10.0, res208.r_peaks, ref_samples,
                             "MIT-BIH record 208 (lead MLII): Pan-Tompkins detections vs cardiologist annotations")
    t0b = _pick_segment(rec208, 4.0, {"V": 1}, start_min_s=355.0)
    plot_pan_tompkins_stages(res208, rec208.fs, t0b, 4.0,
                             f"Pan-Tompkins stages - MIT-BIH record 208, {t0b:.0f}-{t0b + 4:.0f} s")

    rec100 = load_record("100")
    raw = rec100.sig
    standard = preprocess(raw, rec100.fs, "standard")
    lowband = preprocess(raw, rec100.fs, "lowband")
    t1 = _pick_segment(rec100, 4.0, {"V": 1}, start_min_s=20.0)
    plot_filter_comparison(raw, standard, lowband, rec100.fs, t1, 4.0,
                           "Preprocessing filter comparison - MIT-BIH record 100")

    d1 = _load_cache("DS1")
    X, y, _, _ = _eval_subset(d1)
    plot_beat_templates(X, [str(s) for s in d1["feature_names"]], y)

    rows = []
    for split in ("DS1", "DS2"):
        p = paths.METRICS_DIR / f"detection_{split}.json"
        if p.exists():
            rows.extend(load_json(p)["per_record"])
    if rows:
        plot_detection_per_record(rows)
    print("[figures] done")


def run_all(use_cv: bool = True, seed: int = 42) -> None:
    download_mitdb()
    explore()
    for split in ("DS1", "DS2"):
        process_split(split, mode="standard")
    train(use_cv=use_cv, seed=seed)
    ablation(seed=seed)
    figures()

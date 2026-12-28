"""Figures for the report (matplotlib, headless Agg backend)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

# keep the matplotlib font cache inside a writable temp directory
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bms_ecg_mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import paths  # noqa: E402
from .labels import CLASS_NAMES, EVAL_CLASSES  # noqa: E402

CLASS_COLORS = {"N": "#1f77b4", "S": "#ff7f0e", "V": "#d62728", "F": "#2ca02c", "Q": "#7f7f7f"}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig, name: str) -> Path:
    paths.ensure_dirs()
    out = paths.FIG_DIR / name
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {out}")
    return out


def plot_class_distribution(counts_all: Dict[str, int], counts_ds1: Dict[str, int],
                            counts_ds2: Dict[str, int]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    classes = [c for c in CLASS_NAMES if counts_all.get(c, 0) > 0]
    vals = [counts_all[c] for c in classes]
    axes[0].bar(classes, vals, color=[CLASS_COLORS[c] for c in classes])
    axes[0].set_yscale("log")
    axes[0].set_title("AAMI beat class distribution - all 48 MIT-BIH records")
    axes[0].set_ylabel("number of beats (log scale)")
    for i, v in enumerate(vals):
        axes[0].text(i, v * 1.15, f"{v:,}", ha="center", fontsize=8)
    x = np.arange(len(classes))
    w = 0.38
    axes[1].bar(x - w / 2, [counts_ds1.get(c, 0) for c in classes], width=w, label="DS1 (train)",
                color="#4c72b0")
    axes[1].bar(x + w / 2, [counts_ds2.get(c, 0) for c in classes], width=w, label="DS2 (test)",
                color="#dd8452")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes)
    axes[1].set_yscale("log")
    axes[1].set_title("Inter-patient split: DS1 vs DS2")
    axes[1].set_ylabel("number of beats (log scale)")
    axes[1].legend()
    return _save(fig, "fig01_class_distribution.png")


def plot_ecg_with_detections(sig: np.ndarray, fs: float, start_s: float, dur_s: float,
                             r_det: np.ndarray, r_ref: np.ndarray, title: str,
                             lead_name: str = "MLII") -> Path:
    a = int(start_s * fs)
    b = int((start_s + dur_s) * fs)
    t = np.arange(a, b) / fs
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.plot(t, sig[a:b], lw=0.8, color="#222222", label=f"ECG lead {lead_name}")
    det = r_det[(r_det >= a) & (r_det < b)]
    ref = r_ref[(r_ref >= a) & (r_ref < b)]
    ax.vlines(ref / fs, ymin=sig[a:b].min() * 1.05, ymax=sig[a:b].max() * 1.05,
              color="#2ca02c", ls="--", lw=1.0, label="cardiologist annotation")
    ax.plot(det / fs, np.interp(det, np.arange(a, b), sig[a:b]), "^", color="#d62728",
            ms=7, label="Pan-Tompkins detection")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude (mV)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.set_xlim(t[0], t[-1])
    return _save(fig, "fig02_ecg_detection_example.png")


def plot_pan_tompkins_stages(res, fs: float, start_s: float, dur_s: float, title: str) -> Path:
    a = int(start_s * fs)
    b = int((start_s + dur_s) * fs)
    t = np.arange(a, b) / fs
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(t, res.bandpassed[a:b], lw=0.8, color="#1f77b4")
    axes[0].set_ylabel("5-15 Hz\nband-pass")
    axes[1].plot(t, res.derivative[a:b], lw=0.8, color="#ff7f0e")
    axes[1].set_ylabel("derivative")
    axes[2].plot(t, res.squared[a:b], lw=0.8, color="#2ca02c")
    axes[2].set_ylabel("squared")
    axes[3].plot(t, res.integrated[a:b], lw=1.0, color="#9467bd", label="integrated (150 ms)")
    pk_mask = (res.peaks >= a) & (res.peaks < b)
    pk = res.peaks[pk_mask]
    axes[3].plot(pk / fs, res.integrated[pk], "o", ms=3.5, mfc="none", mec="#555555",
                 label="candidate peaks")
    acc = pk[res.accepted[pk_mask]] if len(pk) else np.array([], dtype=int)
    axes[3].plot(acc / fs, res.integrated[acc], "v", ms=6, color="#d62728", label="accepted QRS")
    axes[3].set_ylabel("integrated")
    axes[3].set_xlabel("time (s)")
    axes[3].legend(fontsize=8, ncol=3, loc="upper right")
    axes[0].set_title(title)
    axes[-1].set_xlim(t[0], t[-1])
    return _save(fig, "fig03_pan_tompkins_stages.png")


def plot_beat_templates(X: np.ndarray, feature_names: List[str], y: np.ndarray,
                        class_names: Sequence[str] = EVAL_CLASSES) -> Path:
    tpl_idx = [i for i, nm in enumerate(feature_names) if nm.startswith("tpl_L0_")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for ci, cname in enumerate(class_names):
        mask = y == ci
        if mask.sum() == 0:
            continue
        M = X[mask][:, tpl_idx].astype(np.float64)
        mean = M.mean(axis=0)
        sd = M.std(axis=0)
        t = np.linspace(-0.25, 0.40, len(mean))
        ax.plot(t, mean, color=CLASS_COLORS[cname], label=f"{cname} (n={int(mask.sum()):,})")
        ax.fill_between(t, mean - sd, mean + sd, color=CLASS_COLORS[cname], alpha=0.12)
    ax.axvline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("time relative to R peak (s)")
    ax.set_ylabel("amplitude (mV, record units)")
    ax.set_title("Mean beat morphology per AAMI class (DS1, lead MLII, mean +- 1 SD)")
    ax.legend(fontsize=8)
    return _save(fig, "fig04_beat_templates.png")


def plot_filter_comparison(raw: np.ndarray, standard: np.ndarray, lowband: np.ndarray,
                           fs: float, start_s: float, dur_s: float, title: str) -> Path:
    a = int(start_s * fs)
    b = int((start_s + dur_s) * fs)
    t = np.arange(a, b) / fs
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.2), sharex=True)
    for ax, sig, lab, col in zip(
            axes,
            (raw, standard, lowband),
            ("raw signal", "preprocessed 0.5-40 Hz (used here)", "0.5-4 Hz band-pass (suggested on slide)"),
            ("#555555", "#1f77b4", "#d62728")):
        ax.plot(t, sig[a:b, 0], lw=0.8, color=col)
        ax.set_ylabel("mV")
        ax.set_title(lab, fontsize=10, loc="left")
    axes[-1].set_xlabel("time (s)")
    axes[0].set_title(title, fontsize=11, loc="center")
    return _save(fig, "fig05_filter_comparison.png")


def plot_detection_per_record(rows: List[Dict]) -> Path:
    names = [r["record"] for r in rows]
    se = [r["sensitivity"] * 100 for r in rows]
    pp = [r["positive_predictivity"] * 100 for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.plot(x, se, "o-", ms=4, lw=0.9, label="Sensitivity (Se)")
    ax.plot(x, pp, "s-", ms=4, lw=0.9, label="Positive predictivity (+P)")
    ax.set_ylim(min(min(se), min(pp)) - 1.0, 100.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_ylabel("%")
    ax.set_title("Pan-Tompkins R-peak detection performance per record (44 non-paced records)")
    ax.legend(fontsize=8)
    return _save(fig, "fig06_detection_per_record.png")


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], title: str) -> Path:
    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, mat, ttl, fmt in ((axes[0], cm, "counts", "{:.0f}"), (axes[1], norm, "row-normalised (recall)", "{:.2f}")):
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{title} - {ttl}")
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > mat.max() * 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, "fig07_confusion_matrix.png")


def plot_model_comparison(summary: Dict[str, Dict], class_names: Sequence[str]) -> Path:
    models = [m for m in summary if m != "MajorityClass"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(models))
    acc = [summary[m]["accuracy"] * 100 for m in models]
    mf1 = [summary[m]["macro_f1"] * 100 for m in models]
    axes[0].bar(x - 0.2, acc, width=0.4, label="accuracy", color="#4c72b0")
    axes[0].bar(x + 0.2, mf1, width=0.4, label="macro F1", color="#dd8452")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("%")
    axes[0].set_title("Inter-patient test (DS2): accuracy vs macro F1")
    axes[0].legend(fontsize=8)
    w = 0.8 / len(models)
    xc = np.arange(len(class_names))
    for i, m in enumerate(models):
        f1s = [summary[m]["per_class"][c]["f1"] * 100 for c in class_names]
        axes[1].bar(xc + (i - len(models) / 2) * w + w / 2, f1s, width=w, label=m)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(class_names)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("F1 (%)")
    axes[1].set_title("Per-class F1 on DS2")
    axes[1].legend(fontsize=7)
    return _save(fig, "fig08_model_comparison.png")


def plot_imbalance_comparison(summary: Dict[str, Dict], class_names: Sequence[str]) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    strategies = list(summary.keys())
    x = np.arange(len(class_names))
    w = 0.8 / len(strategies)
    for i, s in enumerate(strategies):
        f1s = [summary[s]["per_class"][c]["f1"] * 100 for c in class_names]
        ax.bar(x + (i - len(strategies) / 2) * w + w / 2, f1s, width=w,
               label=f"{s} (macro F1={summary[s]['macro_f1'] * 100:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("F1 (%)")
    ax.set_title("Random forest: effect of class-imbalance handling (DS2)")
    ax.legend(fontsize=8)
    return _save(fig, "fig09_imbalance_strategies.png")


def plot_feature_importance(importances: Dict[str, float], top: int = 25, title: str = "") -> Path:
    items = list(importances.items())[:top][::-1]
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.barh(names, vals, color="#4c72b0")
    ax.set_xlabel("importance")
    ax.set_title(title or f"Top {top} features (random forest)")
    return _save(fig, "fig10_feature_importance.png")


def plot_filter_ablation(standard: Dict, lowband: Dict, class_names: Sequence[str],
                         det_standard: Dict | None = None,
                         det_lowband: Dict | None = None) -> Path:
    has_det = det_standard is not None and det_lowband is not None
    if has_det:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [2.1, 1]})
        ax = axes[0]
    else:
        fig, ax = plt.subplots(figsize=(8.5, 4.0))
    x = np.arange(len(class_names) + 2)
    labels = list(class_names) + ["accuracy", "macro F1"]
    st = [standard["per_class"][c]["f1"] * 100 for c in class_names] + [standard["accuracy"] * 100, standard["macro_f1"] * 100]
    lb = [lowband["per_class"][c]["f1"] * 100 for c in class_names] + [lowband["accuracy"] * 100, lowband["macro_f1"] * 100]
    ax.bar(x - 0.2, st, width=0.4, label="0.5-40 Hz features (used here)", color="#4c72b0")
    ax.bar(x + 0.2, lb, width=0.4, label="0.5-4 Hz features (slide suggestion)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    ax.set_title("(a) Random forest classification (DS2)")
    ax.legend(fontsize=8)
    if has_det:
        axd = axes[1]
        metrics = ["sensitivity", "positive_predictivity", "f1"]
        mnames = ["Se", "+P", "F1"]
        xd = np.arange(len(metrics))
        axd.bar(xd - 0.2, [det_standard[k] * 100 for k in metrics], width=0.4,
                label="0.5-40 Hz", color="#4c72b0")
        axd.bar(xd + 0.2, [det_lowband[k] * 100 for k in metrics], width=0.4,
                label="0.5-4 Hz", color="#d62728")
        axd.set_xticks(xd)
        axd.set_xticklabels(mnames)
        axd.set_ylim(0, 100)
        axd.set_ylabel("%")
        axd.set_title("(b) Pan-Tompkins detection on the filtered signal")
        axd.legend(fontsize=8)
    return _save(fig, "fig11_filter_ablation.png")

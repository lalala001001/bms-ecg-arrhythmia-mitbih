"""Stage 6 - Feature extraction for individual heartbeats.

Features are computed on a window of -0.25 s ... +0.40 s around every detected R peak:

* RR-interval features (rhythm): pre/post RR, ratios, local median / variability
* morphological features (both leads): Q/R/S amplitudes, QRS area/energy, slopes,
  ST level, T amplitude, P amplitude, zero crossings, skewness, kurtosis
* QRS width estimated from the 5-15 Hz envelope
* downsample template of the beat (48 points per lead, linear interpolation)
* spectral band powers + centroid + entropy (FFT of the Hann-windowed beat)
* wavelet sub-band energies (db4, 4 levels)

All features are vectorised over beats with NumPy operations (2-D beat matrices), so the
whole 44-record dataset (>100k beats) is featurised in a few seconds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pywt

from .segmentation import beat_windows


@dataclass
class FeatureConfig:
    pre_s: float = 0.25
    post_s: float = 0.40
    template_points: int = 48
    wavelet: str = "db4"
    wavelet_level: int = 4
    wavelet_points: int = 256
    rr_window: int = 5          # +- beats for local RR statistics
    eps: float = 1e-12


def _resample_weights(length: int, points: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, length - 1.0, points)
    i0 = np.floor(x).astype(np.int64)
    i1 = np.minimum(i0 + 1, length - 1)
    alpha = x - i0
    return i0, i1, alpha


def _resample(w: np.ndarray, points: int) -> np.ndarray:
    """Linear resampling of (n, L) windows to (n, points)."""
    L = w.shape[1]
    i0, i1, alpha = _resample_weights(L, points)
    return w[:, i0] * (1.0 - alpha)[None, :] + w[:, i1] * alpha[None, :]


def _seg(w: np.ndarray, c: int, fs: float, a_s: float, b_s: float) -> np.ndarray:
    a = c + int(round(a_s * fs))
    b = c + int(round(b_s * fs)) + 1
    return w[:, max(0, a):b]


def extract_features(x_std: np.ndarray, x_bp: np.ndarray, r_idx: np.ndarray, fs: float,
                     cfg: FeatureConfig | None = None,
                     bp_channel: int = 0) -> Tuple[np.ndarray, List[str]]:
    """Compute the feature matrix (n_beats, n_features) and the list of feature names.

    x_std : preprocessed signal used for features, shape (n_samples, channels)
    x_bp  : 5-15 Hz band-passed signal (QRS envelope / width), shape (n_samples, channels)
    r_idx : detected R-peak sample indices
    bp_channel : channel of x_bp used for the QRS-width feature (the detection lead)
    """
    cfg = cfg or FeatureConfig()
    eps = cfg.eps
    x_std = np.asarray(x_std, dtype=np.float64)
    if x_std.ndim == 1:
        x_std[:, None]
        x_std = x_std[:, None]
    x_bp = np.asarray(x_bp, dtype=np.float64)
    if x_bp.ndim == 1:
        x_bp = x_bp[:, None]
    r = np.asarray(r_idx, dtype=np.int64)
    n_channels = x_std.shape[1]
    pre = int(round(cfg.pre_s * fs))
    post = int(round(cfg.post_s * fs))
    L = pre + post + 1
    c = pre
    nb = len(r)

    name_parts: dict[str, np.ndarray] = {}
    names: List[str] = []

    def add(name: str, values: np.ndarray) -> None:
        name_parts[name] = np.asarray(values, dtype=np.float64).reshape(nb)
        names.append(name)

    if nb == 0:
        return np.zeros((0, 0), dtype=np.float32), []

    W, valid = beat_windows(x_std, r, pre, post)             # (nb, C, L)
    Wb, _ = beat_windows(x_bp, r, pre, post)

    # ------------------------------------------------------------------ RR features
    rr_sec = np.diff(r).astype(np.float64) / fs              # length nb-1
    if nb > 1:
        pre_rr = np.concatenate(([np.nan], rr_sec))
        post_rr = np.concatenate((rr_sec, [np.nan]))
        k = cfg.rr_window
        padded = np.pad(rr_sec, (k, k), mode="edge")
        local_med_rr = np.array([np.median(padded[i:i + 2 * k + 1]) for i in range(len(rr_sec))])
        local_std_rr = np.array([np.std(padded[i:i + 2 * k + 1]) for i in range(len(rr_sec))])
        beat_med = np.empty(nb)
        beat_med[:-1] = local_med_rr
        beat_med[-1] = local_med_rr[-1]
        beat_std = np.empty(nb)
        beat_std[:-1] = local_std_rr
        beat_std[-1] = local_std_rr[-1]
        pre_rr = np.where(np.isnan(pre_rr), beat_med, pre_rr)
        post_rr = np.where(np.isnan(post_rr), beat_med, post_rr)
    else:
        pre_rr = np.array([0.8])
        post_rr = np.array([0.8])
        beat_med = np.array([0.8])
        beat_std = np.array([0.0])
    add("rr_pre", pre_rr)
    add("rr_post", post_rr)
    add("rr_ratio", pre_rr / (post_rr + eps))
    add("rr_diff", post_rr - pre_rr)
    add("rr_local_median", beat_med)
    add("rr_local_std_ratio", beat_std / (beat_med + eps))
    add("rr_pre_norm", pre_rr / (beat_med + eps))
    add("rr_post_norm", post_rr / (beat_med + eps))

    # ------------------------------------------------------------------ morphology
    for ch in range(n_channels):
        w = W[:, ch, :]
        tag = f"L{ch}_"
        qrs = _seg(w, c, fs, -0.08, 0.08)
        slopes = np.diff(qrs, axis=1) * fs
        mu = w.mean(axis=1, keepdims=True)
        sd = w.std(axis=1, keepdims=True) + 1e-8
        z = (w - mu) / sd
        add(tag + "r_amp", _seg(w, c, fs, -0.04, 0.04).max(axis=1))
        add(tag + "q_amp", _seg(w, c, fs, -0.12, -0.02).min(axis=1))
        add(tag + "s_amp", _seg(w, c, fs, 0.02, 0.12).min(axis=1))
        add(tag + "qrs_area", np.abs(qrs).sum(axis=1) / fs)
        add(tag + "qrs_energy", (qrs ** 2).sum(axis=1) / fs)
        add(tag + "max_slope", slopes.max(axis=1))
        add(tag + "min_slope", slopes.min(axis=1))
        add(tag + "st_level", _seg(w, c, fs, 0.06, 0.12).mean(axis=1))
        add(tag + "t_amp", _seg(w, c, fs, 0.15, 0.40).max(axis=1))
        add(tag + "p_amp", _seg(w, c, fs, -0.25, -0.10).max(axis=1))
        add(tag + "zero_crossings", (np.diff(np.signbit(qrs).astype(np.int8), axis=1) != 0).sum(axis=1).astype(float))
        add(tag + "skew", (z ** 3).mean(axis=1))
        add(tag + "kurtosis", (z ** 4).mean(axis=1) - 3.0)

    # QRS width from the 5-15 Hz envelope of the detection lead
    hw = int(round(0.10 * fs))
    cseg = Wb[:, bp_channel, c - hw:c + hw + 1]
    thr = 0.25 * np.abs(cseg).max(axis=1, keepdims=True) + eps
    add("qrs_width_ms", (np.abs(cseg) > thr).sum(axis=1) / fs * 1000.0)

    # ------------------------------------------------------------------ beat templates
    M = cfg.template_points
    for ch in range(n_channels):
        tpl = _resample(W[:, ch, :], M)
        for j in range(M):
            add(f"tpl_L{ch}_{j:02d}", tpl[:, j])

    # ------------------------------------------------------------------ spectral
    w0 = W[:, 0, :]
    hann = np.hanning(L)[None, :]
    spec = np.abs(np.fft.rfft(w0 * hann, axis=1)) ** 2
    freqs = np.fft.rfftfreq(L, 1.0 / fs)
    keep = freqs >= 0.5
    total = spec[:, keep].sum(axis=1) + eps
    for lo, hi in ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)):
        band = spec[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)
        add(f"spec_rel_{lo:g}_{hi:g}Hz", band / total)
    add("spec_centroid_hz", (spec * freqs[None, :]).sum(axis=1) / (spec.sum(axis=1) + eps))
    p = spec / (spec.sum(axis=1, keepdims=True) + eps)
    add("spec_entropy", -(p * np.log(p + eps)).sum(axis=1) / np.log(spec.shape[1]))

    # ------------------------------------------------------------------ wavelet energies
    i0, i1, alpha = _resample_weights(L, cfg.wavelet_points)
    w256 = w0[:, i0] * (1.0 - alpha)[None, :] + w0[:, i1] * alpha[None, :]
    coeffs = pywt.wavedec(w256, cfg.wavelet, level=cfg.wavelet_level, axis=1)
    energies = np.stack([(c_ ** 2).sum(axis=1) for c_ in coeffs], axis=1)  # cA4, cD4, cD3, cD2, cD1
    rel = energies / (energies.sum(axis=1, keepdims=True) + eps)
    for j, coef in enumerate(coeffs):
        level = cfg.wavelet_level - j
        kind = "A" if j == 0 else "D"
        add(f"wav_{kind}{level}_rel", rel[:, j])

    X = np.stack([name_parts[nm] for nm in names], axis=1).astype(np.float32)
    bad = ~np.isfinite(X)
    if np.any(bad):
        X[bad] = 0.0
    return X, names

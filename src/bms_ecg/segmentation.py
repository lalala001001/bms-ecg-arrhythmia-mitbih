"""Stage 5 - Beat segmentation, detection matching and reference labelling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .labels import is_beat_symbol, map_symbol


@dataclass
class MatchResult:
    """Result of one-to-one greedy matching between detected and reference beat positions."""
    tp: int
    fp: int
    fn: int
    matched_det_idx: np.ndarray   # indices into the detected array
    matched_ref_idx: np.ndarray   # indices into the reference array
    fp_det_idx: np.ndarray
    fn_ref_idx: np.ndarray

    @property
    def sensitivity(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 1.0

    @property
    def positive_predictivity(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 1.0

    @property
    def f1(self) -> float:
        se, pp = self.sensitivity, self.positive_predictivity
        return 2 * se * pp / (se + pp) if (se + pp) else 0.0


def match_peaks(detected: np.ndarray, reference: np.ndarray, tolerance: int) -> MatchResult:
    """Greedy two-pointer matching: a detection matches the closest reference within tolerance."""
    det = np.sort(np.asarray(detected, dtype=np.int64))
    ref = np.sort(np.asarray(reference, dtype=np.int64))
    i = j = 0
    m_det: list[int] = []
    m_ref: list[int] = []
    while i < len(det) and j < len(ref):
        d = int(det[i] - ref[j])
        if abs(d) <= tolerance:
            m_det.append(i)
            m_ref.append(j)
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    m_det_a = np.asarray(m_det, dtype=np.int64)
    m_ref_a = np.asarray(m_ref, dtype=np.int64)
    fp_mask = np.ones(len(det), dtype=bool)
    fp_mask[m_det_a] = False
    fn_mask = np.ones(len(ref), dtype=bool)
    fn_mask[m_ref_a] = False
    return MatchResult(len(m_det_a), int(fp_mask.sum()), int(fn_mask.sum()),
                       m_det_a, m_ref_a, np.flatnonzero(fp_mask), np.flatnonzero(fn_mask))


def reference_beats(rec) -> Tuple[np.ndarray, List[str], List[str]]:
    """Reference beat annotations (samples, symbols, AAMI labels); non-beat symbols dropped."""
    samples, symbols, labels = [], [], []
    for s, sym in zip(rec.ann_samples, rec.ann_symbols):
        if not is_beat_symbol(sym):
            continue
        samples.append(int(s))
        symbols.append(sym)
        labels.append(map_symbol(sym) or "Q")
    return np.asarray(samples, dtype=np.int64), symbols, labels


def beat_windows(signal: np.ndarray, r_idx: np.ndarray, pre: int, post: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (n_beats, n_channels, L) windows centred on the R peaks.

    Out-of-range samples are zero-padded; the boolean mask (n_beats, L) marks valid samples.
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    r = np.asarray(r_idx, dtype=np.int64)
    offsets = np.arange(-pre, post + 1)
    idx = r[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < n)
    clipped = np.clip(idx, 0, n - 1)
    w = x[clipped]                       # (n_beats, L, channels)
    w = np.transpose(w, (0, 2, 1))       # (n_beats, channels, L)
    w = w * valid[:, None, :]
    return w, valid

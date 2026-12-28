"""Stage 3 - Signal preprocessing (filtering).

The course slide suggests a 0.5-4 Hz band-pass filter before feature extraction.  A 0.5-4 Hz
band-pass removes baseline wander but it also removes the QRS complex itself (most QRS energy
sits between 5 and 20 Hz), so the standard ECG practice used here is a 0.5-40 Hz band-pass.
Both variants are implemented: `standard` is used for the main results and `lowband` is kept
as an ablation to quantify the effect of the suggested filter on downstream classification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt

MODES = ("standard", "lowband", "raw")

DESCRIPTIONS = {
    "standard": "0.5-40 Hz zero-phase Butterworth band-pass (order 3): removes baseline wander, "
                "muscle noise and 60 Hz mains interference while keeping QRS/T morphology.",
    "lowband": "0.5-4 Hz zero-phase Butterworth band-pass (order 3): the filter suggested on the "
               "course slide - keeps baseline wander / low-frequency waves, attenuates the QRS.",
    "raw": "No filtering (only mean removal).",
}


@dataclass(frozen=True)
class FilterSpec:
    low: Optional[float]
    high: Optional[float]
    order: int = 3


SPECS = {
    "standard": FilterSpec(0.5, 40.0, 3),
    "lowband": FilterSpec(0.5, 4.0, 3),
    "raw": None,
}


def bandpass(signal: np.ndarray, fs: float, low: float, high: float, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass (SOS + filtfilt), works on 1-D or (n, channels)."""
    nyq = fs / 2.0
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64), axis=0)


def highpass(signal: np.ndarray, fs: float, cutoff: float = 0.5, order: int = 2) -> np.ndarray:
    nyq = fs / 2.0
    sos = butter(order, cutoff / nyq, btype="highpass", output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64), axis=0)


def lowpass(signal: np.ndarray, fs: float, cutoff: float = 40.0, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    sos = butter(order, cutoff / nyq, btype="lowpass", output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64), axis=0)


def preprocess(signal: np.ndarray, fs: float, mode: str = "standard") -> np.ndarray:
    """Apply the preprocessing chain of the chosen mode; returns float64 (n, channels)."""
    if mode not in SPECS:
        raise ValueError(f"unknown preprocessing mode {mode!r}; choose from {MODES}")
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x = x - x.mean(axis=0, keepdims=True)
    spec = SPECS[mode]
    if spec is None:
        return x
    return bandpass(x, fs, spec.low, spec.high, spec.order)

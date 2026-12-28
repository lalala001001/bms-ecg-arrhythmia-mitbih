"""Lightweight sanity tests (no pytest required):

    python tests/test_core.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bms_ecg.features import extract_features  # noqa: E402
from bms_ecg.labels import (ALL_RECORDS, DS1, DS2, PACED_RECORDS, map_symbol)  # noqa: E402
from bms_ecg.preprocessing import preprocess  # noqa: E402
from bms_ecg.qrs import pan_tompkins  # noqa: E402
from bms_ecg.segmentation import match_peaks  # noqa: E402


def test_aami_mapping():
    assert map_symbol("N") == "N"
    assert map_symbol("L") == "N"
    assert map_symbol("V") == "V"
    assert map_symbol("E") == "V"
    assert map_symbol("A") == "S"
    assert map_symbol("J") == "S"
    assert map_symbol("F") == "F"
    assert map_symbol("/") == "Q"
    assert map_symbol("+") is None       # rhythm annotation -> not a beat
    assert map_symbol("~") is None


def test_splits():
    assert not set(DS1) & set(DS2)
    assert set(DS1) | set(DS2) | set(PACED_RECORDS) == set(ALL_RECORDS)
    assert len(DS1) == 22 and len(DS2) == 22
    assert len(ALL_RECORDS) == 48


def _synthetic_ecg(fs=360, duration=12.0, hr=72):
    rng = np.random.default_rng(0)
    n = int(fs * duration)
    t = np.arange(n) / fs
    x = 0.04 * rng.standard_normal(n)
    period = 60.0 / hr
    centres = np.arange(0.6, duration - 0.6, period)
    for c in centres:
        x += 1.2 * np.exp(-((t - c) / 0.012) ** 2)
        x -= 0.35 * np.exp(-((t - c - 0.03) / 0.015) ** 2)
        x += 0.25 * np.exp(-((t - c - 0.22) / 0.05) ** 2)
    return x, (centres * fs).astype(int)


def test_pan_tompkins_synthetic():
    fs = 360
    x, truth = _synthetic_ecg(fs=fs)
    res = pan_tompkins(x, fs)
    m = match_peaks(res.r_peaks, truth, tolerance=int(0.15 * fs))
    assert m.sensitivity == 1.0, f"sensitivity {m.sensitivity}"
    assert m.positive_predictivity == 1.0, f"+P {m.positive_predictivity}"


def test_match_peaks_basic():
    det = np.array([100, 500, 900, 1300])
    ref = np.array([105, 505, 1350])
    m = match_peaks(det, ref, 20)
    assert m.tp == 2 and m.fn == 1 and m.fp == 2
    assert np.allclose(m.matched_det_idx, [0, 1])


def test_preprocess_shapes():
    x = np.random.default_rng(1).standard_normal((3600, 2))
    y = preprocess(x, 360.0, "standard")
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    z = preprocess(x, 360.0, "lowband")
    assert np.isfinite(z).all()


def test_features_shape_and_finite():
    fs = 360
    x, truth = _synthetic_ecg(fs=fs)
    res = pan_tompkins(x, fs)
    sig = np.stack([x, x * 0.5], axis=1)
    X, names = extract_features(sig, res.bandpassed[:, None].repeat(2, axis=1), res.r_peaks, fs)
    assert X.shape == (len(res.r_peaks), len(names))
    assert np.isfinite(X).all()
    assert "rr_pre" in names and "qrs_width_ms" in names and "wav_A4_rel" in names


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in fns:
        fn()
        print(f"PASS {name}")
    print(f"all {len(fns)} tests passed")

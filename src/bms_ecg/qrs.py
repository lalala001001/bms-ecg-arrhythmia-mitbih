"""Stage 4 - Pan-Tompkins QRS (R-peak) detector implemented from scratch.

Reference: Pan J. & Tompkins W.J., "A real-time QRS detection algorithm",
IEEE Transactions on Biomedical Engineering, 32(3):230-236, 1985.

Algorithm
---------
1. band-pass filter 5-15 Hz        - maximises QRS energy, suppresses P/T waves and noise
2. 5-point derivative              - emphasises the steep slopes of the QRS complex
3. squaring                        - non-linear amplification of large slopes (QRS >> P/T)
4. moving-window integration 150ms - single smooth envelope peak per QRS complex
5. adaptive double thresholds      - SPKI / NPKI running estimates, THRESHOLD1 = NPKI + 0.25 (SPKI-NPKI)
   + refractory period 200 ms      - no second detection inside the same QRS
   + T-wave discrimination         - 360 ms window, slope comparison with the previous QRS
   + search-back                   - when RR > 1.66 * RR_average, re-use peaks above 0.5 * THRESHOLD1
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass
class PanTompkinsParams:
    band_low: float = 5.0
    band_high: float = 15.0
    band_order: int = 3
    integrate_window_s: float = 0.150
    refractory_s: float = 0.200
    t_wave_window_s: float = 0.360
    t_wave_slope_ratio: float = 0.5
    search_back_ratio: float = 1.66
    search_back_threshold_ratio: float = 0.5
    spki_init_divisor: float = 3.0
    npki_init_divisor: float = 2.0
    init_window_s: float = 2.0
    rr_avg_n: int = 8
    fiducial_radius_s: float = 0.10
    slope_radius_s: float = 0.05


@dataclass
class PanTompkinsResult:
    r_peaks: np.ndarray        # fiducial R-peak sample indices (sorted)
    bandpassed: np.ndarray
    derivative: np.ndarray
    squared: np.ndarray
    integrated: np.ndarray
    thresholds: np.ndarray     # THRESHOLD1 evaluated at every candidate peak
    peaks: np.ndarray          # candidate peak sample indices (integrated signal)
    accepted: np.ndarray       # bool mask over candidate peaks


def bandpass_qrs(x: np.ndarray, fs: float, low: float = 5.0, high: float = 15.0,
                 order: int = 3) -> np.ndarray:
    sos = butter(order, [low / (fs / 2.0), high / (fs / 2.0)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)


def detection_lead_index(signal: np.ndarray, fs: float) -> int:
    """Pick the lead with the strongest 5-15 Hz (QRS band) energy for R-peak detection.

    Most MIT-BIH records have MLII as the first lead, but a few (e.g. 114) store V5 first
    with a much smaller QRS amplitude; selecting the lead by QRS-band energy avoids missing
    beats on the weaker channel.
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1 or x.shape[1] == 1:
        return 0
    scores = []
    for ch in range(x.shape[1]):
        v = x[:, ch] - x[:, ch].mean()
        bp = bandpass_qrs(v, fs, 5.0, 15.0, 3)
        scores.append(float(np.percentile(np.abs(bp), 99)))
    return int(np.argmax(scores))


def pan_tompkins(signal: np.ndarray, fs: float,
                 params: Optional[PanTompkinsParams] = None) -> PanTompkinsResult:
    """Detect R peaks in a single-lead ECG signal (samples)."""
    p = params or PanTompkinsParams()
    x = np.asarray(signal, dtype=np.float64).ravel()
    n = len(x)
    x = x - x.mean()
    if n < int(2 * fs):
        z = np.zeros(n)
        return PanTompkinsResult(np.array([], dtype=np.int64), z, z, z, z, np.zeros(0),
                                 np.array([], dtype=np.int64), np.zeros(0, dtype=bool))

    bp = bandpass_qrs(x, fs, p.band_low, p.band_high, p.band_order)
    kernel = np.array([1.0, 2.0, 0.0, -2.0, -1.0]) / 8.0
    deriv = np.convolve(bp, kernel, mode="same")
    squared = deriv ** 2
    win = max(1, int(round(p.integrate_window_s * fs)))
    integrated = np.convolve(squared, np.ones(win) / win, mode="same")

    distance = max(1, int(round(p.refractory_s * fs)))
    peaks, _ = find_peaks(integrated, distance=distance)
    m = len(peaks)
    accepted = np.zeros(m, dtype=bool)
    thresholds = np.zeros(m, dtype=np.float64)
    if m == 0:
        return PanTompkinsResult(np.array([], dtype=np.int64), bp, deriv, squared, integrated,
                                 thresholds, peaks, accepted)

    init_end = int(round(p.init_window_s * fs))
    init_mask = peaks < init_end
    if not np.any(init_mask):
        init_mask = np.zeros(m, dtype=bool)
        init_mask[: min(4, m)] = True
    spki = max(float(np.max(integrated[peaks[init_mask]]) / p.spki_init_divisor), 1e-12)
    npki = max(float(np.mean(integrated[peaks[init_mask]]) / p.npki_init_divisor), 1e-12)

    rr_hist: list[int] = []
    last_fid: Optional[int] = None
    last_slope: Optional[float] = None
    pending: list[int] = []
    r_peaks: list[int] = []

    refr_n = int(round(p.refractory_s * fs))
    tw_n = int(round(p.t_wave_window_s * fs))
    fid_r = max(1, int(round(p.fiducial_radius_s * fs)))
    slope_r = max(1, int(round(p.slope_radius_s * fs)))

    def fiducial_at(center: int) -> int:
        a = max(0, center - fid_r)
        b = min(n, center + fid_r + 1)
        return a + int(np.argmax(np.abs(bp[a:b])))

    def slope_at(center: int) -> float:
        a = max(0, center - slope_r)
        b = min(n, center + slope_r + 1)
        return float(np.max(np.abs(deriv[a:b])))

    def is_t_wave(cand_center: int) -> bool:
        if last_fid is None or last_slope is None:
            return False
        if cand_center - last_fid >= tw_n:
            return False
        return slope_at(cand_center) < p.t_wave_slope_ratio * last_slope

    def accept(idx: int) -> None:
        nonlocal last_fid, last_slope, spki
        center = int(peaks[idx])
        fid = fiducial_at(center)
        if last_fid is not None and fid - last_fid > 0:
            rr_hist.append(fid - last_fid)
        spki = 0.125 * float(integrated[center]) + 0.875 * spki
        last_fid = fid
        last_slope = slope_at(center)
        accepted[idx] = True
        r_peaks.append(fid)

    for idx in range(m):
        pk = int(peaks[idx])
        val = float(integrated[pk])
        th1 = npki + 0.25 * (spki - npki)
        thresholds[idx] = th1

        # search-back if the RR gap exceeds 1.66 x the running average
        if last_fid is not None and rr_hist:
            rr_ref = float(np.mean(rr_hist[-p.rr_avg_n:]))
            if (pk - last_fid) > p.search_back_ratio * rr_ref and pending:
                th2 = p.search_back_threshold_ratio * th1
                cands = [c for c in pending if int(peaks[c]) > last_fid + refr_n]
                if cands:
                    best = max(cands, key=lambda c: integrated[peaks[c]])
                    if float(integrated[peaks[best]]) > th2 and not is_t_wave(int(peaks[best])):
                        accept(best)
                        pending = [c for c in pending if int(peaks[c]) > int(peaks[best])]

        if last_fid is not None and (pk - last_fid) < refr_n:
            npki = 0.125 * val + 0.875 * npki
            pending.append(idx)
            continue

        if val > th1:
            if is_t_wave(pk):
                npki = 0.125 * val + 0.875 * npki
                pending.append(idx)
                continue
            accept(idx)
            pending = []
        else:
            npki = 0.125 * val + 0.875 * npki
            pending.append(idx)

    r_arr = np.unique(np.asarray(r_peaks, dtype=np.int64)) if r_peaks else np.array([], dtype=np.int64)
    return PanTompkinsResult(r_arr, bp, deriv, squared, integrated, thresholds, peaks, accepted)

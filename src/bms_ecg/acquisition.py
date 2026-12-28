"""Stage 1 - Data acquisition.

Downloads the MIT-BIH Arrhythmia Database (PhysioNet, v1.0.0, open access, ODC-BY 1.0) and
loads records with the WFDB Python package.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import wfdb

from . import paths
from .labels import ALL_RECORDS

BASE_URL = "https://physionet.org/files/mitdb/1.0.0/"
HEADERS = {"User-Agent": "bms-ecg-course-project/1.0 (reproducible course pipeline)"}


def _fetch(session, url: str, tries: int = 5, timeout: int = 90) -> bytes | None:
    for attempt in range(tries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200 and r.content:
                return r.content
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))
    return None


def download_mitdb(dest: Path | str | None = None, records: List[str] | None = None,
                   workers: int = 6) -> Path:
    """Download .hea/.dat/.atr files of the selected records (+RECORDS +SHA256SUMS.txt)."""
    import requests

    dest = Path(dest) if dest is not None else paths.MITDB_DIR
    dest.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)

    records = records or ALL_RECORDS
    sums: dict[str, str] = {}
    blob = _fetch(session, BASE_URL + "SHA256SUMS.txt")
    if blob:
        (dest / "SHA256SUMS.txt").write_bytes(blob)
        for line in blob.decode(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                sums[parts[-1].lstrip("*")] = parts[0].lower()
    for extra in ("RECORDS", "ANNOTATORS"):
        b = _fetch(session, BASE_URL + extra)
        if b:
            (dest / extra).write_bytes(b)

    files = [f"{r}.{ext}" for r in records for ext in ("hea", "dat", "atr")]

    def fetch_one(name: str):
        path = dest / name
        if path.exists() and path.stat().st_size > 0:
            if name not in sums or hashlib.sha256(path.read_bytes()).hexdigest() == sums[name]:
                return name, "cached", path.stat().st_size
        blob = _fetch(session, BASE_URL + name)
        if blob is None:
            return name, "FAILED", 0
        if name in sums and hashlib.sha256(blob).hexdigest() != sums[name]:
            return name, "SHA_MISMATCH", 0
        path.write_bytes(blob)
        return name, "ok", len(blob)

    problems = []
    total = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for name, status, size in pool.map(fetch_one, files):
            total += size
            if status not in ("ok", "cached"):
                problems.append((name, status))
    print(f"[acquisition] {len(files) - len(problems)}/{len(files)} files ready, "
          f"{total / 2**20:.1f} MB in {dest}")
    if problems:
        raise RuntimeError(f"Download problems: {problems[:10]}")
    return dest


@dataclass
class Record:
    """A loaded MIT-BIH record with its reference annotations."""
    name: str
    fs: float
    sig: np.ndarray            # (n_samples, 2) float64, physical units (mV)
    lead_names: List[str]
    ann_samples: np.ndarray    # sample index of each annotation
    ann_symbols: List[str]     # annotation symbol (beat / rhythm / comment)
    comments: List[str]

    @property
    def duration_s(self) -> float:
        return len(self.sig) / self.fs


def load_record(name: str, data_dir: Path | str | None = None) -> Record:
    """Load one record (signal + atr annotations) with WFDB."""
    data_dir = Path(data_dir) if data_dir is not None else paths.MITDB_DIR
    base = str(data_dir / name)
    rec = wfdb.rdrecord(base)
    ann = wfdb.rdann(base, "atr")
    return Record(
        name=name,
        fs=float(rec.fs),
        sig=np.asarray(rec.p_signal, dtype=np.float64),
        lead_names=list(rec.sig_name),
        ann_samples=np.asarray(ann.sample, dtype=np.int64),
        ann_symbols=list(ann.symbol),
        comments=list(rec.comments or []),
    )

"""Annotation handling and the AAMI EC57 heartbeat class mapping.

MIT-BIH Arrhythmia Database beat annotations are cardiologist labels (N, L, R, V, A, ...).
Following the ANSI/AAMI EC57 standard and de Chazal et al. (2004), beat symbols are grouped
into five super-classes:

    N : normal / bundle-branch-block / escape beats        symbols N, L, R, e, j
    S : supraventricular ectopic beats                     symbols A, a, J, S
    V : ventricular ectopic beats                          symbols V, E
    F : fusion beats                                       symbol  F
    Q : unclassifiable beats                               symbols /, f, Q

Records 102, 104, 107 and 217 contain paced beats and are excluded from evaluation, as
recommended by AAMI EC57.  The remaining 44 records are split into DS1 (training) and DS2
(test) exactly as in de Chazal et al., "Automatic classification of heartbeats using ECG
morphology and heartbeat interval features", IEEE TBME 51(7), 2004.
"""
from __future__ import annotations

from typing import Optional

# All beat annotation symbols that can appear in MIT-BIH .atr files (AAMI EC57 beat set).
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")

# AAMI EC57 super-class mapping.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
# Symbols that are beat-like but not part of the standard AAMI table.  They are mapped to Q
# (unclassifiable) so that the beat segmentation stays complete; validated against the data.
EXTRA_BEAT_TO_Q = {"B", "r", "n", "?"}

CLASS_NAMES = ["N", "S", "V", "F", "Q"]          # label order
EVAL_CLASSES = ["N", "S", "V", "F"]             # classes used for supervised learning/evaluation
CLASS_TO_INT = {c: i for i, c in enumerate(CLASS_NAMES)}

# Records with paced beats (AAMI EC57 recommendation: exclude from analysis).
PACED_RECORDS = ["102", "104", "107", "217"]

# Inter-patient splits (de Chazal et al., 2004).
DS1 = ["101", "106", "108", "109", "112", "113", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223"]
DS2 = ["100", "103", "105", "111", "117", "121", "123", "200", "202", "210", "212", "213",
       "214", "219", "221", "222", "228", "230", "231", "232", "233", "234"]

ALL_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112",
    "113", "114", "115", "116", "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210", "212", "213", "214", "215",
    "217", "219", "220", "221", "222", "223", "228", "230", "231", "232", "233", "234",
]


def map_symbol(symbol: str) -> Optional[str]:
    """Map a MIT-BIH annotation symbol to an AAMI class; None for non-beat annotations."""
    if symbol in AAMI_MAP:
        return AAMI_MAP[symbol]
    if symbol in EXTRA_BEAT_TO_Q:
        return "Q"
    return None


def is_beat_symbol(symbol: str) -> bool:
    return symbol in BEAT_SYMBOLS or symbol in AAMI_MAP or symbol in EXTRA_BEAT_TO_Q


def label_to_int(label: Optional[str]) -> int:
    """Integer code for an AAMI label, -1 when unknown/unmapped."""
    if label is None:
        return -1
    return CLASS_TO_INT.get(label, -1)

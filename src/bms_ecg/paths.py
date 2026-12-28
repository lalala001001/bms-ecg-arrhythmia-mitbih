"""Central path configuration for the project (everything lives inside the repository)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MITDB_DIR = DATA_DIR / "mitdb"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"
DOCS_DIR = PROJECT_ROOT / "docs"


def ensure_dirs() -> None:
    for d in (DATA_DIR, MITDB_DIR, RESULTS_DIR, FIG_DIR, METRICS_DIR, TABLES_DIR, CACHE_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)

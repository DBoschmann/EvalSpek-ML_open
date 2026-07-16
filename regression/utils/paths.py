from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EXPORTS_DIR = PROCESSED_DIR / "exports"
PAIRED_INDICES_DIR = PROCESSED_DIR / "paired_indices"
SPLIT_MANIFESTS_DIR = PROCESSED_DIR / "split_manifests"
DOMAIN_GAP_DIR = PROCESSED_DIR / "domain_gap"
REGION_MASKS_DIR = PROCESSED_DIR / "region_masks"
REPORTS_DIR = DATA_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
LOGS_DIR = REPORTS_DIR / "logs"
SUMMARIES_DIR = REPORTS_DIR / "summaries"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
REGRESSION_V2_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "regression"
REGRESSION_V2_STUDIES_DIR = REGRESSION_V2_CHECKPOINTS_DIR / "studies"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

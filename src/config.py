from pathlib import Path

# -------------------------
# Project Paths
# -------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data"

RAW_DATA = DATA_PATH / "raw"

INTERIM_DATA = DATA_PATH / "interim"

PROCESSED_DATA = DATA_PATH / "processed"

REPORTS = PROJECT_ROOT / "reports"

FIGURES = REPORTS / "figures"

TABLES = REPORTS / "tables"

MODELS = PROJECT_ROOT / "models"

# -------------------------
# Random State
# -------------------------

RANDOM_STATE = 42
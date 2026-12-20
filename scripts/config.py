from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
ANNOTATIONS_DIR = PROJECT_DIR / "annotations"

MODEL_ID = "Qwen/Qwen3-4B"
JUDGE_MODEL_ID = "Qwen/Qwen3-4B"
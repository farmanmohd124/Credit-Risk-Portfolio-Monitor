"""Central paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

TARGET = "target_default"
RANDOM_STATE = 42
N_FOLDS = 5

# Artefacts produced by `python -m src.build` and read by the app
MASTER = PROC / "master.csv.gz"
SCORES = PROC / "scores.csv.gz"
ANOMALIES = PROC / "anomalies.csv.gz"
DQ_LOG = PROC / "dq_log.csv"
METRICS = PROC / "model_metrics.json"
IMPORTANCE = PROC / "feature_importance.csv"
FACTS = PROC / "fact_sheet.json"
INSIGHTS = PROC / "insights.json"
MODEL = PROC / "gbm_model.joblib"
LR_MODEL = PROC / "lr_model.joblib"
DECISIONS = PROC / "review_decisions.csv"   # analyst confirm / dismiss log


def _load_dotenv() -> None:
    """Tiny .env reader (avoids an extra dependency). Existing env vars win."""
    import os
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

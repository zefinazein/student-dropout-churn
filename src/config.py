from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw"
PROCESSED_DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
TEST_SIZE = 0.2      # evaluation protocol: 80% train / 20% test
N_FOLD = 5           # evaluation protocol: 5-fold StratifiedGroupKFold on train
SEED = 42
CUTOFF_DAY = 60      # prediction cutoff: only data up to day 60 is used for features
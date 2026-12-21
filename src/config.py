"""All experiment settings live here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "AirQualityUCI.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
METRIC_DIR = RESULTS_DIR / "metrics"

TARGET = "NO2(GT)"
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15

LOOKBACKS = [14, 30, 60]
HIDDEN_SIZES = [32, 64, 128]
MODEL_NAMES = ["plain", "attention"]
SEARCH_SEEDS = [0, 1, 2]
FINAL_SEEDS = [0, 1, 2, 3, 4]
HORIZONS = [1, 3, 7, 14]

NUM_LAYERS, NUM_HEADS, DROPOUT = 2, 4, 0.2
LR, BATCH_SIZE, MAX_EPOCHS, PATIENCE = 1e-3, 16, 100, 10
MIN_HOURS_OBSERVED = 18  # a day counts as "observed" with at least this many readings

from pathlib import Path
import pandas as pd

# -------- PATHS---------------
PROJECT_DIR = Path(__file__).resolve().parent.parent

PARTIAL_DIR = PROJECT_DIR / "results" / "partial"
RESULTS_DIR = PROJECT_DIR / "results"

CONFIG_OUTPUT = RESULTS_DIR / "all_configurations.csv"
METRICS_OUTPUT = RESULTS_DIR / "all_metrics.csv"

# ------------- CHECK INPUT FILES ---------------

if not PARTIAL_DIR.exists():
    raise FileNotFoundError(
        f"Partial results directory not found: {PARTIAL_DIR}"
    )

config_files = sorted(PARTIAL_DIR.glob("config_*.csv"))
metrics_files = sorted(PARTIAL_DIR.glob("metrics_*.csv"))

if not config_files:
    raise FileNotFoundError("No configuration CSV files found.")

if not metrics_files:
    raise FileNotFoundError("No metrics CSV files found.")

if len(config_files) != len(metrics_files):
    raise ValueError(
        f"Different number of files: "
        f"{len(config_files)} configuration files and "
        f"{len(metrics_files)} metrics files."
    )

# ------------ AGGREGATE CONFIGURATIONS -----------------

config_dataframes = [
    pd.read_csv(file) for file in config_files
]

all_configurations = pd.concat(
    config_dataframes,
    ignore_index=True
)

all_configurations.to_csv(
    CONFIG_OUTPUT,
    index=False
)

# --------------- AGGREGATE METRICS ------------------

metrics_dataframes = [
    pd.read_csv(file) for file in metrics_files
]

all_metrics = pd.concat(
    metrics_dataframes,
    ignore_index=True
)

all_metrics.to_csv(
    METRICS_OUTPUT,
    index=False
)

# ----------------- SUMMARY ------------------------

print("Aggregation completed successfully.", flush=True)

print(f"Datasets aggregated: {len(config_files)}", flush=True)
print(f"Configurations: {len(all_configurations)} rows", flush=True)
print(f"Metrics: {len(all_metrics)} rows", flush=True)

print(f"Saved: {CONFIG_OUTPUT}", flush=True)
print(f"Saved: {METRICS_OUTPUT}", flush=True)
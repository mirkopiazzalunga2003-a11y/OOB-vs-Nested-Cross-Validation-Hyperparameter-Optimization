
from pathlib import Path
import sys
import pandas as pd


# ============================================================
# 1. DIRECTORIES
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# Supports both:
#   project/src/aggregate_results.py
#   project/aggregate_results.py
if SCRIPT_DIR.name == "src":
    PROJECT_DIR = SCRIPT_DIR.parent
else:
    PROJECT_DIR = SCRIPT_DIR

RESULTS_DIR = PROJECT_DIR / "results"
PARTIAL_DIR = RESULTS_DIR / "partial"

CONFIG_OUTPUT = RESULTS_DIR / "all_configurations.csv"
METRICS_OUTPUT = RESULTS_DIR / "all_metrics.csv"


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def check_files(config_files, metrics_files):
    """
    Check that configuration and metric files exist
    and that each dataset has both files.
    """

    if not PARTIAL_DIR.exists():
        raise FileNotFoundError(
            f"Partial results directory not found: {PARTIAL_DIR}"
        )

    if not config_files:
        raise FileNotFoundError(
            f"No configuration files found in {PARTIAL_DIR}"
        )

    if not metrics_files:
        raise FileNotFoundError(
            f"No metric files found in {PARTIAL_DIR}"
        )

    config_datasets = {
        file.stem.removeprefix("config_")
        for file in config_files
    }

    metrics_datasets = {
        file.stem.removeprefix("metrics_")
        for file in metrics_files
    }

    if config_datasets != metrics_datasets:
        missing_metrics = config_datasets - metrics_datasets
        missing_config = metrics_datasets - config_datasets

        raise ValueError(
            "Configuration and metric files do not match.\n"
            f"Missing metric files for: {missing_metrics}\n"
            f"Missing configuration files for: {missing_config}"
        )

    print(f"Found {len(config_files)} datasets.", flush=True)


def read_partial_files(files, prefix, required_columns):
    """
    Read all partial CSV files and check their structure.
    """

    dataframes = []

    for file in files:

        dataset_name = file.stem.removeprefix(prefix)

        try:
            df = pd.read_csv(file)
        except pd.errors.EmptyDataError:
            raise ValueError(f"Empty CSV file: {file}")

        if df.empty:
            raise ValueError(f"No data found in: {file}")

        # Check required columns
        missing_columns = set(required_columns) - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns in {file.name}: {missing_columns}"
            )

        # Each partial file must contain exactly one dataset
        datasets = df["dataset"].dropna().unique()

        if len(datasets) != 1:
            raise ValueError(
                f"{file.name} must contain exactly one dataset. "
                f"Found: {datasets}"
            )

        if str(datasets[0])[:20] != str(dataset_name[0])[:20]:
            raise ValueError(
                f"Dataset name mismatch in {file.name}. "
                f"Filename identifies '{dataset_name}', "
                f"but CSV contains '{datasets[0]}'."
            )

        dataframes.append(df)

        print(f"Loaded: {file.name} ({len(df)} rows)", flush=True)

    return dataframes


def check_duplicates(df, keys, name):
    """
    Check for duplicate observations using the specified keys.
    """

    duplicated = df.duplicated(subset=keys, keep=False)

    if duplicated.any():

        duplicated_rows = df.loc[duplicated, keys]

        raise ValueError(
            f"Duplicate observations found in {name}.\n"
            f"Keys: {keys}\n"
            f"Examples:\n{duplicated_rows.head(10)}"
        )


# ============================================================
# 3. FIND PARTIAL FILES
# ============================================================

config_files = sorted(
    PARTIAL_DIR.glob("config_*.csv")
)

metrics_files = sorted(
    PARTIAL_DIR.glob("metrics_*.csv")
)

check_files(config_files, metrics_files)


# ============================================================
# 4. AGGREGATE CONFIGURATIONS
# ============================================================

print("\nAggregating configurations...", flush=True)

config_dataframes = read_partial_files(
    files=config_files,
    prefix="config_",
    required_columns=[
        "dataset",
        "experiment",
        "fold",
        "configuration_ncv",
        "configuration_oob"
    ]
)

all_config = pd.concat(
    config_dataframes,
    ignore_index=True,
    sort=False
)

# Check uniqueness
config_keys = [
    "dataset",
    "experiment",
    "fold",
    "configuration_ncv",
    "configuration_oob"
]

check_duplicates(
    df=all_config,
    keys=config_keys,
    name="all_configurations"
)

# Sort results
all_config = all_config.sort_values(
    ["dataset", "experiment", "fold"]
).reset_index(drop=True)

# Save
all_config.to_csv(
    CONFIG_OUTPUT,
    index=False
)

print(f"Saved: {CONFIG_OUTPUT}", flush=True)
print(f"Total configuration rows: {len(all_config)}", flush=True)


# ============================================================
# 5. AGGREGATE METRICS
# ============================================================

print("\nAggregating metrics...", flush=True)

metrics_dataframes = read_partial_files(
    files=metrics_files,
    prefix="metrics_",
    required_columns=[
        "dataset",
        "experiment"
    ]
)

all_metrics = pd.concat(
    metrics_dataframes,
    ignore_index=True,
    sort=False
)

# Check uniqueness
metrics_keys = [
    "dataset",
    "experiment"
]

check_duplicates(
    df=all_metrics,
    keys=metrics_keys,
    name="all_metrics"
)

# Sort results
all_metrics = all_metrics.sort_values(
    ["dataset", "experiment"]
).reset_index(drop=True)

# Save
all_metrics.to_csv(
    METRICS_OUTPUT,
    index=False
)

print(f"Saved: {METRICS_OUTPUT}", flush=True)
print(f"Total metric rows: {len(all_metrics)}", flush=True)


# ============================================================
# 6. SUMMARY
# ============================================================

print("\n" + "=" * 55, flush=True)
print("AGGREGATION COMPLETED SUCCESSFULLY", flush=True)
print("=" * 55, flush=True)

print(f"Number of datasets: {all_metrics['dataset'].nunique()}", flush=True)
print(f"Configuration rows: {len(all_config)}", flush=True)
print(f"Metric rows: {len(all_metrics)}", flush=True)

print(f"\nOutput files:", flush=True)
print(f"- {CONFIG_OUTPUT}", flush=True)
print(f"- {METRICS_OUTPUT}", flush=True)

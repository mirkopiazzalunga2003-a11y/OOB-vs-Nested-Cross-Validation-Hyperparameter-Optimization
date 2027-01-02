
#pip  install ucimlrepo
import pandas as pd
from ucimlrepo import fetch_ucirepo

from pathlib import Path
datasets = {
    "Cervical_Cancer_Behavior_Risk": 537,  # https://archive.ics.uci.edu/dataset/537/cervical+cancer+behavior+risk
    "Fertility": 244,                      # https://archive.ics.uci.edu/dataset/244/fertility
    "Breast_Cancer_Coimbra": 451,          # https://archive.ics.uci.edu/dataset/451/breast+cancer+coimbra
    "DARWIN": 732,                         # https://archive.ics.uci.edu/dataset/732/darwin
    "Acute_Inflammations": 184             # https://archive.ics.uci.edu/dataset/184/acute+inflammations
}

target_mappings = {
    "Cervical_Cancer_Behavior_Risk": {0: 0, 1: 1},
    "Fertility": {"N": 0, "O": 1},
    "Breast_Cancer_Coimbra": {1: 0, 2: 1},
    "DARWIN": {"H": 0, "P": 1}
}

output_dir = Path("data/uci")
output_dir.mkdir(parents=True, exist_ok=True)

for name, dataset_id in datasets.items():
    dataset = fetch_ucirepo(id=dataset_id)

    X = dataset.data.features.copy().reset_index(drop=True)
    y = dataset.data.targets.copy().reset_index(drop=True)

    if name == "DARWIN":
        X = X.drop(columns=[
            col for col in X.columns
            if col.strip().lower() == "id"
        ])

    if name == "Acute_Inflammations":
        X = X.replace({
            "yes": 1,
            "no": 0,
            "True": 1,
            "False": 0,
            True: 1,
            False: 0
        })

        target = "bladder-inflammation"
        y = y[[target]].copy()
        y[target] = y[target].map({"yes": 1, "no": 0})

    else:
        if y.shape[1] != 1:
            raise ValueError(f"{name}: expected one target, found {y.shape[1]}")

        target = y.columns[0]
        y[target] = y[target].map(target_mappings[name])

    if y.isna().any().any():
        raise ValueError(f"{name}: missing or unmapped target values")

    df = pd.concat([X, y], axis=1)
    df = df.replace(r"^\s*\?\s*$", pd.NA, regex=True)

    output_path = output_dir / f"{name}.csv"
    df.to_csv(output_path, index=False)

    print(
        f"{name}: n={df.shape[0]}, "
        f"p={X.shape[1]}, "
        f"missing={df.isna().sum().sum()}, "
        f"target={target}, "
        f"classes={sorted(df.iloc[:, -1].unique())}"
    )
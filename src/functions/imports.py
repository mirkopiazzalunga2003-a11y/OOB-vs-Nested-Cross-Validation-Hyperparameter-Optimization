# CHECK AND INSTALL LIBRARIES

import importlib.util
import subprocess
from datetime import datetime
import sys

libraries = {
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "codecarbon": "codecarbon",
    "cpuinfo": "py-cpuinfo",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn"
}

for library, package in libraries.items():

    if importlib.util.find_spec(library) is None:
        print(f"Installing {package}...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", package
        ])

# GENERAL LIBRARIES
import time
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path

# STATS FOR DATA ANALYSIS
from scipy.stats import linregress
from scipy.stats import t

# MACHINE LEARNING

from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    ShuffleSplit,
    StratifiedKFold,
    GridSearchCV,
    ParameterGrid,
    train_test_split
)

from sklearn.metrics import (matthews_corrcoef,confusion_matrix)
from sklearn.ensemble import RandomForestClassifier

# CPU INFORMATION

import cpuinfo

print("CPU model:", cpuinfo.get_cpu_info().get("brand_raw"))

# ENERGY CONSUMPTION

import os
import pathlib

# Add PowerShell to PATH

powershell_path = (
    pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows"))
    / "System32"
    / "WindowsPowerShell"
    / "v1.0"
    / "powershell.exe"
)

if powershell_path.exists():
    os.environ["PATH"] = (
        str(powershell_path.parent)
        + os.pathsep
        + os.environ.get("PATH", "")
    )

print("PowerShell found:", powershell_path.exists())

# CodeCarbon configuration
from codecarbon import EmissionsTracker

import logging
logging.getLogger("codecarbon").setLevel(logging.CRITICAL)

print("All libraries successfully imported")
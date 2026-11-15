# CHECK AND INSTALL LIBRARIES

import importlib.util
import subprocess
import sys

libraries = {
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "codecarbon": "codecarbon"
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

from sklearn.metrics import matthews_corrcoef

from sklearn.ensemble import RandomForestClassifier

# ENERGY CONSUMPTION
import os        
import pathlib   

powershell_path = (
    pathlib.Path(                                       
        os.environ.get("SystemRoot", r"C:\Windows"))     
    / "System32"
    / "WindowsPowerShell"
    / "v1.0"
    / "powershell.exe"
)

os.environ["PATH"] = (               
    str(powershell_path.parent)
    + os.pathsep
    + os.environ.get("PATH", "")
)

print("PowerShell found:", powershell_path.exists())

from codecarbon import EmissionsTracker

# only CRITICAL 

import logging
logging.getLogger("codecarbon").setLevel(logging.CRITICAL)

# MY FUNCTIONS 
from src.functions.metrics import my_metrics
from src.functions.optimization_functions import nested_optimization
from src.functions.optimization_functions import oob_optimization

print("All libraries successfully imported")
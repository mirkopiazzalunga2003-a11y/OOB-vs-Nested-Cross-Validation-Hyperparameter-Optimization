# PYTHON CODE RELATED TO THE FILE "paralel_sbatch.sh"

# CHECK AND INSTALL LIBRARIES

import importlib.util
import subprocess
from datetime import datetime
import sys
import argparse # library for add different dataset for the sbatch workplace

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

# CPU INFORMATION

import cpuinfo

print("CPU model:", cpuinfo.get_cpu_info().get("brand_raw"), flush=True)

# ENERGY CONSUMPTION

import os
import pathlib
from pathlib import Path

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

print("PowerShell found:", powershell_path.exists(), flush=True)

# CodeCarbon configuration
from codecarbon import EmissionsTracker

import logging
logging.getLogger("codecarbon").setLevel(logging.CRITICAL)

print("All libraries successfully imported", flush=True)

# ----------------- add functions, metrics, optimizations ---------------------------
# --- metrics ---

def my_metrics(y_true, y_pred, y_score): 

    # ci sarebbero casi limiti da introdurre quando ho denominatori pari a 0

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_score = np.asarray(y_score).ravel()

    # definisco valori confusion metrix 
    TP = np.sum((y_true == 1) & (y_pred ==1))
    TN = np.sum((y_true == 0) & (y_pred ==0))
    FP = np.sum((y_true == 0) & (y_pred ==1))
    FN = np.sum((y_true == 1) & (y_pred ==0))
    n = len(y_true)

    # accuracy 
    # percentuale di valori classificati correttamente rispetto totale 
    acc = (TP + TN) / n

    # sensitivity 
    # percentuale valori positivi predetti correttamente rispetto valori realmente positivi
    sens = TP / (TP + FN)

    # specifity 
    # percentuale valori negativi predetti correttamente rispetto valori realmente negativi
    spec = TN / (TN + FP)

    # precision 
    # percentuale valori positivi predetti correttamente rispetto tutti valori valori predetti positivi 
    prec = TP / (TP + FP)

    # npv 
    # percentuale valori negativi predetti correttamente rispetto tutti valori valori predetti negativi
    npv = TN / (TN + FN)

    # F1 score 
    # sintesi di precision e sensitivity attraverso media armonica per penalizzare valori bassi di almeno uno dei due
    F1 = 2 * (sens * prec) / (sens + prec)

    # mcc
    # misura aggregata di valori confusion metrics, valori vicino a 1 definiscono classificazione migliore 
    MCC = (TP*TN - FP*FN) / np.sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN))

    # Cohen's kappa 
    p_e = ((TP+FN)*(TP+FP) + (TN+FN)*(TN+FP)) / n**2
    if p_e == 1 : 
        k = np.nan
    else : 
        k = (acc - p_e) / (1 - p_e)
    

    # auc è l'area sotto la roc curve 

    # riordino valori score 
    index = np.argsort(y_score)[::-1]
    y_score_sorted = y_score[index]
    y_true_sorted = y_true[index]

    soglie = np.unique(y_score_sorted) # oppure soglie fisse np.linspace(0.01,0.99,10)

    tpr = []
    fpr = []
    precision =[]
    for t in soglie: 
        y_pred_soglia = []

        # costruisco valori di y previsti in base a diverse soglie
        for i in range(len(y_true)): 
            if y_score_sorted[i] >= t: 
                y_pred_soglia.append(1) 
            else: 
                y_pred_soglia.append(0)
        y_pred_soglia = np.array(y_pred_soglia) 

        # calcolo confusion matrix per ogni soglia
        tp = np.sum((y_true_sorted == 1) & (y_pred_soglia ==1)) 
        fp = np.sum((y_true_sorted == 0) & (y_pred_soglia ==1))
        tn = np.sum((y_true_sorted == 0) & (y_pred_soglia ==0))
        fn = np.sum((y_true_sorted == 1) & (y_pred_soglia ==0))
        tpr.append(tp / (tp + fn))
        fpr.append(fp / (fp + tn))
        if tp + fp == 0: 
            precision.append(0)
        else:
            precision.append(tp / (tp + fp))

    # aggiungo valori agli estremi
    fpr = np.r_[0, fpr, 1]
    tpr = np.r_[0, tpr, 1]
    precision = np.r_[0, precision, 1]
    recall = tpr.copy()

    # ordino valori di fpr e tpr 
    index = np.argsort(fpr)
    fpr = np.array(fpr)[index]
    tpr = np.array(tpr)[index]

    ROC_AUC = 0
    for i in range(len(fpr)-1): 
        ROC_AUC += (tpr[i] + tpr[i+1])*(fpr[i+1]-fpr[i]) / 2 
    # oppure ROC_AUC = np.trapezoid(tpr, x=fpr)

    # riordino valori per tpr
    index = np.argsort(recall)
    precision = np.array(precision)[index]
    recall = np.array(recall)[index]
    
    PR_AUC = 0
    for i in range(len(recall)-1):  
        PR_AUC += (precision[i] + precision[i+1])*(recall[i+1]-recall[i]) / 2 

    r= 10
    ret = {
        "accuracy":np.round(acc,r), 
        "sensitivity":np.round(sens,r),
        "specifity":np.round(spec,r),
        "precision":np.round(prec,r),
        "npv":np.round(npv,r),
        "F1 score":np.round(F1,r),
        "MCC":np.round(MCC,r),
        "Cohen's kappa":np.round(k,r),
        "ROC AUC":np.round(ROC_AUC,r),
        "PR AUC":np.round(PR_AUC,r) 
       }
       
    return(ret)

# --- optimization ---
def nested_optimization(
    X_train,
    y_train,
    param_grid,
    loss_function = matthews_corrcoef,
    seed = 11,
    k_fold = 5
    ): 

    # considero Kfold
    cv = KFold(n_splits = k_fold,shuffle=True,random_state = 11)

    # tutti i valori di configurazioni possibili
    configurations = list(ParameterGrid(param_grid))

    results = []
    for i,params in enumerate(configurations): 

        fold_errors = []
        
        start_time = time.time()

        for train_index, val_index in cv.split(X_train): 
            
            X_inner_train,y_inner_train = X_train.iloc[train_index,],y_train.iloc[train_index,]
            X_inner_test, y_inner_test = X_train.iloc[val_index,],y_train.iloc[val_index,]

            model = RandomForestClassifier(**params,  # passa coppie chiave-valore come argomenti della funzione
                random_state = seed,
                n_jobs = 4)

            model.fit(X_inner_train,y_inner_train)

            predictions = model.predict(X_inner_test)

            error = loss_function(y_inner_test,predictions)

            fold_errors.append(error)
        
        mean_error = np.mean(fold_errors)

        training_time = time.time() - start_time 
        
        results.append({
            "configuration":i,
            **params,
            "mean_training_mcc":mean_error,
            "time":training_time
            #,"fold_errors":fold_errors,
        })

    # Tabella dei risultati
    results_df = pd.DataFrame(results)

    # Ordinamento per errore medio
    results_df = results_df.sort_values(by = "mean_training_mcc", ascending=False # ascending = F perchè mcc deve essere massimizzato
    ).reset_index(drop=True)
    
    return(results_df)


def oob_optimization(
    X_train,
    y_train,
    param_grid,
    loss_function = matthews_corrcoef,
    seed = 11,
    ): 
    configurations = list(ParameterGrid(param_grid))
    
    results_oob = []

    for i,params in enumerate(configurations):  
        start_time = time.time()

        model = RandomForestClassifier(
            **params,
            bootstrap = True,
            oob_score = True,
            random_state = seed, 
            n_jobs = 4
        )
        model.fit(X_train,y_train)

        # OOB probabilities per ogni osservazione, proporzioni di voti OOB
        oob_probabilities = model.oob_decision_function_

        # verifica che i valori siano numeri finiti, ci potrebbero essere osservazioni che non siano OOB
        valid = (np.isfinite(oob_probabilities).all(axis=1)
                & (oob_probabilities.sum(axis=1) > 0)) # quando non ho nessuna predizione per un osservazione ottengo oob_probabilities pari a 0 per entrambe le classi

        # seleziono solo righe valide ricovertendo gli indici probab in classi 0,1
        oob_predictions = model.classes_[oob_probabilities[valid].argmax(axis=1)]

        # calcolo loss function solo su valori y_train che sono validi
        oob_error = loss_function(y_train.iloc[np.flatnonzero(valid)],oob_predictions)

        # percentuale di osservazioni valide
        n_valid = valid.sum() / len(X_train)

        training_time = time.time() - start_time 

        results_oob.append({
            "configuration":i,
            **params,
            "oob_training_mcc": oob_error, 
            "time": training_time,
            "n_valid_oob": n_valid*100
        })

    # DataFrame
    results_oob_df = pd.DataFrame(results_oob)

    # Ordinamento
    results_oob_df = results_oob_df.sort_values(
        by="oob_training_mcc", ascending=False).reset_index(drop=True)

    return(results_oob_df)

# ------------------ Define directory ---------------------------
parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    type=str,
    required=True,
    help="Name of the dataset stored in the data directory"
)

args = parser.parse_args()

# Principal project directory 
PROJECT_DIR = Path(__file__).resolve().parent.parent

# dataset directory 
DATA_DIR = PROJECT_DIR / "data"

# results directory 
RESULTS_DIR = PROJECT_DIR / "results"

# directory 
NCV_DIR = RESULTS_DIR / "ncv"
OOB_DIR = RESULTS_DIR / "oob"

# create folds if do not exist
NCV_DIR.mkdir(parents=True, exist_ok=True)
OOB_DIR.mkdir(parents=True, exist_ok=True)

# dataset# Dataset
DATA_FILE = DATA_DIR / args.dataset

if not DATA_FILE.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

df = pd.read_csv(DATA_FILE)

# save the first 3 letters as a referal for the results
dataset_name = DATA_FILE.stem[:20].lower()

# ----------------- run the experiment --------------------------

# when you add or remove parameters you should also modified the fitting model 

param_grid = {
    "n_estimators": list(range(100,1501,200)),
    "max_depth": [None],            # default parameter
    "min_samples_leaf": [1]         # default parameter
}
# others iperparameters to consider: 
# replace, sample.fraction, mtry, respect.unordered.factors , min.nod.size 

# Consider the last column as the target
target_name = df.columns[-1]
cols = list(df.columns)
seed = 11

multiple_ncv_results = {}
multiple_oob_results = {}

multiple_ncv_metrics = {}
multiple_oob_metrics = {}

# Parameters 
n_stime = 100
k = 5

for i in range(n_stime):
    print("="*50, flush=True)
    print(f"Experiment: {i}/{n_stime}", flush=True)

    # Shuffle the rows
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Columns
    random.shuffle(cols)
    df = df[cols]

    # Separate X and y
    y = df[target_name]
    X = df.drop(columns=[target_name])

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=seed)

    # initialize CodeCarbon tracker for Nested CV
    tracker_ncv = EmissionsTracker(
        tracking_mode="process",  
        measure_power_secs=1,     
        log_level= "CRITICAL",    
        save_to_file=False,
        allow_multiple_runs=True
    )
    tracker_ncv.start()

    # Run the experiment for NCV
    multiple_ncv_results[i] = nested_optimization(X_train,y_train,param_grid, loss_function = matthews_corrcoef,
        seed = 11,k_fold = k)

    # save CodeCarbon data
    tracker_ncv.stop()
    emission_data_ncv = tracker_ncv.final_emissions_data
    print("CV completed", flush=True)

    # initialize CodeCarbon tracker for OOB
    tracker_oob = EmissionsTracker(
        tracking_mode="process",  
        measure_power_secs=1,     
        log_level= "CRITICAL",    
        save_to_file=False,
        allow_multiple_runs=True
    )
    tracker_oob.start()

    # Run the experiment for oob
    multiple_oob_results[i] = oob_optimization(X_train,y_train,param_grid, loss_function = matthews_corrcoef,
    seed = 11)

    # save CodeCarbon data
    tracker_oob.stop()
    emission_data_oob = tracker_oob.final_emissions_data
    print("OOB completed", flush=True)

    # Calculate the metrics
    print("Calculating metrics", flush=True)
    model_ncv = RandomForestClassifier(
    max_depth = multiple_ncv_results[i].loc[0,"max_depth"],
    min_samples_leaf = multiple_ncv_results[i].loc[0,"min_samples_leaf"],
    n_estimators = multiple_ncv_results[i].loc[0,"n_estimators"],
    random_state = seed
    )
    model_oob = RandomForestClassifier(
        max_depth = multiple_oob_results[i].loc[0,"max_depth"],
        min_samples_leaf = multiple_oob_results[i].loc[0,"min_samples_leaf"],
        n_estimators = multiple_oob_results[i].loc[0,"n_estimators"],
        random_state = seed
    )

    model_ncv.fit(X_train,y_train)
    model_oob.fit(X_train,y_train)

    y_pred_ncv = model_ncv.predict(X_test)
    y_pred_oob = model_oob.predict(X_test)

    y_score_ncv = model_ncv.predict_proba(X_test)[:,1]
    y_score_oob = model_oob.predict_proba(X_test)[:,1]

    multiple_ncv_metrics[i] = my_metrics(y_test, y_pred_ncv, y_score_ncv)
    multiple_oob_metrics[i] = my_metrics(y_test, y_pred_oob, y_score_oob)

    # add emission data
    r=10
    multiple_ncv_metrics[i]["energy_wh"] = np.round(emission_data_ncv.energy_consumed * 1000, r)
    multiple_ncv_metrics[i]["emissions_g_co2eq"] = np.round(emission_data_ncv.emissions * 1000, r)
    multiple_ncv_metrics[i]["duration_s"] = np.round(emission_data_ncv.duration, r)

    multiple_oob_metrics[i]["energy_wh"] = np.round(emission_data_oob.energy_consumed * 1000, r)
    multiple_oob_metrics[i]["emissions_g_co2eq"] = np.round(emission_data_oob.emissions * 1000, r)
    multiple_oob_metrics[i]["duration_s"] = np.round(emission_data_oob.duration, r)

# ------------------- save the results ----------------------

# Convert dictionaries of DataFrames into DataFrames
ncv_all_config = pd.concat(multiple_ncv_results,names=["index"]).reset_index(level="index")
oob_all_config = pd.concat(multiple_oob_results,names=["index"]).reset_index(level="index")

# Convert dictionaries of dictionaries into DataFrames
ncv_all_metrics = pd.DataFrame.from_dict(multiple_ncv_metrics,orient="index")
oob_all_metrics = pd.DataFrame.from_dict(multiple_oob_metrics,orient="index")

# Save the data based on dataset name
ncv_all_metrics.to_csv(
    NCV_DIR / f"ncv_metrics_dataset_{dataset_name}.csv",
    index=False
)
ncv_all_config.to_csv(
    NCV_DIR / f"ncv_configuration_dataset_{dataset_name}.csv",
    index=False
)
oob_all_metrics.to_csv(
    OOB_DIR / f"oob_metrics_dataset_{dataset_name}.csv",
    index=False
)

oob_all_config.to_csv(
    OOB_DIR / f"oob_configuration_dataset_{dataset_name}.csv",
    index=False
)
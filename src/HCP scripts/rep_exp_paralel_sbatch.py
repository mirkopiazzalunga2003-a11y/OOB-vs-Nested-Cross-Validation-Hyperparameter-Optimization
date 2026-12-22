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
    k_fold = 5,
    top_n = None  
    ): 

    # considero Kfold
    cv = KFold(n_splits = k_fold,shuffle=True,random_state = 11)

    # tutti i valori di configurazioni possibili
    configurations = list(ParameterGrid(param_grid))

    results = []
    for i,params in enumerate(configurations): 

        fold_errors = []
        
        #start_time = time.time()

        for train_index, val_index in cv.split(X_train): 
            
            X_inner_train,y_inner_train = X_train.iloc[train_index,],y_train.iloc[train_index,]
            X_inner_test, y_inner_test = X_train.iloc[val_index,],y_train.iloc[val_index,]

            model = RandomForestClassifier(**params,  # passa coppie chiave-valore come argomenti della funzione
                random_state = seed,
                n_jobs = 1)

            model.fit(X_inner_train,y_inner_train)

            predictions = model.predict(X_inner_test)

            error = loss_function(y_inner_test,predictions)

            fold_errors.append(error)
        
        mean_error = np.mean(fold_errors)

        #training_time = time.time() - start_time 
        
        results.append({
            "configuration":i,
            **params,
            "mean_training_mcc":mean_error
            #,"time":training_time
            #,"fold_errors":fold_errors,
        })

    # Tabella dei risultati
    results_ncv_df = pd.DataFrame(results)

    # Ordinamento per errore medio
    results_ncv_df = results_ncv_df.sort_values(by = "mean_training_mcc", ascending=False # ascending = F perchè mcc deve essere massimizzato
    ).reset_index(drop=True)

    # Keep only the first n configurations
    if top_n is not None:
        results_ncv_df = results_ncv_df.head(top_n)
    
    return(results_ncv_df)


def oob_optimization(
    X_train,
    y_train,
    param_grid,
    loss_function = matthews_corrcoef,
    seed = 11,
    top_n = None
    ): 
    configurations = list(ParameterGrid(param_grid))
    
    results_oob = []

    for i,params in enumerate(configurations):  
        #start_time = time.time()

        model = RandomForestClassifier(
            **params,
            bootstrap = True,
            oob_score = True,
            random_state = seed, 
            n_jobs = 1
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

        #training_time = time.time() - start_time 

        results_oob.append({
            "configuration":i,
            **params,
            "oob_training_mcc": oob_error, 
            "n_valid_oob": n_valid*100
            #,"time": training_time,
        })

    # DataFrame
    results_oob_df = pd.DataFrame(results_oob)

    # Ordinamento
    results_oob_df = results_oob_df.sort_values(
        by="oob_training_mcc", ascending=False).reset_index(drop=True)
    
    # Keep only the first n configurations
    if top_n is not None:
        results_oob_df = results_oob_df.head(top_n)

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

# dataset# Dataset
DATA_FILE = DATA_DIR / args.dataset

if not DATA_FILE.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

# replace dataset names
dataset_names = {
    "10_7717_peerj_5665_dataYM2018_neuroblastoma_V2.csv":
        "neuroblastoma_2018",

    "dataset_Belgrade2021_pediatric_brain_tumor_plos_one_0259095_cleaned_V2.csv":
        "pediatric_brain_tumors_Belgrade2021",

    "dataset_Taipei2018_colorectal_cancer_EHRs_plos_one_0200893_final_cleaned.csv":
        "colorectal_cancer_Taipei2018",

    "journal.pone.0148699_S1_Text_Sepsis_SIRS_EDITED.csv":
        "sepsis_SIRS_2015",

    "journal.pone.0158570_S2File_depression_heart_failure.csv":
        "depression_heart_failure_2016",

    "journal.pone.0175818_S1Dataset_Spain_cardiac_arrest_EDITED_V2.csv":
        "cardiac_arrest_Spain2017",

    "Munich2019_dataset_plos_one_0221502_glioblastoma_dataset.csv":
        "glioblastoma_Munich2019",

    "sepsis_MIMIC_IV_github-com-yuyinglu2000-Sepsis-Mortality_data_after_cleaning_V2.csv":
        "sepsis_mortality_MIMICIV",

    "Takashi2019_diabetes_type1_dataset_preprocessed.csv":
        "diabetes_type_one_2019",

    "Utrecht2019_dataset_plos_one_0222717_s001.csv":
        "dataset_Utrecht2019"
}

# ----------------- run the experiment --------------------------
target_name = df.columns[-1]
cols = list(df.columns)
seed = 11

# Shuffle the dataset rows, retrain the models n times, and observe the changes
param_grid = {
    "n_estimators": [50,100,200,300,400,500,750,1000,1500],
    "max_features": ["sqrt"],
    "max_samples": [None],
    "max_depth": [None],
    # Fixed hyperparameters
    "min_samples_leaf": [1],
    "min_samples_split": [2],
    "max_leaf_nodes": [None],
    "ccp_alpha": [0.0],
    "criterion": ["gini"]
}
# Consider the last column as the target

# n_estimators = [50,100,200,300,400,500,750,1000,1500]
# max_features = ["sqrt", "log2", 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
# max_samples = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, None]
# max_depth = [2, 3, 4, 5, 7, 10, 15, 20, 30,  None]
# min_samples_leaf = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50]
'''
# multivar configuration 
param_grid = {
    "n_estimators": [100, 200, 400],
    "max_features": ["sqrt", 0.5, 1.0],
    "max_samples": [0.5, 0.75, 1.0],
    "max_depth": [3, 10, None],
    # Fixed hyperparameters
    "min_samples_leaf": [1],
    "min_samples_split": [2],
    "max_leaf_nodes": [None],
    "ccp_alpha": [0.0],
    "criterion": ["gini"]
}
'''

# integer parameter
int_params = [
    "max_depth",
    "min_samples_leaf",
    "min_samples_split",
    "max_leaf_nodes",
    "n_estimators"
]

multiple_ncv_results = {}
multiple_oob_results = {}

multiple_ncv_metrics = {}
multiple_oob_metrics = {}

# Parameters 
n_stime = 50

# nested k fold 
inner_k = 10
outer_k = 10

# top 10 configurations
top_n = None

# df multiple ncv_results have top_n * outer_k * n_stime rows

# outer cv for out-of-sample performances
outer_cv = KFold(n_splits = outer_k,shuffle = False) 


for i in range(n_stime):
    print("="*50, flush=True)
    print(f"Experiment: {i+1}/{n_stime}", flush=True)

    # Shuffle the rows
    df = df.sample(frac=1, random_state=i+1).reset_index(drop=True)

    # Columns
    random.shuffle(cols)
    df = df[cols]

    # Separate X and y
    y = df[target_name]
    X = df.drop(columns=[target_name])

    # initialize values for metrics
    y_test = []   # it's the same for each
    y_pred_ncv = []
    y_score_ncv = []
    y_pred_oob = []
    y_score_oob = []

    multiple_ncv_results[i] = {}
    multiple_oob_results[i] = {}

    outer_splits = list(outer_cv.split(X, y))

    # ------------- NESTED CROSS VALIDATION -----------------
    # initialize CodeCarbon tracker for Nested CV
    tracker_ncv = EmissionsTracker(
        tracking_mode="process",  
        measure_power_secs=1,     
        log_level= "CRITICAL",    
        save_to_file=False,
        allow_multiple_runs=True
    )
    tracker_ncv.start()

    for k, (train_index, val_index) in enumerate(outer_splits):

        print(f"    Fold: {k+1}/{outer_k} of NCV", flush=True)

        # split training and test data using the method object
        X_inner_train, y_inner_train = X.iloc[train_index], y.iloc[train_index]
        X_outer_test, y_outer_test = X.iloc[val_index], y.iloc[val_index]

        # inner training inside the nested optimization
        fold_results = nested_optimization(X_inner_train,y_inner_train,param_grid, loss_function = matthews_corrcoef,
            seed = seed,k_fold = inner_k, top_n = top_n)
        
        multiple_ncv_results[i][k] = fold_results

        # Retrieve the best configuration for the current experiment and fold
        best_params = multiple_ncv_results[i][k].iloc[0]

        # Replace NaN values with None
        best_params = best_params.where(pd.notna(best_params), None)

        # convert values in int 
        for param in int_params:
            if best_params[param] is not None:
                best_params[param] = int(best_params[param])

        # Initialize the model using the best hyperparameters
        model_ncv = RandomForestClassifier(
            max_features=best_params["max_features"],
            min_samples_leaf=best_params["min_samples_leaf"],
            min_samples_split=best_params["min_samples_split"],
            max_depth=best_params["max_depth"],
            max_samples=best_params["max_samples"],
            criterion=best_params["criterion"],
            max_leaf_nodes=best_params["max_leaf_nodes"],
            ccp_alpha=best_params["ccp_alpha"],
            n_estimators=best_params["n_estimators"],
            random_state=seed,
            n_jobs=4
        )

        # Fit the model on the entire outer training set
        model_ncv.fit(X_inner_train, y_inner_train)
        
        # Save the results
        y_pred_ncv.append(model_ncv.predict(X_outer_test))
        y_score_ncv.append(model_ncv.predict_proba(X_outer_test)[:,1])
        y_test.append(y_outer_test)

    tracker_ncv.stop()
    emission_data_ncv = tracker_ncv.final_emissions_data

    # concatenate values into a single array
    y_test = np.concatenate(y_test)
    y_pred_ncv = np.concatenate(y_pred_ncv)
    y_score_ncv = np.concatenate(y_score_ncv)

    # --------------- OOB OPTIMIZATION ---------------------
    # initialize CodeCarbon tracker for OOB
    tracker_oob = EmissionsTracker(
        tracking_mode="process",  
        measure_power_secs=1,     
        log_level= "CRITICAL",    
        save_to_file=False,
        allow_multiple_runs=True
    )
    tracker_oob.start()

    print("   ","="*20, flush=True)
    for k, (train_index, val_index) in enumerate(outer_splits):
        
        print(f"    Fold: {k+1}/{outer_k} of OOB", flush=True)

        # split training and test data using the method object
        X_inner_train, y_inner_train = X.iloc[train_index], y.iloc[train_index]
        X_outer_test, y_outer_test = X.iloc[val_index], y.iloc[val_index]

        # inner training inside the nested optimization
        fold_results = oob_optimization(X_inner_train,y_inner_train,param_grid, loss_function = matthews_corrcoef,
        seed = seed, top_n = top_n)

        multiple_oob_results[i][k] = fold_results

        # Retrieve the best configuration for the current experiment and fold
        best_params = multiple_oob_results[i][k].iloc[0]

        # Replace NaN values with None
        best_params = best_params.where(pd.notna(best_params), None)

        # convert values in int 
        for param in int_params:
            if best_params[param] is not None:
                best_params[param] = int(best_params[param])

        # sulla config migliore devo andare a calcolare valori di outpu e salvarli 
        model_oob = RandomForestClassifier(
            max_features=best_params["max_features"],
            min_samples_leaf=best_params["min_samples_leaf"],
            min_samples_split=best_params["min_samples_split"],
            max_depth=best_params["max_depth"],
            max_samples=best_params["max_samples"],
            criterion=best_params["criterion"],
            max_leaf_nodes=best_params["max_leaf_nodes"],
            ccp_alpha=best_params["ccp_alpha"],
            n_estimators=best_params["n_estimators"],
            random_state=seed,
            n_jobs=4
        )
        model_oob.fit(X_inner_train,y_inner_train)
        
        # salvo metriche e le utilizzo per calcolare errore su outer cv
        y_pred_oob.append(model_oob.predict(X_outer_test))
        y_score_oob.append(model_oob.predict_proba(X_outer_test)[:,1])

    tracker_oob.stop()
    emission_data_oob = tracker_oob.final_emissions_data

    # concatenate values into a single array
    y_pred_oob = np.concatenate(y_pred_oob)
    y_score_oob = np.concatenate(y_score_oob)

    # --------------- METRICS ----------------------
    print("   ","="*20, flush=True)
    print("    Calculating metrics", flush=True)
    # metrics out of for cycle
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

# ---------------- save the results --------------------
# ------------------- CONFIGURATIONS -------------------

def prepare_configurations(results, method, dataset):

    rows = []

    # Collect results for every experiment and fold
    for experiment, folds in results.items():

        for fold, df in folds.items():

            temp = df.copy()

            temp["dataset"] = dataset
            temp["experiment"] = experiment
            temp["fold"] = fold

            rows.append(temp)

    all_results = pd.concat(rows, ignore_index=True)

    # Identify hyperparameters with more than one level
    hyperparameters = [
        col for col in param_grid.keys()
        if col in all_results.columns
        and all_results[col].nunique(dropna=False) > 1
    ]

    # Identify optimization metric
    metric = (
        "mean_training_mcc"
        if method == "ncv"
        else "oob_training_mcc"
    )

    # Keep only relevant columns
    columns = [
        "dataset",
        "experiment",
        "fold",
        "configuration",
        metric
    ] + hyperparameters

    all_results = all_results[columns].copy()

    # Preserve configuration index for matching
    all_results["_configuration_position"] = (
        all_results["configuration"]
    )

    # Rename configuration, metric and hyperparameters
    rename_columns = {
        "configuration": f"configuration_{method}",
        metric: f"{metric}_{method}"
    }

    rename_columns.update({
        col: f"{col}_{method}"
        for col in hyperparameters
    })

    all_results = all_results.rename(
        columns=rename_columns
    )

    return all_results


# Prepare NCV and OOB configurations

ncv_all_config = prepare_configurations(
    multiple_ncv_results,
    method="ncv",
    dataset=args.dataset
)

oob_all_config = prepare_configurations(
    multiple_oob_results,
    method="oob",
    dataset=args.dataset
)


# Merge NCV and OOB configurations

all_config = pd.merge(
    ncv_all_config,
    oob_all_config,
    on=[
        "dataset",
        "experiment",
        "fold",
        "_configuration_position"
    ],
    how="outer",
    validate="one_to_one"
)

# Remove temporary matching index

all_config = all_config.drop(
    columns="_configuration_position"
)

# Sort results
all_config = all_config.sort_values(
    ["experiment", "fold"]
).reset_index(drop=True)


# ------------------- METRICS -------------------

# Create NCV metrics dataframe

ncv_all_metrics = pd.DataFrame.from_dict(
    multiple_ncv_metrics,
    orient="index"
).reset_index(names="experiment")

# Create OOB metrics dataframe
oob_all_metrics = pd.DataFrame.from_dict(
    multiple_oob_metrics,
    orient="index"
).reset_index(names="experiment")

# Add dataset identifier
ncv_all_metrics["dataset"] = args.dataset
oob_all_metrics["dataset"] = args.dataset


# Rename metric columns

ncv_all_metrics = ncv_all_metrics.rename(
    columns={
        col: f"{col}_ncv"
        for col in ncv_all_metrics.columns
        if col not in ["dataset", "experiment"]
    }
)

oob_all_metrics = oob_all_metrics.rename(
    columns={
        col: f"{col}_oob"
        for col in oob_all_metrics.columns
        if col not in ["dataset", "experiment"]
    }
)


# Merge NCV and OOB metrics

all_metrics = pd.merge(
    ncv_all_metrics,
    oob_all_metrics,
    on=["dataset", "experiment"],
    how="outer",
    validate="one_to_one"
)

# Sort results
all_metrics = all_metrics[
    ["dataset"] + [
        col for col in all_metrics.columns if col != "dataset"
    ]
]
all_metrics = all_metrics.sort_values(
    ["experiment"]
).reset_index(drop=True)

# Rename dataset identifiers in a DataFrame
all_metrics["full_name_dataset"] = all_metrics["dataset"]
all_metrics["dataset"] = all_metrics["dataset"].replace(dataset_names)

all_config["full_name_dataset"] = all_config["dataset"]
all_config["dataset"] = all_config["dataset"].replace(dataset_names)

# ------------------- SAVE TEMPORARY RESULTS -------------------

# save the first 3 letters as a referal for the results
dataset_name = DATA_FILE.stem[:20].lower()

TEMP_DIR = RESULTS_DIR / "partial"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

all_config.to_csv(
    TEMP_DIR / f"config_{dataset_name}.csv",
    index=False
)

all_metrics.to_csv(
    TEMP_DIR / f"metrics_{dataset_name}.csv",
    index=False
)
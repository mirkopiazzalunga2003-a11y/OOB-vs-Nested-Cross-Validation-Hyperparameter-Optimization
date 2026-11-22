import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")
from src.functions.imports import *

from src.functions.optimization_functions import (nested_optimization,oob_optimization)
from src.functions.metrics import my_metrics

# ------ dataset preparation -------
df = pd.read_csv("data\\journal.pone.0158570_S2File_depression_heart_failure.csv", sep = "," )
target_name = df.columns[-1]
cols = list(df.columns)
seed = 11

# Shuffle the dataset rows, retrain the models n times, and observe the changes
param_grid = {
    "n_estimators": list(range(100,401,100)),
    "max_depth": [None],
    "min_samples_leaf": [1]
}
# others iperparameters to consider: 
# replace, sample.fraction, mtry, respect.unordered.factors , min.nod.size 

# Consider the last column as the target

multiple_ncv_results = {}
multiple_oob_results = {}

multiple_ncv_metrics = {}
multiple_oob_metrics = {}

# Parameters 
n_stime = 5

# nested cross validation
# nested k fold 
inner_k = 5 
outer_k = 2

# outer cv for out-of-sample performances
outer_cv = KFold(n_splits = outer_k,shuffle = False) 


for i in range(n_stime):
    print("="*50)
    print(f"Experiment: {i+1}/{n_stime}")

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

        print(f"    Fold: {k+1}/{outer_k} of NCV")

        # split training and test data using the method object
        X_inner_train, y_inner_train = X.iloc[train_index], y.iloc[train_index]
        X_outer_test, y_outer_test = X.iloc[val_index], y.iloc[val_index]

        # inner training inside the nested optimization
        fold_results = nested_optimization(X_inner_train,y_inner_train,param_grid, loss_function = matthews_corrcoef,
            seed = seed,k_fold = inner_k)
        
        multiple_ncv_results[i][k] = fold_results

        # Retrieve the best configuration for the current experiment and fold
        best_params = multiple_ncv_results[i][k].iloc[0]

        # Initialize the model using the best hyperparameters
        model_ncv = RandomForestClassifier(
            max_depth=best_params["max_depth"],
            min_samples_leaf=best_params["min_samples_leaf"],
            n_estimators=best_params["n_estimators"],
            random_state=seed,
            n_jobs=1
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

    #cm = confusion_matrix(y_test, y_pred_ncv, labels=[0, 1])
    #print(cm)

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

    print("   ","="*20)
    for k, (train_index, val_index) in enumerate(outer_splits):
        
        print(f"    Fold: {k+1}/{outer_k} of OOB")

        # split training and test data using the method object
        X_inner_train, y_inner_train = X.iloc[train_index], y.iloc[train_index]
        X_outer_test, y_outer_test = X.iloc[val_index], y.iloc[val_index]

        # inner training inside the nested optimization
        fold_results = oob_optimization(X_inner_train,y_inner_train,param_grid, loss_function = matthews_corrcoef,
        seed = seed)

        multiple_oob_results[i][k] = fold_results

        # Retrieve the best configuration for the current experiment and fold
        best_params = multiple_oob_results[i][k].iloc[0]

        # sulla config migliore devo andare a calcolare valori di outpu e salvarli 
        model_oob = RandomForestClassifier(
            max_depth=best_params["max_depth"],
            min_samples_leaf=best_params["min_samples_leaf"],
            n_estimators=best_params["n_estimators"],
            random_state=seed,
            n_jobs=1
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

    #cm = confusion_matrix(y_test, y_pred_oob, labels=[0, 1])
    #print(cm)

    # --------------- METRICS ----------------------
    print("   ","="*20)
    print("    Calculating metrics")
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


# Convert nested dictionaries into DataFrames
ncv_all_config = pd.concat(
    {(i, k): df for i, folds in multiple_ncv_results.items()
     for k, df in folds.items()},
    names=["index", "fold"]
).reset_index()

oob_all_config = pd.concat(
    {(i, k): df for i, folds in multiple_oob_results.items()
     for k, df in folds.items()},
    names=["index", "fold"]
).reset_index()

# Convert dictionaries of dictionaries into DataFrames
ncv_all_metrics = pd.DataFrame.from_dict(multiple_ncv_metrics, orient="index")
oob_all_metrics = pd.DataFrame.from_dict(multiple_oob_metrics, orient="index")

#ncv_all_metrics.index.name = "experiment"
#oob_all_metrics.index.name = "experiment"
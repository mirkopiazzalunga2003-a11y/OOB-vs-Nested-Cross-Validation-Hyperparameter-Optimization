# First try for HCP 

# codice per cluster
from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split 
from sklearn.metrics import matthews_corrcoef
from sklearn.ensemble import RandomForestClassifier
import pandas as pd 
import numpy as np
from pathlib import Path
import time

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
                n_jobs = 1)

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

# definire la corretta directory

# Directory principale del progetto
# risale a cartella superiore per due volte 
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Directory contenente il dataset
DATA_DIR = PROJECT_DIR / "data"

# Directory destinata ai risultati
RESULTS_DIR = PROJECT_DIR / "results"

# Creazione delle directory
CV_DIR = RESULTS_DIR / "cv"
OOB_DIR = RESULTS_DIR / "oob"

# crea cartelle se non esistono
CV_DIR.mkdir(parents=True, exist_ok=True)
OOB_DIR.mkdir(parents=True, exist_ok=True)

# dataset utlizzato
DATA_FILE = DATA_DIR / "Utrecht2019_dataset_plos_one_0222717_s001.csv"

df = pd.read_csv(DATA_FILE)

y = df.iloc[:,-1]
X = df.iloc[:,:-1]

# split dei dati
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# numero di configurazioni 
'''
param_grid = {
    "n_estimators": [100,200,500,1000],            # 4
    "max_depth": [None,5,10,15,20],                # 5
    "min_samples_leaf": [1, 2, 5, 8, 10],          # 5 
    "min_samples_split": [2, 5, 10, 15, 20],       # 5
    "max_features" : ["sqrt"],                     # 1
    "criterion" :["gini"]                          # 1
}
# numero di combinazioni = 500
'''

# configurazione di prova
param_grid ={
    "n_estimators": list(range(50,201,50)),
    "max_depth": [None],
    "min_samples_leaf": [1],
    "max_features" : ["sqrt"],
    "criterion" :["gini"]
    }


seeds = list(range(100, 1600, 100))

status = []

for i, seed in enumerate(seeds):

    print("\n" + "="*50)
    print(f"ESPERIMENTO {i+1}/{len(seeds)}")
    print(f"SEED: {seed}")
    print("="*50)

    # Nested Cross-Validation
    try:

        print("Avvio Nested CV...", flush=True)

        cv_result = nested_optimization(
            X_train,
            y_train,
            param_grid,
            loss_function=matthews_corrcoef,
            seed=seed,
            k_fold=5
        )

        cv_result = cv_result.copy()
        cv_result["seed"] = seed

        cv_result.to_csv(
            CV_DIR / f"cv_seed_{seed}.csv",
            index=False
        )

        print("Nested CV completata e salvata.", flush=True)

        cv_status = "COMPLETED"

    except Exception as e:

        print(f"ERRORE NESTED CV: {e}", flush=True)
        cv_status = "FAILED"


    # Out-of-Bag optimization
    try:

        print("Avvio OOB...", flush=True)

        oob_result = oob_optimization(
            X_train,
            y_train,
            param_grid,
            loss_function=matthews_corrcoef,
            seed=seed
        )

        oob_result = oob_result.copy()
        oob_result["seed"] = seed

        oob_result.to_csv(
            OOB_DIR / f"oob_seed_{seed}.csv",
            index=False
        )

        print("OOB completata e salvata.", flush=True)

        oob_status = "COMPLETED"

    except Exception as e:

        print(f"ERRORE OOB: {e}", flush=True)
        oob_status = "FAILED"


    # Registrazione dello stato dell'esperimento
    status.append({
        "seed": seed,
        "cv_status": cv_status,
        "oob_status": oob_status
    })

    # Aggiornamento del file di stato dopo ogni seed
    pd.DataFrame(status).to_csv(
        RESULTS_DIR / "experiment_status.csv",
        index=False
    )

    print(f"Esperimenti conclusi: {i+1}/{len(seeds)}", flush=True)


# ricostruire tutto in un unico file quando processo è finito
cv_files = list(CV_DIR.glob("cv_seed_*.csv"))
oob_files = list(OOB_DIR.glob("oob_seed_*.csv"))

cv_all = pd.concat(
    [pd.read_csv(f) for f in cv_files],
    ignore_index=True
)

oob_all = pd.concat(
    [pd.read_csv(f) for f in oob_files],
    ignore_index=True
)

cv_all.to_csv(RESULTS_DIR / "cv_all.csv", index=False)
oob_all.to_csv(RESULTS_DIR / "oob_all.csv", index=False)
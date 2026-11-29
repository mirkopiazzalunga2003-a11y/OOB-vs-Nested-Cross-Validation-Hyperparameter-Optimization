import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")
from src.functions.imports import *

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
            "oob_training_mcc_oob": oob_error, 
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
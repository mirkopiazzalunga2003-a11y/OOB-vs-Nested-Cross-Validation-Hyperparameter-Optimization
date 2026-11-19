# inserire code cardbon

# andare a salvare valori di codecarbon prima dell'ottimizzazione

for i in range(n_stime):
    print("="*50)
    print(f"Experiment: {i}")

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
        seed = 11,k_fold = 5)
    print("CV completed")

    # save CodeCarbon data
    tracker_ncv.stop()
    emission_data_ncv = tracker_ncv.final_emissions_data
    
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
    print("OOB completed")

    # save CodeCarbon data
    tracker_oob.stop()
    emission_data_oob = tracker_oob.final_emissions_data

    if multiple_ncv_results[i].loc[0,"configuration"] == multiple_oob_results[i].loc[0,"configuration"]:
        prop += 1

    # Calculate the metrics
    print("Calculating metrics")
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
    multiple_ncv_metrics["energy_wh"] = emission_data_ncv.energy_consumed *1000 
    multiple_ncv_metrics["emissions_g_co2eq"] = emission_data_ncv.emissions * 1000
    multiple_ncv_metrics["duration_s"] = emission_data_ncv.duration 

    multiple_oob_metrics["energy_wh"] = emission_data_oob.energy_consumed *1000 
    multiple_oob_metrics["emissions_g_co2eq"] = emission_data_oob.emissions * 1000
    multiple_oob_metrics["duration_s"] = emission_data_oob.duration 
    

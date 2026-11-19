import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")
from src.functions.imports import *

from src.functions.optimization_functions import (nested_optimization,oob_optimization)
from src.functions.metrics import my_metrics

# ------ dataset preparation -------
df = pd.read_csv("data\\Utrecht2019_dataset_plos_one_0222717_s001.csv", sep = "," )

# ----------------------------- Row shuffling ----------------------------
# Shuffle the dataset rows, retrain the models n times, and observe the changes
param_grid = {
    "n_estimators": list(range(100,1001,100)),
    "max_depth": [None],
    "min_samples_leaf": [1]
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
prop = 0

# Parameters 
n_stime = 50
k = 5

for i in range(n_stime):
    print("="*50)
    print(f"Experiment: {i}/{n_stime}")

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
    print("CV completed")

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
    print("OOB completed")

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
    r=10
    multiple_ncv_metrics[i]["energy_wh"] = np.round(emission_data_ncv.energy_consumed * 1000, r)
    multiple_ncv_metrics[i]["emissions_g_co2eq"] = np.round(emission_data_ncv.emissions * 1000, r)
    multiple_ncv_metrics[i]["duration_s"] = np.round(emission_data_ncv.duration, r)

    multiple_oob_metrics[i]["energy_wh"] = np.round(emission_data_oob.energy_consumed * 1000, r)
    multiple_oob_metrics[i]["emissions_g_co2eq"] = np.round(emission_data_oob.emissions * 1000, r)
    multiple_oob_metrics[i]["duration_s"] = np.round(emission_data_oob.duration, r)

# Convert dictionaries of DataFrames into DataFrames
ncv_all_config = pd.concat(multiple_ncv_results,names=["index"]).reset_index(level="index")
oob_all_config = pd.concat(multiple_oob_results,names=["index"]).reset_index(level="index")

# Convert dictionaries of dictionaries into DataFrames
ncv_all_metrics = pd.DataFrame.from_dict(multiple_ncv_metrics,orient="index")
oob_all_metrics = pd.DataFrame.from_dict(multiple_oob_metrics,orient="index")

# Save the results 
# Create experiment folder based on today's date
today = datetime.now().strftime("%Y-%m-%d")
results_dir = os.path.join("results", f"experiment_{today}")
os.makedirs(results_dir, exist_ok=True)

ncv_all_config.to_csv(os.path.join(results_dir, "ncv_samplesize_config.csv"), header=False)
oob_all_config.to_csv(os.path.join(results_dir, "oob_samplesize_config.csv"), header=False)
ncv_all_metrics.to_csv(os.path.join(results_dir, "ncv_samplesize_metrics.csv"), header=False)
oob_all_metrics.to_csv(os.path.join(results_dir, "oob_samplesize_metrics.csv"), header=False)

# Read the CSV files
'''
ncv_all_config = pd.read_csv("results\\experiment_2026-11-15\\cv_samplesize_config.csv", keep_default_na=False)
oob_all_config = pd.read_csv("results\\experiment_2026-11-15\\oob_samplesize_config.csv", keep_default_na=False)
# Replace NaN values with None
ncv_all_config["max_depth"] = ncv_all_config["max_depth"].replace("", None)
oob_all_config["max_depth"] = oob_all_config["max_depth"].replace("", None)

ncv_all_metrics = pd.read_csv("results\\experiment_2026-11-15\\cv_samplesize_metrics.csv")
oob_all_metrics = pd.read_csv("results\\experiment_2026-11-15\\oob_samplesize_metrics.csv")
'''

# -------------------- Hyperparameter stability --------------------------

# Check whether OOB optimization leads to similar configurations
# Proportion of cases in which the same values are obtained with OOB and CV
prop / n_stime
# this metrics decrease as the increase of number of configurations
# it could be better to understand better functions to analyze the stability

# Would it make sense to consider the ranking of configurations in general, rather than only the overlap between optimal configurations?

# Consistency of OOB and CV estimates: how often are the same configurations obtained?
# How many configurations are identical, and if so, which ones?
best_oob_config = []
best_ncv_config = []

# this code should be done on the df not on th edictionary for more reproductibility
for i in multiple_oob_results.values():
    best_oob_config.append(i.loc[0, [
        "configuration",
        "n_estimators",
        "max_depth",
        "min_samples_leaf"
    ]])
for i in multiple_ncv_results.values():
    best_ncv_config.append(i.loc[0, [
        "configuration",
        "n_estimators",
        "max_depth",
        "min_samples_leaf"
    ]])

best_oob_config = pd.DataFrame(best_oob_config)
best_ncv_config = pd.DataFrame(best_ncv_config)

# Note: max_depth is replaced with NaN rather than None
freq_oob = (
    best_oob_config
    .groupby(["configuration", "n_estimators"],dropna=False)  
    .size()
    .reset_index(name="frequency")
    .sort_values(by="frequency",ascending=False)
)
freq_ncv = (
    best_ncv_config
    .groupby(["configuration", "n_estimators"],dropna=False)
    .size()
    .reset_index(name="frequency")
    .sort_values(by="frequency",ascending=False)
)

# If max_depth should contain None instead of NaN
# freq_oob["max_depth"] = (freq_oob["max_depth"].fillna("None"))
print(freq_oob)
print(freq_ncv)

# Plot the different configurations
fig, ax = plt.subplots(2, 1, figsize=(8, 14))

# OOB
for index, df_grouped in oob_all_config.groupby("index"):
    ax[0].plot(sorted(df_grouped["n_estimators"]), df_grouped["oob_training_mcc"], alpha=0.7, label=f"Index {index}")


ax[0].set(xlabel="N. estimators", ylabel="MCC", title="OOB - Variability across row shuffles")
#ax[0].legend(loc="right", bbox_to_anchor=(1.2, 0.2),ncol=1)

# Nested CV
for index, df_grouped in ncv_all_config.groupby("index"):
    ax[1].plot(sorted(df_grouped["n_estimators"]), df_grouped["mean_training_mcc"], alpha=0.7, label=f"Index {index}")


ax[1].set(xlabel="N. estimators", ylabel="MCC", title="Nested CV - Variability across row shuffles")

plt.tight_layout()
plt.show()

'''
# Check the variability of the in-sample estimates of the selected experiment, to review
fig, ax = plt.subplots(figsize=(10, 6))

oob_results_plot = oob_results.sort_values("n_estimators")
ncv_results_plot = ncv_results.sort_values("n_estimators")

ax.plot(oob_results_plot["n_estimators"],oob_results_plot["oob_training_mcc"],
    color="blue", label="OOB", alpha=0.7)

ax.plot(ncv_results_plot["n_estimators"],ncv_results_plot["mean_training_mcc"],
    color="orange",label="Nested Cross-Validation", alpha=0.7)

ax.set_xlabel("N. estimators")
ax.set_ylabel("Training MCC")
ax.set_title("Training MCC: OOB vs Nested Cross-Validation")
ax.legend()
ax.grid(alpha = 0.5)
plt.tight_layout()
plt.show()
'''

# does the bias is costant ?
# with this data you can calculate the bias for each configuration to understand whether is costant or not
# you need an average measure for each configuration 

# Merge OOB and CV results
bias_df = oob_all_config.merge(
    ncv_all_config,
    on=["index", "n_estimators"],
    suffixes=("_oob", "_cv")
)

# Calculate bias
bias_df["bias"] = (
    bias_df["oob_training_mcc"] -
    bias_df["mean_training_mcc"]
)


bias_summary = bias_df.groupby("n_estimators")["bias"].agg(
    ["mean", "std"]
).reset_index()

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    bias_summary["n_estimators"],
    bias_summary["mean"],
    marker="o",
    label="Mean bias"
)

ax.fill_between(
    bias_summary["n_estimators"],
    bias_summary["mean"] - bias_summary["std"],
    bias_summary["mean"] + bias_summary["std"],
    alpha=0.2,
    label="± 1 SD"
)

ax.axhline(0, color="black", linestyle="--", alpha=0.7)

ax.set(
    xlabel="N. estimators",
    ylabel="Bias (OOB - Nested CV)",
    title="Mean bias across row shuffles"
)

ax.legend()
plt.tight_layout()
plt.show()

from scipy.stats import linregress

result = linregress(
    bias_df["n_estimators"],
    bias_df["bias"]
)

print(f"Slope: {result.slope:.6f}")
print(f"R-squared: {result.rvalue**2:.4f}")
print(f"P-value: {result.pvalue:.6f}")

# ------------------- Metric estimation --------------------------
# Calculate the metrics for each training run and then compute their average
ncv_all_metrics.mean()
oob_all_metrics.mean()

df_metrics = pd.DataFrame({
    "NCV_mean":ncv_all_metrics.mean(),
    "OOB_mean":oob_all_metrics.mean(),
    "NCV_std":ncv_all_metrics.std(),
    "OOB_std":oob_all_metrics.std(),})

print(df_metrics)

# Comparison of the average metric values
# emissions data are not between 0 and 1 
ax = df_metrics.loc[
    ["accuracy", "sensitivity", "specifity", "precision", "npv",
     "F1 score", "MCC", "Cohen's kappa", "ROC AUC", "PR AUC"],
    ["NCV_mean", "OOB_mean"]
].plot(kind="bar", figsize=(12, 6), width=0.8)

ax.set_title("Predictive performance: Nested CV vs OOB")
ax.set_ylabel("Metric value")
ax.set_xlabel("Metric")
ax.set_ylim(0, 1)
ax.legend(title="Method")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
# On average, the results are similar, with OOB performing slightly better
# A lower standard deviation is also observed

# There are different scale 
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, metric, title, ylabel in zip(
    axes,
    ["energy_wh", "emissions_g_co2eq", "duration_s"],
    ["Energy consumption", "CO₂ emissions", "Execution time"],
    ["Energy (Wh)", "Emissions (g CO₂eq)", "Duration (s)"]
):
    df_metrics.loc[metric, ["NCV_mean", "OOB_mean"]].plot(
        kind="bar",
        ax=ax,
        color=["steelblue", "darkorange"],
        legend=False
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)

axes[0].legend(
    ["NCV", "OOB"],
    title="Method",
    loc="upper right"
)

plt.tight_layout()
plt.show()


# Check whether the same values are obtained on average when considering the optimal configurations

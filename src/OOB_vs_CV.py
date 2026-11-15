import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")
from src.functions.imports import *

from src.functions.optimization_functions import (nested_optimization,oob_optimization)
from src.functions.metrics import my_metrics

# ------ dataset preparation -------
df = pd.read_csv("data\\Utrecht2019_dataset_plos_one_0222717_s001.csv", sep = "," )

y = df.iloc[:,-1]
X = df.iloc[:,:-1]

# Consider the analysis on a single split
# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Number of configurations
param_grid = {
    "n_estimators": list(range(50,201,50)),
    "max_depth": [None],
    "min_samples_leaf": [1]
}

cv_results = nested_optimization(X_train,y_train,param_grid, loss_function = matthews_corrcoef,
    seed = 11,k_fold = 5)

oob_results = oob_optimization(X_train,y_train,param_grid, loss_function = matthews_corrcoef,
    seed = 11)

# ---- Results ------
print(cv_results.iloc[:,0:5])
print(oob_results.iloc[:,0:5])

cv_results.to_csv("results//cv_samplesize_training.csv",index=False)
oob_results.to_csv("results//oob_samplesize_training.csv",index=False)

# read saved csv
'''
cv_results = pd.read_csv("results//cv_samplesize_training.csv", keep_default_na=False)
oob_results = pd.read_csv("results//oob_samplesize_training.csv", keep_default_na=False)

# Replace NaN values with None
cv_results["max_depth"] = cv_results["max_depth"].replace("", None)
oob_results["max_depth"] = oob_results["max_depth"].replace("", None)
'''
# ----- Out-of-sample errors -------

# Use the hyperparameters selected by the two methods
model_cv = RandomForestClassifier(
    max_depth = cv_results.loc[0,"max_depth"],
    min_samples_leaf = cv_results.loc[0,"min_samples_leaf"],
    n_estimators = cv_results.loc[0,"n_estimators"],
    random_state = 50
)
model_oob = RandomForestClassifier(
    max_depth = oob_results.loc[0,"max_depth"],
    min_samples_leaf = oob_results.loc[0,"min_samples_leaf"],
    n_estimators = oob_results.loc[0,"n_estimators"],
    random_state = 50
)

model_cv.fit(X_train,y_train)
model_oob.fit(X_train,y_train)

y_pred_cv = model_cv.predict(X_test)
y_pred_oob = model_oob.predict(X_test)

y_score_cv = model_cv.predict_proba(X_test)[:,1]
y_score_oob = model_oob.predict_proba(X_test)[:,1]

metrics_cv = my_metrics(y_test, y_pred_cv, y_score_cv)
metrics_oob = my_metrics(y_test, y_pred_oob, y_score_oob)

df_metrics = pd.DataFrame({"CV":metrics_cv,"OOB":metrics_oob})

print(df_metrics)

# ----- Graphical analysis ------

# Comparison of the metrics
ax = df_metrics[["CV", "OOB"]].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

ax.set_title("Performance comparison: CV vs OOB")
ax.set_ylabel("Metric value")
ax.set_xlabel("Metric")
ax.set_ylim(0, 1)
ax.legend(title="Method")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()

# Check the variability of the in-sample estimates of the selected loss function
fig, ax = plt.subplots(figsize=(10, 6))

oob_results_plot = oob_results.sort_values("n_estimators")
cv_results_plot = cv_results.sort_values("n_estimators")

ax.plot(oob_results_plot["n_estimators"],oob_results_plot["oob_training_mcc"],
    color="blue", label="OOB", alpha=0.7)

ax.plot(cv_results_plot["n_estimators"],cv_results_plot["mean_training_mcc"],
    color="orange",label="Cross-Validation", alpha=0.7)

ax.set_xlabel("N. estimators")
ax.set_ylabel("Training MCC")
ax.set_title("Training MCC: OOB vs Cross-Validation")
ax.legend()
ax.grid(alpha = 0.5)
plt.tight_layout()
plt.show()

# ----------------------------- Row shuffling ----------------------------

df = pd.read_csv("data\\Utrecht2019_dataset_plos_one_0222717_s001.csv", sep = "," )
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

multiple_cv_results = {}
multiple_oob_results = {}

multiple_cv_metrics = {}
multiple_oob_metrics = {}

n_stime = 50
prop = 0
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

    multiple_cv_results[i] = nested_optimization(X_train,y_train,param_grid, loss_function = matthews_corrcoef,
        seed = 11,k_fold = 5)
    print("CV completed")

    multiple_oob_results[i] = oob_optimization(X_train,y_train,param_grid, loss_function = matthews_corrcoef,
    seed = 11)
    print("OOB completed")

    if multiple_cv_results[i].loc[0,"configuration"] == multiple_oob_results[i].loc[0,"configuration"]:
        prop += 1

    # Calculate the metrics
    print("Calculating metrics")
    model_cv = RandomForestClassifier(
    max_depth = multiple_cv_results[i].loc[0,"max_depth"],
    min_samples_leaf = multiple_cv_results[i].loc[0,"min_samples_leaf"],
    n_estimators = multiple_cv_results[i].loc[0,"n_estimators"],
    random_state = seed
    )
    model_oob = RandomForestClassifier(
        max_depth = multiple_oob_results[i].loc[0,"max_depth"],
        min_samples_leaf = multiple_oob_results[i].loc[0,"min_samples_leaf"],
        n_estimators = multiple_oob_results[i].loc[0,"n_estimators"],
        random_state = seed
    )

    model_cv.fit(X_train,y_train)
    model_oob.fit(X_train,y_train)

    y_pred_cv = model_cv.predict(X_test)
    y_pred_oob = model_oob.predict(X_test)

    y_score_cv = model_cv.predict_proba(X_test)[:,1]
    y_score_oob = model_oob.predict_proba(X_test)[:,1]

    multiple_cv_metrics[i] = my_metrics(y_test, y_pred_cv, y_score_cv)
    multiple_oob_metrics[i] = my_metrics(y_test, y_pred_oob, y_score_oob)

# Convert dictionaries of DataFrames into DataFrames
cv_all_config = pd.concat(multiple_cv_results,names=["index"]).reset_index(level="index")
oob_all_config = pd.concat(multiple_oob_results,names=["index"]).reset_index(level="index")

# Convert dictionaries of dictionaries into DataFrames
cv_all_metrics = pd.DataFrame.from_dict(multiple_cv_metrics,orient="index")
oob_all_metrics = pd.DataFrame.from_dict(multiple_oob_metrics,orient="index")

# Save the results 
# Create experiment folder based on today's date
today = datetime.now().strftime("%Y-%m-%d")
results_dir = os.path.join("results", f"experiment_{today}")
os.makedirs(results_dir, exist_ok=True)

cv_all_config.to_csv(os.path.join(results_dir, "cv_samplesize_config.csv"), header=False)
oob_all_config.to_csv(os.path.join(results_dir, "oob_samplesize_config.csv"), header=False)
cv_all_metrics.to_csv(os.path.join(results_dir, "cv_samplesize_metrics.csv"), header=False)
oob_all_metrics.to_csv(os.path.join(results_dir, "oob_samplesize_metrics.csv"), header=False)

# Read the CSV files
'''
cv_all_config = pd.read_csv("results\\experiment_2026-11-15\\cv_samplesize_config.csv", keep_default_na=False)
oob_all_config = pd.read_csv("results\\experiment_2026-11-15\\oob_samplesize_config.csv", keep_default_na=False)
# Replace NaN values with None
cv_all_config["max_depth"] = cv_all_config["max_depth"].replace("", None)
oob_all_config["max_depth"] = oob_all_config["max_depth"].replace("", None)

cv_all_metrics = pd.read_csv("results\\experiment_2026-11-15\\cv_samplesize_metrics.csv")
oob_all_metrics = pd.read_csv("results\\experiment_2026-11-15\\oob_samplesize_metrics.csv")
'''

# -------------------- Hyperparameter stability --------------------------

# Check whether OOB optimization leads to similar configurations
# Proportion of cases in which the same values are obtained with OOB and CV
prop / n_stime

# Would it make sense to consider the ranking of configurations in general, rather than only the overlap between optimal configurations?

# Consistency of OOB and CV estimates: how often are the same configurations obtained?
# How many configurations are identical, and if so, which ones?
best_oob_config = []
best_cv_config = []

for i in multiple_oob_results.values():
    best_oob_config.append(i.loc[0, [
        "configuration",
        "n_estimators",
        "max_depth",
        "min_samples_leaf"
    ]])
for i in multiple_cv_results.values():
    best_cv_config.append(i.loc[0, [
        "configuration",
        "n_estimators",
        "max_depth",
        "min_samples_leaf"
    ]])

best_oob_config = pd.DataFrame(best_oob_config)
best_cv_config = pd.DataFrame(best_cv_config)

# Note: max_depth is replaced with NaN rather than None
freq_oob = (
    best_oob_config
    .groupby(["configuration", "n_estimators"],dropna=False)  
    .size()
    .reset_index(name="frequency")
    .sort_values(by="frequency",ascending=False)
)
freq_cv = (
    best_cv_config
    .groupby(["configuration", "n_estimators"],dropna=False)
    .size()
    .reset_index(name="frequency")
    .sort_values(by="frequency",ascending=False)
)

# If max_depth should contain None instead of NaN
# freq_oob["max_depth"] = (freq_oob["max_depth"].fillna("None"))
print(freq_oob)
print(freq_cv)

# Plot the different configurations
fig, ax = plt.subplots(2, 1, figsize=(8, 14))

# OOB
for index, df_grouped in oob_all_config.groupby("index"):
    ax[0].plot(sorted(df_grouped["n_estimators"]), df_grouped["oob_training_mcc"], alpha=0.7, label=f"Index {index}")


ax[0].set(xlabel="N. estimators", ylabel="MCC", title="OOB - Variability across row shuffles")
#ax[0].legend(loc="right", bbox_to_anchor=(1.2, 0.2),ncol=1)

# Nested CV
for index, df_grouped in cv_all_config.groupby("index"):
    ax[1].plot(sorted(df_grouped["n_estimators"]), df_grouped["mean_training_mcc"], alpha=0.7, label=f"Index {index}")


ax[1].set(xlabel="N. estimators", ylabel="MCC", title="Nested CV - Variability across row shuffles")

plt.tight_layout()
plt.show()

# does the bias is costant ?
# with this data you can calculate the bias for each configuration to understand whether is costant or not
# you need an average measure for each configuration 

# Merge OOB and CV results
bias_df = oob_all_config.merge(
    cv_all_config,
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
cv_all_metrics.mean()
oob_all_metrics.mean()

df_metrics = pd.DataFrame({
    "CV_mean":cv_all_metrics.mean(),
    "OOB_mean":oob_all_metrics.mean(),
    "CV_std":cv_all_metrics.std(),
    "OOB_std":oob_all_metrics.std(),})

print(df_metrics)

# Comparison of the average metric values
ax = df_metrics[["CV_mean", "OOB_mean"]].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

# On average, the results are similar, with OOB performing slightly better
# A lower standard deviation is also observed

ax.set_title("Performance comparison: CV vs OOB")
ax.set_ylabel("Metric value")
ax.set_xlabel("Metric")
ax.set_ylim(0, 1)
ax.legend(title="Method")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()

# Check whether the same values are obtained on average when considering the optimal configurations

'''
# metriche considerando media del valore di ranking e non la media del valore della statistica  
# 2. Aggregate rankings for each dataset and configuration
aggregated = (
    df.groupby(["dataset_short", "configuration_ncv"])
      .agg(
          mean_rank_ncv=("rank_ncv", "mean"),
          mean_rank_oob=("rank_oob", "mean"))
      .reset_index())
# 3. Compare aggregated rankings for each dataset
def compare_rankings(group):
    rho = spearmanr(
        group["mean_rank_ncv"],
        group["mean_rank_oob"]
    ).statistic
    tau = kendalltau(
        group["mean_rank_ncv"],
        group["mean_rank_oob"]
    ).statistic
    return pd.Series({
        "spearman_rho": rho,
        "kendall_tau": tau,
        "n_configurations": len(group)
    })
results = (
    aggregated.groupby("dataset_short")
              .apply(compare_rankings)
              .reset_index()
)
'''



# Calculate the metrics for each training run and then compute their average

df_metrics = pd.DataFrame({
    "NCV_mean":ncv_all_metrics.mean(),
    "OOB_mean":oob_all_metrics.mean(),
    "NCV_std":ncv_all_metrics.std(),
    "OOB_std":oob_all_metrics.std(),})
df_metrics["difference"] = df_metrics["NCV_mean"] - df_metrics["OOB_mean"]
#df_metrics["relative_difference"] = df_metrics["NCV_mean"] / df_metrics["OOB_mean"]
df_metrics["relative_difference_%"] = ( df_metrics["OOB_mean"] / df_metrics["NCV_mean"] -1) * 100


print(df_metrics)

# migliorare plot bar plot con std : mean +- std 
# aggregare risultati medi tra vari dataset
# ggplot in python, rpy2
# con griglia
# dividere metriche e altre variabili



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
ax.legend(title="Method",loc="upper right")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
# On average, the results are similar, with OOB performing slightly better
# A lower standard deviation is also observed

# considering statistics test 
R = len(ncv_all_metrics)
# considering only performance metrics and not computational ones 
performance_metrics = [
    "accuracy", "sensitivity", "specifity", "precision", "npv",
    "F1 score", "MCC", "Cohen's kappa", "ROC AUC", "PR AUC"]
df_performance = df_metrics.loc[performance_metrics].copy()

df_performance["covariance"] = [ncv_all_metrics[col].cov(oob_all_metrics[col])
    for col in performance_metrics]

df_performance["se_difference"] = np.sqrt(
    ncv_all_metrics.var()  
    + oob_all_metrics.var()
    - 2 * df_performance["covariance"] / R)

df_performance["t_statistic"] = (
    df_performance["difference"] /
    df_performance["se_difference"]
)

# which hypothesis I would like to implement? 
def stats_values(data,gdl,alternative = "two_sided"): 

    # H0 : mux = muy, H1 : mux != muy
    if alternative == "two_sided": 
        data["p_value"] = 2 * t.sf(
            np.abs(data["t_statistic"]),
            df=gdl)

        critical_value = t.ppf(0.975, df=gdl)

        data["ci_lower"] = (
            data["difference"]
            - critical_value * data["se_difference"])

        data["ci_upper"] = (
            data["difference"]
            + critical_value * data["se_difference"])

    # H0 : mux >= muy, H1 : mux < muy
    elif alternative == "oob_better": 
        
        data["p_value"] = t.cdf(
            data["t_statistic"],
            df=gdl
        )

        critical_value = t.ppf(0.95, df=gdl)

        data["ci_lower"] = (
            data["difference"]
            - critical_value * data["se_difference"])

        data["ci_upper"] = (
            data["difference"]
            + critical_value * data["se_difference"])

    else:
        raise ValueError("Alternative not valid")

stats_values(df_performance, R-1,alternative = "two_sided")
print(df_performance[[
    "NCV_mean", "OOB_mean",
    "difference", "t_statistic", "p_value", "ci_lower", "ci_upper"
]])


# -------------------- Hyperparameter stability --------------------------

# Replace NaN values with None
ncv_all_config["max_depth"] = ncv_all_config["max_depth"].replace("NaN", None)
oob_all_config["max_depth"] = oob_all_config["max_depth"].replace("NaN", None)

# Consistency of OOB and CV estimates: how often are the same configurations obtained?
# How many configurations are identical, and if so, which ones?

# grouped by index and fold, best configuration in all folds and n_estim
best_ncv_config = ncv_all_config.groupby(["index", "fold"]).first()[
    ["configuration", "n_estimators", "max_depth", "min_samples_leaf"]]

freq_ncv = (
    best_ncv_config
    .groupby(["configuration", "n_estimators"],dropna=False)
    .size()
    .reset_index(name="frequency")
    .sort_values(by="frequency",ascending=False)
)

best_oob_config = oob_all_config.groupby(["index", "fold"]).first()[
    ["configuration", "n_estimators", "max_depth", "min_samples_leaf"]]
freq_oob = (
    best_oob_config
    .groupby(["configuration", "n_estimators"],dropna=False)  
    .size()
    .reset_index(name="frequency")
    .sort_values(by="frequency",ascending=False)
)
# Note: max_depth is replaced with NaN rather than None
# If max_depth should contain None instead of NaN
# freq_oob["max_depth"] = (freq_oob["max_depth"].fillna("None"))

print(freq_oob)
print(freq_ncv)


# Plot the different configurations
fig, ax = plt.subplots(1, 2, figsize=(14, 8))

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


# Check the variability of the in-sample estimates of the selected experiment

index = 1
fold = 0
ncv_results = ncv_all_config[
    (ncv_all_config["index"] == index) 
    & (ncv_all_config["fold"] == fold)
    ]

oob_results = oob_all_config[
    (oob_all_config["index"] == index) 
    & (ncv_all_config["fold"] == fold)
    ]
ncv_results_plot = ncv_results.sort_values("n_estimators")
oob_results_plot = oob_results.sort_values("n_estimators")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(ncv_results_plot["n_estimators"],ncv_results_plot["mean_training_mcc"],
    color="orange",label="Nested Cross-Validation", alpha=0.7)
ax.plot(oob_results_plot["n_estimators"],oob_results_plot["oob_training_mcc"],
    color="blue", label="OOB", alpha=0.7)

ax.set_xlabel("N. estimators")
ax.set_ylabel("Training MCC")
ax.set_title("Training MCC: OOB vs Nested Cross-Validation")
ax.legend()
ax.grid(alpha = 0.5)
plt.tight_layout()
plt.show()


# does the bias is costant ?
# with this data you can calculate the bias for each configuration to understand whether is costant or not
# you need an average measure for each configuration 

# Merge OOB and CV results
bias_df = oob_all_config.merge(
    ncv_all_config,
    on=["index","fold", "n_estimators"],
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

# verify though ols
result = linregress(
    bias_df["n_estimators"],
    bias_df["bias"]
)

print(f"Slope: {result.slope:.6f}")
print(f"R-squared: {result.rvalue**2:.4f}")
print(f"P-value: {result.pvalue:.6f}")

import os
os.chdir(r"C:\Users\mirko\Desktop\OOB_vs_Nested_Cross_Validation")
import pandas as pd

input_file = f"results/cluster_results_max_samples/all_metrics.csv"
config = pd.read_csv(input_file)

input_file2 = f"results/partial_takashi/metrics_takashi2019_diabetesmax_samples.csv"
new_takashi = pd.read_csv(input_file2)

name_dataset = new_takashi.iloc[0,0]

config.iloc[config.loc[:,"dataset"] == name_dataset,:]

config = config[config["dataset"] != name_dataset]

config = pd.concat([config, new_takashi], ignore_index=True)

config.iloc[config.loc[:,"dataset"] == name_dataset,:]

config.to_csv("results/cluster_results_max_samples/all_metrics_new.csv",index = False)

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

'''
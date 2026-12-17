import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from IPython.display import display

from rpy2.robjects import r, pandas2ri, globalenv
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

# select which hyperaparameter 
# hyperparameter = "n_estimators"
# hyperparameter = "max_features"
# hyperparameter = "max_samples"
# hyperparameter = "max_depth"
hyperparameter = "different_combinations"

# read all the csv 
input_file = f"results/cluster_results_{hyperparameter}/all_metrics.csv"
all_metrics = pd.read_csv(input_file)

# output directory 
output_dir = f"charts/{hyperparameter}"
os.makedirs(output_dir, exist_ok=True)
globalenv["output_dir"] = output_dir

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

# Rename dataset identifiers in a DataFrame
all_metrics["dataset"] = all_metrics["dataset"].replace(dataset_names)

mean_metrics = (
    all_metrics
    .drop(columns="experiment")
    .groupby("dataset")
    .mean(numeric_only=True)
    .reset_index()
)
# ------------------- Metrics estimation --------------------------

# Select performance metrics, excluding computational metrics
computational_metrics = ["energy_wh", "emissions_g_co2eq", "duration_s"]

metric_cols = [
    col for col in mean_metrics.columns
    if col.endswith(("_ncv", "_oob"))
    and not any(x in col.lower() for x in computational_metrics)
]

# Convert data to long format
plot_data = mean_metrics[["dataset"] + metric_cols].melt(
    id_vars="dataset",
    var_name="metric_method",
    value_name="value"
)

plot_data[["metric", "method"]] = plot_data["metric_method"].str.rsplit(
    "_", n=1, expand=True)
plot_data["method"] = plot_data["method"].str.upper()

# Calculate mean and standard deviation across datasets
summary_data = (
    plot_data
    .groupby(["metric", "method"])["value"]
    .agg(["mean", "std"])
    .reset_index()
)

# Transfer data to R
with localconverter(pandas2ri.converter):
    globalenv["summary_data"] = pandas2ri.py2rpy(summary_data)

# Load R plotting library
ggplot2 = importr("ggplot2")
patchwork = importr("patchwork")

# plot for comutational metrics 

summary_computational = []

for metric in computational_metrics:

    for method in ["ncv", "oob"]:

        col = f"{metric}_{method}"

        summary = mean_metrics[col].agg(["mean", "std"])

        summary_computational.append({
            "metric": metric,
            "method": method.upper(),
            "mean": summary["mean"],
            "std": summary["std"]
        })

summary_computational = pd.DataFrame(summary_computational)

with localconverter(pandas2ri.converter):
    globalenv["summary_computational"] = pandas2ri.py2rpy(
        summary_computational
    )

# combined chart 
r("""
    if (!dir.exists(output_dir)) {
        dir.create(output_dir, recursive = TRUE)
    }

    # Main performance plot
    p <- ggplot(
        summary_data,
        aes(x = metric, y = mean, fill = method)
    ) +
    geom_col(
        position = position_dodge(width = 0.8),
        width = 0.7
    ) +
    geom_errorbar(
        aes(ymin = pmax(mean - std, 0), ymax = pmin(mean - std, 1)),
        position = position_dodge(width = 0.8),
        width = 0.2,
        linewidth = 0.2
    ) +
    geom_text(
        aes(label = sprintf("%.5f", mean)),
        position = position_dodge(width = 0.8),
        vjust = -0.6,
        size = 3.2,
        fontface = "bold"
    ) +
    scale_y_continuous(
        limits = c(0, 1),
        breaks = seq(0, 1, by = 0.2),
        expand = expansion(mult = c(0, 0.12))
    ) +
    scale_fill_manual(
        values = c("NCV" = "#6b81a7", "OOB" = "#ED7D31"),
        name = "Method"
    ) +
    labs(
        x = "Performance metric",
        y = "Mean ± SD across datasets"
    ) +
    theme_minimal() +
    theme(
        legend.position = "bottom",
        axis.text.x = element_text(
            angle = 0,
            hjust = 0.5
        )
    )


    # Function to create computational plots
    create_computational_plot <- function(metric_name, y_label) {

        plot_data <- subset(
            summary_computational,
            metric == metric_name
        )

        ggplot(
            plot_data,
            aes(x = method, y = mean, fill = method)
        ) +
        geom_col(width = 0.6) +
        geom_errorbar(
            aes(
                ymin = pmax(mean - std, 0),
                ymax = mean + std
            ),
            width = 0.2,
            linewidth = 0.2
        ) +
        geom_text(
            aes(label = sprintf("%.5f", mean)),
            vjust = -0.6,
            size = 3.2,
            fontface = "bold"
        ) +
        scale_fill_manual(
            values = c("NCV" = "#6b81a7", "OOB" = "#ED7D31")
        ) +
        scale_y_continuous(
            expand = expansion(mult = c(0, 0.15))
        ) +
        labs(
            x = NULL,
            y = y_label,
            title = metric_name
        ) +
        theme_minimal() +
        theme(
            legend.position = "none",
            plot.title = element_text(size = 10)
        )
    }


    # Create computational plots
    p_energy <- create_computational_plot(
        "energy_wh",
        "Energy (Wh)"
    )

    p_emissions <- create_computational_plot(
        "emissions_g_co2eq",
        "Emissions (gCO2eq)"
    )

    p_duration <- create_computational_plot(
        "duration_s",
        "Duration (s)"
    )


    # Calculate NCV / OOB ratios
    ratio_data <- summary_computational |>
        dplyr::filter(method %in% c("NCV", "OOB")) |>
        dplyr::group_by(metric, method) |>
        dplyr::summarise(
            mean = mean(mean, na.rm = TRUE),
            .groups = "drop"
        ) |>
        tidyr::pivot_wider(
            names_from = method,
            values_from = mean
        ) |>
        dplyr::mutate(
            ratio = dplyr::if_else(
                !is.na(OOB) & OOB != 0 & !is.na(NCV),
                NCV / OOB,
                NA_real_
            ),
            Metric = dplyr::recode(
                metric,
                "energy_wh" = "Energy",
                "emissions_g_co2eq" = "CO2 emissions",
                "duration_s" = "Execution time"
            ),
            Comparison = ifelse(
                is.na(ratio),
                "N/A",
                sprintf("NCV = OOB × %.2f times", ratio)
            )
        ) |>
        dplyr::select(
            Metric,
            Comparison
        ) |>
        dplyr::slice(
            match(
                c("Energy", "CO2 emissions", "Execution time"),
                Metric
            )
        )


    # Create ratio table
    table_plot <- gridExtra::tableGrob(
        ratio_data,
        rows = NULL,
        theme = gridExtra::ttheme_minimal(
            base_size = 13,
            core = list(
                fg_params = list(
                    hjust = 0.5,
                    x = 0.5
                ),
                bg_params = list(
                    fill = "white",
                    col = "black",
                    lwd = 0.8
                )
            ),
            colhead = list(
                fg_params = list(
                    fontface = "bold"
                ),
                bg_params = list(
                    fill = "grey90",
                    col = "black",
                    lwd = 1
                )
            )
        )
    )

    # Combine computational plots and table
    computational_row <- (
        p_energy | p_emissions | p_duration |
        patchwork::wrap_elements(table_plot)
    ) +
    plot_layout(
        widths = c(1, 1, 1, 1.15)
    )


    # Combine all plots
    combined_plot <- (
        p /
        computational_row
    ) +
    plot_layout(
        heights = c(2, 1)
    )


    # Save final image
    ggsave(
        filename = file.path(output_dir, "combined_metrics.png"),
        plot = combined_plot,
        width = 17,
        height = 9,
        dpi = 300
    )
""")
# -------------- display  the dataframes ----------------

# Reshape metrics dataframe
comparison = summary_data.pivot(
    index="metric",
    columns="method",
    values="mean"
)

# Calculate differences
comparison["Abs diff"] = (
    comparison["OOB"] - comparison["NCV"]
)

comparison["Rel diff %"] = (
    (comparison["OOB"] - comparison["NCV"])
    / comparison["NCV"].abs()
) * 100


display(
    comparison.style.format(
        "{:+.5f}",
        subset=["Abs diff", "Rel diff %"]
    ).set_table_styles([
        {"selector": "th, td", "props": [("border", "1px solid black")]}
    ])
)

# Reshape comput dataframe
comparison_comput = summary_computational.pivot(
    index="metric",
    columns="method",
    values="mean"
)

display(comparison_comput.style.set_table_styles([
        {"selector": "th, td", "props": [("border", "1px solid black")]}
    ]))

# -------------- analysis of a single dataset -------------------
# which dataset ? 
mean_metrics.loc[:,"dataset"]

# Select dataset
selected_dataset = mean_metrics["dataset"].iloc[5]

# Retrieve dataset metrics
dataset_metrics = mean_metrics.loc[
    mean_metrics["dataset"] == selected_dataset,
    ["dataset"] + metric_cols
]

# Reshape into comparison table
dataset_comparison = dataset_metrics.melt(
    id_vars="dataset",
    var_name="metric_method",
    value_name="value"
)

dataset_comparison[["metric", "method"]] = (
    dataset_comparison["metric_method"]
    .str.rsplit("_", n=1, expand=True)
)
dataset_comparison = dataset_comparison.pivot(
    index="metric",
    columns="method",
    values="value"
)
dataset_comparison.columns = dataset_comparison.columns.str.upper()

dataset_comparison["Abs diff"] = (
    dataset_comparison["OOB"] - dataset_comparison["NCV"]
)
dataset_comparison["Rel diff %"] = (
    (dataset_comparison["OOB"] - dataset_comparison["NCV"])
    / dataset_comparison["NCV"].abs()
) * 100

display(dataset_comparison.style.format(
        "{:+.5f}",
        subset=["Abs diff", "Rel diff %"]
    ).set_table_styles([
        {"selector": "th, td", "props": [("border", "1px solid black")]}
    ]))



# ------------------ Test ROPE ----------------------
# select metrics
metric = "MCC"
# type of metrics
# all_metrics.columns

metric_cols = [
    col for col in all_metrics.columns
    if col.startswith(metric)]

# select a specific dataset 
# which datasets
# all_metrics["dataset"].unique()

# selected_datasets = [all_metrics["dataset"].unique()[2]]

# select all datasets 
selected_datasets = None 

if selected_datasets is None: 
    df_test = all_metrics[["dataset"] + metric_cols].copy()
else: 
    df_test = all_metrics.loc[
        all_metrics["dataset"].isin(selected_datasets),["dataset"]+ metric_cols].copy()

df_test["difference"] = df_test[metric_cols[1]] - df_test[metric_cols[0]]
print(df_test["difference"].mean())

# ---- bayesian inference ----
from src.functions.bayesian_inference_functions import (bayes_n_unknown_var,bayes_n_known_var)


# FIRST MODEL
# absumptions of: 
# normality of the difference 
# independence among observations ( weak, they are trained on the same dataset)
# variance of data known
results_known_var = bayes_n_known_var(
    d=df_test["difference"],
    mu_0=0.0,
    tau_0_sq=1**2)

posterior_mu_known_var = results_known_var["posterior"]

print("Posterior mean:", posterior_mu_known_var.mean())
print("Posterior standard deviation:", posterior_mu_known_var.std())
print("95% credible interval:", posterior_mu_known_var.interval(0.95))

# SECOND MODEL
# absumptions of: 
# normality of the difference 
# independence among observations ( weak, they are trained on the same dataset)
# variance of data UNknown
results_unknown_var = bayes_n_unknown_var(
    d=df_test["difference"],
    mu_0=0.0,
    kappa_0=1.0,
    alpha_0=2.0,
    beta_0=0.01)

posterior_mu_unknown_var = results_unknown_var["posterior_mu"]
posterior_sigma_sq = results_unknown_var["posterior_sigma_sq"]

print("Posterior mean:", posterior_mu_unknown_var.mean())
print("Posterior std:", posterior_mu_unknown_var.std())
print("95% credible interval:",posterior_mu_unknown_var.interval(0.95))

# THIRD MODEL 
# analysis of different values of rho (correlation coefficient among observations)
from src.functions.bayesian_inference_functions import correlation_sensitivity

rho_values = [0.00, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
delta = 0.01 
sensitivity = correlation_sensitivity(
    d=df_test["difference"],
    rho_values=rho_values,
    mu_0=0.0,
    tau_0_sq=1**2,
    rope= delta
)

print(sensitivity.round(4))

# ---- ROPE bands ------

# NCV variability threshold 
# Estimate within-dataset standard error
if selected_datasets is None or len(selected_datasets) > 1:
    grouped = df_test.groupby("dataset")[metric_cols[0]]
    within_var = grouped.var().mean()
    n = grouped.count().mean()
else:
    within_var = df_test[metric_cols[0]].var()
    n = len(df_test)

ncv_std = np.sqrt(within_var / n)

# possible costant to multiply
k = 1.0
# k = 1.96 # to represent a possible CI 

delta = k * ncv_std
rope_lower = -delta
rope_upper = delta

# NCV absolute mean difference across all possible combinations
# higher values of ROPE, but it has different meaning
'''
from itertools import combinations
values = df_test[metric_cols[0]].dropna().to_numpy()
differences = [
    abs(x - y)
    for x, y in combinations(values, 2)
]
delta_mean = np.mean(differences)
delta_95 = np.quantile(differences, 0.95)
np.std(differences)

print(delta_mean)
print(delta_95)
plt.figure(figsize=(10, 5))
plt.hist(differences)
'''

# Generate values for the posterior density
posterior = posterior_mu_known_var
mu_n = results_known_var["mu_n"]
t_n = results_known_var["tau_n"]

x = np.linspace(
    mu_n - 4 * t_n,
    mu_n + 4 * t_n,
    1000
)

y = posterior.pdf(x)

# Posterior probability inside ROPE

p_rope = posterior.cdf(rope_upper) - posterior.cdf(rope_lower)

# Plot
plt.figure(figsize=(10, 5))

plt.plot(x, y, label="Posterior")
plt.fill_between(x, y, alpha=0.2)

plt.axvline(mu_n, linestyle="--", label="Posterior mean")
plt.axvline(0, linestyle="--", color="red")

plt.axvspan(
    rope_lower,
    rope_upper,
    alpha=0.15,
    color="green",
    label="ROPE"
)
plt.axvline(rope_lower, linestyle=":", color="green")
plt.axvline(rope_upper, linestyle=":", color="green")


plt.xlabel("Mean difference (OOB - NCV)")
plt.ylabel("Posterior density")
plt.title(f"Posterior distribution | P(ROPE) = {p_rope:.3f}")

plt.legend()
plt.grid(alpha=0.2)
plt.show()




# hierarchical bayesian 
datasets = df_test["dataset"].unique()

Y = np.stack([
    df_test.loc[
        df_test["dataset"] == dataset,
        "difference"
    ].to_numpy()
    for dataset in datasets
])

print(Y.shape)


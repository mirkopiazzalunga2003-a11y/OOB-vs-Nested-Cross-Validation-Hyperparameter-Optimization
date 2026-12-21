import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from IPython.display import display

from rpy2.robjects import r, pandas2ri, globalenv
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

# ---- select which hyperaparameter ----
# hyperparameter = "n_estimators"
# hyperparameter = "max_features"
# hyperparameter = "max_samples"
# hyperparameter = "max_depth"
hyperparameter = "different_combinations"

# ---- select which k fold ---- 
#kfold = "k2"
kfold = "k5"
#kfold = "k10"

# read all the csv 
input_file = f"results/{kfold}/cluster_results_{hyperparameter}/all_metrics{kfold}.csv"
all_metrics = pd.read_csv(input_file)

# output directory 
output_dir = f"charts/{kfold}/{hyperparameter}"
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
#ggplot2 = importr("ggplot2")
#patchwork = importr("patchwork")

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
    library(ggplot2)
    library(pathwork)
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
        aes(ymin = pmax(mean - std, 0), ymax = pmin(mean + std, 1)),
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
# -------------- display dataframes values ----------------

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
        {"selector": "th, td", "props": [("border", "1px solid black")]}]))

# Reshape comput dataframe
comparison_comput = summary_computational.pivot(
    index="metric",
    columns="method",
    values="mean"
)

display(comparison_comput.style.set_table_styles([
        {"selector": "th, td", "props": [("border", "1px solid black")]}]))

# -------------- analysis of a single dataset -------------------
# which dataset ? 
datasets = mean_metrics.loc[:,"dataset"]

# Select dataset
selected_dataset = datasets.iloc[5]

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
from src.functions.hierarchical_bayesian_modeling import fit_hierarchical_model
import arviz as az
from scipy.stats import gaussian_kde
import pickle

# select metric
metric = "MCC"
k_fold = int(kfold[1:])
metric_cols = [
    col for col in all_metrics.columns
    if col.startswith(metric)]

df_test = all_metrics[["dataset"] + metric_cols].copy()
df_test["difference"] = df_test[metric_cols[1]] - df_test[metric_cols[0]]


# ---- bayesian posterior distribution ---- 

idata = fit_hierarchical_model(
    df_test=df_test,
    k_fold=k_fold,
    metric=metric,
    tune=1000,
    name="rho_estimate"
)

# ---- read posterior models already done ---- 
name = "rho_deterministic_better_sampling"
with open(f"results/bayesian_inference/{metric}_k{k_fold}_hierarchical_model_{name}.pkl", "rb") as f:
    idata = pickle.load(f)

# ----- bayesian diagnosis ----

# Summarize posterior estimates and diagnostic to check the convergence 
summary = az.summary(
        idata,
        round_to=4,
        kind="all")
print(summary[["mean","sd","ess_bulk", "ess_tail", "r_hat","mcse_mean"]])

# R_hat better closer to 1, worse going upper 1.01
# ess bulk, number of independent samples in the center of the distribution 
# ess tail, number of independent samples in the tails
# mcse_mean, monte carlo error 

# divergences
print(
    "Divergences:",
    int(idata.sample_stats["diverging"].sum())
)

# Inspect the sampling traces
# also other possibilities at the same time 
az.plot_trace(
    idata,
    var_names=["mu"]
)
plt.tight_layout()
plt.show()

# plot pairs 
az.plot_pair(
    idata,
    var_names=["mu", "tau"],
    visuals={
        "divergence": True,
        "scatter": True,
        "contour":True,
        "credible_interval":True
    },
    marginal=True
)


# ------------posterior predictive check ------------------------

# Compare observed and replicated data
az.plot_ppc_dist(
    idata,
    var_names=["y_obs"],
    num_samples=100
)

plt.tight_layout()
plt.show()
# ------------ HDI ---------------------  

# Posterior predictive samples
pp_samples = idata.posterior_predictive["y_obs"]

# Observed data
y_observed = idata.observed_data["y_obs"].values

# HDI probability levels
hdi_levels = [0.50, 0.80, 0.90, 0.95, 0.99]

results = []
for level in hdi_levels:

    # Calculate pointwise HDI
    hdi = az.hdi(pp_samples, prob=level)

    lower = hdi.isel(ci_bound=0).values
    upper = hdi.isel(ci_bound=1).values

    # Check coverage for each observation
    inside = ((y_observed >= lower) &(y_observed <= upper))

    # Calculate coverage for each dataset
    coverage_dataset = inside.mean(axis=1)

    for i, dataset in enumerate(datasets):
        results.append({
            "dataset": dataset,
            "HDI": level,
            "coverage": coverage_dataset[i]
        })
    # Calculate overall coverage
    results.append({
        "dataset": "Overall",
        "HDI": level,
        "coverage": inside.mean()
    })

df_coverage = pd.DataFrame(results)

# Convert to wide format
df_coverage = df_coverage.pivot(
    index="dataset",
    columns="HDI",
    values="coverage"
)

# Put Overall at the bottom
df_coverage = df_coverage.reindex(["Overall"] + 
     [d for d in datasets if d in df_coverage.index] 
)

# Format as percentages
df_coverage = df_coverage.map(lambda x: f"{x:.2%}")

# these values do not count the possible dependence of observations
print(df_coverage)

# ---- ROPE bands ------

# NCV variability threshold : within-dataset standard error mean
within_var = df_test.groupby("dataset")[metric_cols[0]].var().mean()
number_of_experiments = 50 
ncv_std = np.sqrt(within_var / number_of_experiments)

# possible costant to multiply
k = 1.0
delta = k * ncv_std

# as in the literature
#delta = 0.01

rope_lower = -delta
rope_upper = delta

# ---- Generate values for the posterior density ------------

# Extract posterior samples
posterior_samples = idata.posterior["mu"].values.flatten()

# Estimate posterior density
posterior = gaussian_kde(posterior_samples)

# Generate values for the posterior density
x = np.linspace(
    posterior_samples.min() ,
    posterior_samples.max() ,
    1000
)

y = posterior(x)
# Posterior probability inside ROPE
p_rope = np.mean(
    (posterior_samples >= rope_lower) &
    (posterior_samples <= rope_upper)
)

# Posterior mean
mu_mean = posterior_samples.mean()

# Plot
plt.figure(figsize=(10, 5))

plt.plot(x, y, label="Posterior")
plt.fill_between(x, y, alpha=0.2)

plt.axvline(mu_mean, linestyle="--", label="Posterior mean")
plt.axvline(0, linestyle="--", color="red")
plt.xlim(-0.021,0.021)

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

# ---- ggplot -----
plot_posterior = pd.DataFrame({
    "x": x,
    "density": y
})

p_mu_above_rope = np.mean(posterior_samples > rope_upper)

p_mu_below_rope = np.mean(posterior_samples < rope_lower)

plot_parameters = pd.DataFrame({
    "mu_mean": [mu_mean],
    "rope_lower": [rope_lower],
    "rope_upper": [rope_upper],
    "p_rope": [p_rope],
    "p_mu_above_rope": [p_mu_above_rope],
    "p_mu_below_rope": [p_mu_below_rope]
})


with localconverter(pandas2ri.converter):
    globalenv["plot_posterior"] = pandas2ri.py2rpy(plot_posterior)
    globalenv["plot_parameters"] = pandas2ri.py2rpy(plot_parameters)
r("""

    library(ggplot2)

    ggplot(
        plot_posterior,
        aes(x = x, y = density)
    ) +
        geom_rect(
            data = plot_parameters,
            aes(
                xmin = rope_lower,
                xmax = rope_upper,
                ymin = -Inf,
                ymax = Inf,
                fill = "ROPE"
            ),
            inherit.aes = FALSE,
            alpha = 0.15
        ) +
        geom_area(
            aes(fill = "Posterior"),
            alpha = 0.20
        ) +
        geom_line(
            aes(color = "Posterior"),
            linewidth = 0.9
        ) +
        geom_vline(
            data = plot_parameters,
            aes(
                xintercept = mu_mean,
                linetype = "Posterior mean"
            ),
            color = "#4472C4",
            linewidth = 0.7
        ) +
        geom_vline(
            xintercept = 0,
            linetype = "dashed",
            color = "red",
            linewidth = 0.7
        ) +
        geom_vline(
            data = plot_parameters,
            aes(xintercept = rope_lower),
            color = "#799c6e",
            linetype = "dotted",
            linewidth = 0.7
        ) +
        geom_vline(
            data = plot_parameters,
            aes(xintercept = rope_upper),
            color = "#799c6e",
            linetype = "dotted",
            linewidth = 0.7
        ) +
        scale_fill_manual(
            name = NULL,
            values = c(
                "Posterior" = "#4472C4",
                "ROPE" = "#799c6e"
            ),
            breaks = c("Posterior", "ROPE")
        ) +
        scale_color_manual(
            name = NULL,
            values = c("Posterior" = "#4472C4"),
            guide = "none"
        ) +
        scale_linetype_manual(
            name = NULL,
            values = c("Posterior mean" = "dashed")
        ) +
        labs(
            title = paste0(
                "Posterior distribution | P(ROPE) = ",
                round(plot_parameters$p_rope[1], 3)
            ),
            x = "Mean difference (OOB - NCV)",
            y = "Posterior density"
        ) +
        coord_cartesian(xlim = c(-0.021, 0.021)) +
        theme_minimal() +
        theme(
            legend.position = c(0.02, 0.98),
            legend.justification = c(0, 1),
            legend.background = element_rect(
                fill = "white",
                color = "grey80"
            ),
            legend.title = element_blank()
        )

    ggsave(
        filename = file.path(output_dir, "posterior_rope.png"),
        width = 10,
        height = 5,
        dpi = 300
    )

""")


# Extract posterior samples
mu_i_samples = idata.posterior["mu_i"].values

# Posterior summaries
mean = np.mean(mu_i_samples, axis=(0, 1))
lower = np.quantile(mu_i_samples, 0.025, axis=(0, 1))
upper = np.quantile(mu_i_samples, 0.975, axis=(0, 1))

# Posterior probability of ROPE for each dataset
p_rope_i = np.mean(
    (mu_i_samples >= rope_lower) &
    (mu_i_samples <= rope_upper),
    axis=(0, 1)
)
datasets = df_test["dataset"].unique()
plot_dataset = pd.DataFrame({
    "dataset": datasets,
    "mean": mean,
    "lower": lower,
    "upper": upper,
    "p_rope": p_rope_i
})

with localconverter(pandas2ri.converter):
    globalenv["plot_dataset"] = pandas2ri.py2rpy(plot_dataset)

    globalenv["plot_parameters"] = pandas2ri.py2rpy(
        pd.DataFrame({
            "rope_lower": [rope_lower],
            "rope_upper": [rope_upper]
        })
    )
r("""
    library(ggplot2)
    library(patchwork)

    plot_dataset$dataset <- factor(
        plot_dataset$dataset,
        levels = rev(plot_dataset$dataset)
    )

    p_rope <- ggplot(
        plot_dataset,
        aes(y = dataset, x = 0.5, label = sprintf("%.3f", p_rope))
    ) +
        geom_text(size = 3.5) +
        scale_x_continuous(
            limits = c(0, 1),
            breaks = NULL
        ) +
        labs(
            x = NULL,
            y = NULL,
            title = "P(ROPE)"
        ) +
        theme_minimal() +
        theme(
            plot.title = element_text(
                hjust = 0.5,
                face = "bold",
                size = 10
            ),
            axis.text.y = element_blank(),
            axis.ticks.y = element_blank(),
            panel.grid = element_blank()
        )

    p_forest <- ggplot(
        plot_dataset,
        aes(x = mean, y = dataset)
    ) +
        geom_rect(
            data = plot_parameters,
            aes(
                xmin = rope_lower,
                xmax = rope_upper,
                ymin = -Inf,
                ymax = Inf
            ),
            inherit.aes = FALSE,
            fill = "darkgreen",
            alpha = 0.15
        ) +
        geom_errorbar(
            aes(xmin = lower, xmax = upper),
            orientation = "y",
            width = 0.2
        ) +
        geom_point(size = 2.5) +
        geom_vline(
            xintercept = 0,
            linetype = "dashed",
            color = "red"
        ) +
        geom_vline(
            xintercept = c(
                plot_parameters$rope_lower,
                plot_parameters$rope_upper
            ),
            linetype = "dotted",
            color = "darkgreen"
        ) +
        labs(
            x = "Mean difference (OOB - NCV)",
            y = "Dataset",
            title = "Posterior means by dataset"
        ) +
        theme_minimal() +
        theme(
            plot.title = element_text(
                hjust = 0.5,
                face = "bold"
            )
        )

    p_final <- p_forest + p_rope +
        plot_layout(widths = c(4, 1))

    ggsave(
        filename = file.path(output_dir, "posterior_rope_by_dataset.png"),
        plot = p_final,
        width = 11,
        height = 6,
        dpi = 300
    )
""")


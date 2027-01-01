import os
os.chdir(r"C:\Users\mirko\Desktop\OOB_vs_Nested_Cross_Validation")

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, kendalltau
from rpy2.robjects import r, pandas2ri, globalenv
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

# ------- General settings -------
# define the hyperparameters and its configurations in order as you train the model

# --- features ---
#hyperparameter = "max_features"
#parameter_order = ["log2", "sqrt", "0.1", "0.2", "0.3", "0.5", "0.7", "1.0"]

# --- max samples ---
#hyperparameter = "max_samples"
#parameter_order = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, None]

# --- max deapth ---
#hyperparameter = "max_depth"
#parameter_order = [2, 3, 4, 5, 7, 10, 15, 20, 30,  None]

# --- n_estimators ---
#hyperparameter = "n_estimators"
#parameter_order = [50,100,200,300,400,500,750,1000,1500]

# --- different combinations ---
hyperparameter = "different_combinations"
parameter_order = None

# select which k fold 
#kfold = "k2"
#kfold = "k5"
kfold = "k7"
#kfold = "k10"

# read results 
input_file = f"results/{kfold}/cluster_results_{hyperparameter}/all_configurations{kfold}.csv"
all_config = pd.read_csv(input_file)

# replace Nan with None 
all_config = all_config.replace({np.nan: None})

# output for charts
output_dir = f"charts/{kfold}/{hyperparameter}"
os.makedirs(output_dir, exist_ok=True)
globalenv["output_dir"] = output_dir

df = all_config.copy()

# considering metrics 
ncv_col = "mean_training_mcc_ncv"
oob_col = "oob_training_mcc_oob"
parameter_ncv_col = f"{hyperparameter}_ncv"
parameter_oob_col = f"{hyperparameter}_oob"

# ------- Spearman rho and Kendall tau -------

# groupe based on 
group_columns = ["dataset", "experiment", "fold"]

# rank the configurations
df["rank_ncv"] = df.groupby(group_columns)[ncv_col].rank(ascending=False, method="average")
df["rank_oob"] = df.groupby(group_columns)[oob_col].rank(ascending=False, method="average")

# calculate metrics for each group
def compare_rankings(group):
    return pd.Series({
        "spearman_rho": spearmanr(group["rank_ncv"], group["rank_oob"]).statistic,
        "kendall_tau": kendalltau(group["rank_ncv"], group["rank_oob"]).statistic
    })

results_fold = df.groupby(group_columns).apply(compare_rankings).reset_index()

results_dataset = (
    results_fold.groupby("dataset")
    .agg(
        mean_spearman=("spearman_rho", "mean"),
        std_spearman=("spearman_rho", "std"),
        mean_kendall=("kendall_tau", "mean"),
        std_kendall=("kendall_tau", "std"),
        n_groups=("spearman_rho", "count")
    ).reset_index())

# print results
print("\nOVERALL RESULTS")
print(results_fold[["spearman_rho", "kendall_tau"]].describe())

print("\nSpearman by dataset:")
print(results_fold.groupby("dataset")["spearman_rho"].agg(["min", "median", "mean", "max"]))

print("\nKendall by dataset:")
print(results_fold.groupby("dataset")["kendall_tau"].agg(["min", "median", "mean", "max"]))


# ------- Ranking agreement plots -------

# prepar data for plot
plot_data = results_fold[["dataset", "spearman_rho", "kendall_tau"]].melt(
    id_vars="dataset", var_name="metric", value_name="value"
).dropna(subset=["value"])

# this change the order of plot, it doesn't follow the order of the next datasets
# dataset_order = results_dataset.sort_values("mean_spearman")["dataset"].tolist()

# overall data
overall = plot_data.copy()
overall["dataset_plot"] = "Overall"
plot_data["dataset_plot"] = plot_data["dataset"]
plot_data = pd.concat([overall, plot_data], ignore_index=True)

# add dataframe to r environment
with localconverter(pandas2ri.converter):
    globalenv["plot_data"] = pandas2ri.py2rpy(plot_data)
    globalenv["dataset_order"] = pandas2ri.py2rpy(pd.DataFrame({"dataset": results_dataset["dataset"].tolist()}))

# r libraries
ggplot2 = importr("ggplot2")
patchwork = importr("patchwork")

# r plot
r("""
    library(ggplot2)
    plot_data$dataset_plot <- factor(plot_data$dataset_plot,
        levels = c("Overall", " ", dataset_order$dataset))

    plot_data$metric <- factor(plot_data$metric,
        levels = c("spearman_rho", "kendall_tau"),
        labels = c("Spearman rho", "Kendall tau"))

    p <- ggplot(plot_data, aes(x = dataset_plot, y = value)) +
        geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
        geom_boxplot(outlier.shape = NA, fill = "#4472C4", alpha = 0.6, width = 0.6) +
        geom_jitter(
            data = plot_data[plot_data$dataset_plot != "Overall", ],
            width = 0.15, height = 0, alpha = 0.15, size = 0.6
        ) +
        facet_grid(metric ~ .) +
        scale_x_discrete(drop = FALSE) +
        scale_y_continuous(breaks = seq(-1, 1, by = 0.25)) +
        coord_cartesian(ylim = c(-1, 1)) +
        labs(
            title = "Agreement between OOB and NCV rankings",
            x = "Dataset", y = "Rank correlation"
        ) +
        theme_minimal() +
        theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
            strip.text.y = element_text(face = "bold")
        )

    ggsave(
        filename = file.path(output_dir, "ranking_agreement.png"),
        plot = p,
        width = 12, height = 8, dpi = 300
)
""")

# ------- Estimation bias by hyperparameter -------

if parameter_order is not None and len(parameter_order) > 0:
    # calculate the bias as ncv - oob
    bias_df = df.copy()
    bias_df["bias"] = bias_df[ncv_col] - bias_df[oob_col]

    # statistics grouped by datasets, configuration
    bias_summary = (
        bias_df.groupby(["dataset", parameter_ncv_col], dropna=False)["bias"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # str values for the parameters
    bias_summary["parameter_value"] = bias_summary[parameter_ncv_col].astype(str)

    # use only unique values and convert this pd Series into a list
    parameter_order_used = bias_summary["parameter_value"].drop_duplicates().tolist()

    # add df into r environemnt
    with localconverter(pandas2ri.converter):
        globalenv["bias_summary"] = pandas2ri.py2rpy(bias_summary)
        globalenv["parameter_order"] = pandas2ri.py2rpy(
            pd.DataFrame({"parameter_value": parameter_order_used})
        )

    # r plot
    r("""
        library(ggplot2)
        bias_summary$parameter_value <- factor(
            bias_summary$parameter_value,
            levels = parameter_order$parameter_value,
            ordered = TRUE
        )

        p_bias <- ggplot(bias_summary,
            aes(x = parameter_value, y = mean,
                        colour = dataset, group = dataset)) +
            geom_line(linewidth = 0.8) +
            geom_point(size = 2) +
            geom_hline(yintercept = 0, linetype = "dashed", colour = "black") +
            labs(
                title = paste("Mean training MCC bias by", "HYPERPARAMETER"),
                x = "HYPERPARAMETER",
                y = "Mean bias (NCV - OOB)",
                colour = "Dataset"
            ) +
            theme_minimal()

        ggsave(
            filename = file.path(output_dir, "mean_bias_by_dataset.png"),
            plot = p_bias,
            width = 11, height = 6, dpi = 300
        )
    """)

# ------- Selection regret -------
# group based on dataset,experiment,fold
best_oob_idx = df.groupby(group_columns)[oob_col].idxmax()
best_ncv_idx = df.groupby(group_columns)[ncv_col].idxmax()

best_oob = df.loc[best_oob_idx].copy()
best_ncv = df.loc[best_ncv_idx].copy()

oob_selection_performance = best_oob[
    group_columns + [ncv_col]
].rename(columns={ncv_col: "ncv_mcc_at_oob_selection"})

best_ncv_performance = (
    df.groupby(group_columns)[ncv_col]
    .max()
    .reset_index(name="best_ncv_mcc")
)

regret_df = oob_selection_performance.merge(best_ncv_performance, on=group_columns)

regret_df["selection_regret"] = (
    regret_df["best_ncv_mcc"] - regret_df["ncv_mcc_at_oob_selection"]
)

regret_summary = (
    regret_df.groupby("dataset")["selection_regret"]
    .agg(["mean", "std", "median", "max"])
    .reset_index()
)

print("\nSELECTION REGRET")
print(regret_summary)

# ------- Selection regret plot data -------

plot_regret = regret_df[["dataset", "selection_regret"]].dropna().copy()

overall = plot_regret.copy()
overall["dataset_plot"] = "Overall"

plot_regret["dataset_plot"] = plot_regret["dataset"]

plot_regret = pd.concat([overall, plot_regret], ignore_index=True)

with localconverter(pandas2ri.converter):
    globalenv["plot_regret"] = pandas2ri.py2rpy(plot_regret)
    globalenv["dataset_order"] = pandas2ri.py2rpy(
        pd.DataFrame({"dataset": df["dataset"].drop_duplicates().tolist()})
    )

# Selection regret boxplot

r("""
    library(ggplot2)
    plot_regret$dataset_plot <- factor(
        plot_regret$dataset_plot,
        levels = c("Overall", " ", dataset_order$dataset)
    )

    p_regret <- ggplot(
        plot_regret,
        aes(x = dataset_plot, y = selection_regret)
    ) +
        geom_boxplot(
            outlier.shape = NA,
            fill = "#4472C4",
            alpha = 0.6,
            width = 0.6
        ) +
        geom_jitter(
            data = plot_regret[plot_regret$dataset_plot != "Overall", ],
            width = 0.15,
            height = 0,
            alpha = 0.15,
            size = 0.6
        ) +
        scale_x_discrete(drop = FALSE) +
        scale_y_continuous(
            breaks = scales::pretty_breaks(n = 8)
        ) +
        coord_cartesian(ylim = c(0, NA)) +
        labs(
            title = "Selection regret across datasets",
            x = "Dataset",
            y = "Selection regret (MCC)"
        ) +
        theme_minimal() +
        theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.text.x = element_text(angle = 45, hjust = 1, size = 9)
        )

    ggsave(
        filename = file.path(output_dir, "selection_regret.png"),
        plot = p_regret,
        width = 12,
        height = 7,
        dpi = 300
    )
""")

# ------- Top-1 agreement -------
# how many times the same configuration has been chosen?
if parameter_order is not None and len(parameter_order) > 0:
    selection_df = best_oob[
        group_columns + ["configuration_oob", parameter_oob_col]
    ].merge(
        best_ncv[group_columns + ["configuration_ncv", parameter_ncv_col]],
        on=group_columns,
        suffixes=("_oob", "_ncv")
    )

    selection_df["top1_agreement"] = (
        selection_df["configuration_oob"] == selection_df["configuration_ncv"]
    )

    agreement_summary = (
        selection_df.groupby("dataset")["top1_agreement"]
        .agg(["mean", "sum", "count"])
        .reset_index()
    )

    print("\nTOP-1 AGREEMENT")
    print(agreement_summary)

# it might be usefull understand the stability of the configurations 

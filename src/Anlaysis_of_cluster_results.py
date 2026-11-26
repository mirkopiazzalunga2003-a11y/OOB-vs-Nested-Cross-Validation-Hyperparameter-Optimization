import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\OOB_vs_Nested_Cross_Validation")

import pandas as pd
from IPython.display import display

from rpy2.robjects import r, pandas2ri, globalenv
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

# read all the csv 
all_metrics = pd.read_csv("results\\cluster_results_features\\all_metrics.csv")

mean_metrics = (
    all_metrics
    .drop(columns="experiment")
    .groupby("dataset")
    .mean(numeric_only=True)
    .reset_index()
)
# ------------------- Metrics estimation --------------------------

# Select performance metrics, excluding computational metrics
excluded = ["energy_wh", "emissions_g_co2eq", "duration_s"]

metric_cols = [
    col for col in mean_metrics.columns
    if col.endswith(("_ncv", "_oob"))
    and not any(x in col.lower() for x in excluded)
]

# Convert data to long format
plot_data = mean_metrics[["dataset"] + metric_cols].melt(
    id_vars="dataset",
    var_name="metric_method",
    value_name="value"
)

plot_data[["metric", "method"]] = plot_data["metric_method"].str.rsplit(
    "_", n=1, expand=True
)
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


# Transfer summary data to R
with localconverter(pandas2ri.converter):
    globalenv["summary_data"] = pandas2ri.py2rpy(summary_data)

# Generate a single grouped bar plot
r("""
    # Define output directory
    output_dir <- "charts"

    if (!dir.exists(output_dir)) {
        dir.create(output_dir, recursive = TRUE)
    }

    p <- ggplot2::ggplot(
        summary_data,
        ggplot2::aes(x = metric, y = mean, fill = method)
    ) +
    ggplot2::geom_col(
        position = ggplot2::position_dodge(width = 0.8),
        width = 0.7
    ) +
    ggplot2::geom_errorbar(
        ggplot2::aes(ymin = mean - std, ymax = mean + std),
        position = ggplot2::position_dodge(width = 0.8),
        width = 0.2
    ) +

    # add this row to have values
    #ggplot2::geom_text( ggplot2::aes(label = sprintf("%.4f", mean)),position = ggplot2::position_dodge(width = 0.8),vjust = -0.6,size = 2.8) +
    
    ggplot2::scale_y_continuous(
        limits = c(0, 1),
        breaks = seq(0, 1, by = 0.2),
        expand = ggplot2::expansion(mult = c(0, 0.12))
    ) +
    ggplot2::scale_fill_manual(
        values = c("NCV" = "#4472C4", "OOB" = "#ED7D31"),
        name = "Method"
    ) +
    ggplot2::labs(
        x = "Performance metric",
        y = "Mean ± SD across datasets"
    ) +
    ggplot2::theme_minimal() +
    ggplot2::theme(
        legend.position = "bottom",
        axis.text.x = ggplot2::element_text(
            angle = 35,
            hjust = 1
        )
    )
    ggplot2::ggsave(
        filename = file.path(output_dir,"all_metrics.png"),
        plot = p,
        width = 12,
        height = 6,
        dpi = 300
    )

""")

# plot for comutational metrics 
computational_metrics = [
    "energy_wh",
    "emissions_g_co2eq",
    "duration_s"
]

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

# computational metrics chart 
r("""
    # Define output directory
    output_dir <- "charts"

    if (!dir.exists(output_dir)) {
        dir.create(output_dir, recursive = TRUE)
    }

    metrics <- c(
        "energy_wh",
        "emissions_g_co2eq",
        "duration_s"
    )

    for (metric_name in metrics) {

        plot_data <- subset(
            summary_computational,
            metric == metric_name
        )

        p <- ggplot2::ggplot(
            plot_data,
            ggplot2::aes(
                x = method,
                y = mean,
                fill = method
            )
        ) +
        ggplot2::geom_col(width = 0.6) +
        ggplot2::geom_errorbar(
            ggplot2::aes(
                ymin = pmax(mean - std, 0),
                ymax = mean + std
            ),
            width = 0.2
        ) +
        ggplot2::geom_text(
            ggplot2::aes(
                label = sprintf("%.4f", mean)
            ),
            vjust = -0.6,
            size = 3
        ) +
        ggplot2::scale_fill_manual(
            values = c(
                "NCV" = "#4472C4",
                "OOB" = "#ED7D31"
            )
        ) +
        ggplot2::labs(
            x = "Method",
            y = metric_name,
            title = metric_name
        ) +
        ggplot2::theme_minimal() +
        ggplot2::theme(
            legend.position = "none"
        )

        # Save combined plot
        ggplot2::ggsave(
        filename = file.path(output_dir, paste0(metric_name, ".png")),
        plot = p,
        width = 6,
        height = 4,
        dpi = 300
    )
    }
""")


# combined chart 
r("""
    library(ggplot2)
    library(patchwork)

    # Define output directory
    output_dir <- "charts"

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
        aes(ymin = mean - std, ymax = mean + std),
        position = position_dodge(width = 0.8),
        width = 0.2
    ) +
    geom_text(
        aes(label = sprintf("%.4f", mean)),
        position = position_dodge(width = 0.8),
        vjust = -0.6,
        size = 2.8
    ) +
    scale_y_continuous(
        limits = c(0, 1),
        breaks = seq(0, 1, by = 0.2),
        expand = expansion(mult = c(0, 0.12))
    ) +
    scale_fill_manual(
        values = c("NCV" = "#4472C4", "OOB" = "#ED7D31"),
        name = "Method"
    ) +
    labs(
        x = "Performance metric",
        y = "Mean ± SD across datasets"
    ) +
    theme_minimal() +
    theme(
        legend.position = "bottom",
        axis.text.x = element_text(angle = 35, hjust = 1)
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
            width = 0.2
        ) +
        geom_text(
            aes(label = sprintf("%.4f", mean)),
            vjust = -0.6,
            size = 3
        ) +
        scale_fill_manual(
            values = c("NCV" = "#4472C4", "OOB" = "#ED7D31")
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


    # Create the three computational plots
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


    # Combine all four plots
    combined_plot <- (
        p /
        (p_energy | p_emissions | p_duration)
    ) +
    plot_layout(
        heights = c(2, 1)
    )

    # Save the final image
    ggsave(
        filename = file.path(output_dir, "combined_metrics.png"),
        plot = combined_plot,
        width = 14,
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


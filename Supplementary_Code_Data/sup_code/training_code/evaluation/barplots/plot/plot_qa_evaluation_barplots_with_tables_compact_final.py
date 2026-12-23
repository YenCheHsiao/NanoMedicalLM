#!/usr/bin/env python3
"""
Create compact bar plots with 95% bootstrap confidence intervals and embedded
numerical tables for the designed medical language model.

Required summary JSON files:

1. combined_qa_evaluation_metric_bootstrap_summary.json
   - Level 1: original training QA pairs (memorization)
2. merged_rephraseqa_metric_bootstrap_summary.json
   - Level 2: rephrased versions of training questions
3. val_direct_cot_combined_metric_summary.json
   - Level 3: similar QA pairs that were not used for training
4. three_evaluation_files_separate_metric_summary.json
   - Gold-standard OOD comparison with BioGPT

Run:

    python plot_qa_evaluation_barplots_with_tables_compact_final.py

Place this script beside the four summary JSON files. The script also checks
an ``upload`` subdirectory.

Generated figures:

    plot1_training_qa_evaluation.png/.pdf
    plot2_rephrased_qa_evaluation.png/.pdf
    plot3_similar_unseen_qa_evaluation.png/.pdf
    plot4_goldstandard_ood_evaluation.png/.pdf
    plot5_three_level_capability_comparison.png/.pdf

The fifth figure is a grouped bar plot comparing the same designed model at
three evaluation levels:

    Level 1: original training QA pairs
    Level 2: rephrased training questions
    Level 3: similar unseen validation QA pairs
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "evaluation_barplots"

TRAINING_SUMMARY = "combined_qa_evaluation_metric_bootstrap_summary.json"
REPHRASED_SUMMARY = "merged_rephraseqa_metric_bootstrap_summary.json"
VALIDATION_SUMMARY = "val_direct_cot_combined_metric_summary.json"
OOD_SUMMARY = "three_evaluation_files_separate_metric_summary.json"

# Only these three metrics are plotted.
METRIC_ORDER = (
    "answer_correctness",
    "english_usage",
    "grammar",
)

METRIC_LABELS = {
    "answer_correctness": "Answer\naccuracy",
    "english_usage": "English\ncorrectness",
    "grammar": "Grammar\ncorrectness",
}

METRIC_TABLE_LABELS = {
    "answer_correctness": "Answer accuracy",
    "english_usage": "English correctness",
    "grammar": "Grammar correctness",
}

# Combined Direct-QA and CoT-QA record used for Levels 1 and 3.
COMBINED_DATASET_NAME = "Combined Direct QA + CoT QA"

# Full capability names shown in the combined-figure legend.
# Explicit line breaks keep each entry compact and readable.
LEVEL_LABELS = (
    "Level 1: Training-set\nQA memorization",
    "Level 2: Paraphrase\ngeneralization",
    "Level 3: Knowledge-based\ngeneralization to unseen QA",
)

# The legend already defines each capability, so the table uses short row
# labels to avoid repeating long text and to improve readability.
LEVEL_TABLE_LABELS = (
    "Level 1",
    "Level 2",
    "Level 3",
)

# Map the three OOD filenames to concise labels and impose the desired order.
OOD_MODEL_ORDER = (
    "evaluated_Custom_keyword_eval_outputs_step_28516.json",
    "evaluated_Alldata_custom_keyword_eval_outputs_step_149040.json",
    "evaluated_Biogpt_outputs_10_Goldstandard.json",
)

OOD_MODEL_LABELS = {
    "evaluated_Custom_keyword_eval_outputs_step_28516.json": "Designed: train",
    "evaluated_Alldata_custom_keyword_eval_outputs_step_149040.json": (
        "Designed: train + val"
    ),
    "evaluated_Biogpt_outputs_10_Goldstandard.json": "BioGPT",
}

# Compact figure dimensions; increase only when required by a journal template.
SINGLE_FIGSIZE = (4.7, 4.65)
GROUPED_FIGSIZE = (7.0, 5.35)
THREE_LEVEL_FIGSIZE = (7.2, 5.25)
DPI = 400

# Large fonts relative to the compact figure size.
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    }
)


# -----------------------------------------------------------------------------
# Input helpers
# -----------------------------------------------------------------------------


def resolve_file(filename: str) -> Path:
    """Find an input beside the script or in an upload subdirectory."""
    candidates = (
        SCRIPT_DIR / filename,
        SCRIPT_DIR / "upload" / filename,
    )
    for path in candidates:
        if path.is_file():
            return path

    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find {filename!r}. Checked:\n{checked}\n"
        "Run the analysis scripts first and place their JSON summary files "
        "beside this plotting script."
    )


def load_json(filename: str) -> dict[str, Any]:
    path = resolve_file(filename)
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top-level JSON value must be an object.")
    return data


def extract_metric_record(
    records: list[dict[str, Any]],
    metric: str,
) -> dict[str, Any]:
    matches = [record for record in records if record.get("metric") == metric]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one plotting record for metric {metric!r}, "
            f"but found {len(matches)}."
        )
    return matches[0]


def select_dataset_records(
    summary: dict[str, Any],
    dataset_name: str,
    summary_filename: str,
) -> list[dict[str, Any]]:
    """Select one dataset from a summary's flat plotting_records table."""
    plotting_records = summary.get("plotting_records", [])
    if not isinstance(plotting_records, list):
        raise ValueError(f"{summary_filename}: plotting_records must be a list.")

    selected = [
        record
        for record in plotting_records
        if record.get("dataset") == dataset_name
    ]
    if not selected:
        raise ValueError(
            f"Could not find dataset {dataset_name!r} in {summary_filename}."
        )
    return selected


def percentage_values(record: dict[str, Any]) -> tuple[float, float, float]:
    """Return estimate, lower CI, and upper CI in percentage units.

    The earlier analysis scripts use score_1_percentage/score_1_rate, whereas
    the validation analysis script uses average_percentage/average. Both
    formats are supported.
    """
    estimate = record.get("score_1_percentage")
    if estimate is None:
        estimate = record.get("average_percentage")

    lower = record.get("ci_lower_percentage")
    upper = record.get("ci_upper_percentage")

    # Fallbacks for summaries that store proportions but not percentages.
    if estimate is None and record.get("score_1_rate") is not None:
        estimate = 100.0 * float(record["score_1_rate"])
    if estimate is None and record.get("average") is not None:
        estimate = 100.0 * float(record["average"])
    if lower is None and record.get("ci_lower") is not None:
        lower = 100.0 * float(record["ci_lower"])
    if upper is None and record.get("ci_upper") is not None:
        upper = 100.0 * float(record["ci_upper"])

    if estimate is None or lower is None or upper is None:
        raise ValueError(
            "A plotted record is missing an accuracy/correctness estimate "
            "or its confidence interval."
        )

    return float(estimate), float(lower), float(upper)


def get_total_records(records: list[dict[str, Any]]) -> int:
    """Return the common total_records value for a dataset's metric records."""
    values = {
        int(record["total_records"])
        for record in records
        if record.get("total_records") is not None
    }
    if len(values) != 1:
        raise ValueError(
            "Expected one common total_records value for the selected dataset, "
            f"but found {sorted(values)}."
        )
    return values.pop()


def asymmetric_errors(
    estimates: np.ndarray,
    lowers: np.ndarray,
    uppers: np.ndarray,
) -> np.ndarray:
    """Convert lower/upper confidence limits to matplotlib error lengths."""
    return np.vstack((estimates - lowers, uppers - estimates))


def format_cell(estimate: float, lower: float, upper: float) -> str:
    """Format a table cell as estimate followed by its confidence interval."""
    return f"{estimate:.2f}\n[{lower:.2f}, {upper:.2f}]"


# -----------------------------------------------------------------------------
# Styling helpers
# -----------------------------------------------------------------------------


def style_metric_axis(ax: plt.Axes, title: str, ylim_top: float = 110.0) -> None:
    ax.set_title(title, pad=7, weight="bold")
    ax.set_ylabel("Correctness (%)", weight="bold")
    ax.set_ylim(0, ylim_top)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_bar_labels(
    ax: plt.Axes,
    bars: Any,
    upper_limits: np.ndarray,
    fontsize: float = 9.5,
    maximum_y: float = 106.5,
) -> None:
    for bar, upper in zip(bars, upper_limits):
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(float(upper) + 1.8, maximum_y),
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            weight="bold",
        )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Single-dataset plots: one model and three metrics
# -----------------------------------------------------------------------------


def plot_single_dataset(
    records: list[dict[str, Any]],
    title: str,
    output_stem: str,
    model_label: str,
) -> list[dict[str, Any]]:
    selected = [extract_metric_record(records, metric) for metric in METRIC_ORDER]
    values = np.array([percentage_values(record) for record in selected])
    estimates = values[:, 0]
    lowers = values[:, 1]
    uppers = values[:, 2]
    errors = asymmetric_errors(estimates, lowers, uppers)
    total_records = get_total_records(records)

    fig = plt.figure(figsize=SINGLE_FIGSIZE)
    grid = fig.add_gridspec(2, 1, height_ratios=(3.0, 1.25), hspace=0.30)
    ax = fig.add_subplot(grid[0])
    table_ax = fig.add_subplot(grid[1])
    table_ax.axis("off")

    x = np.arange(len(METRIC_ORDER))
    bars = ax.bar(
        x,
        estimates,
        width=0.58,
        yerr=errors,
        capsize=5,
        edgecolor="black",
        linewidth=1.2,
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
    )
    ax.set_xticks(x, [METRIC_LABELS[metric] for metric in METRIC_ORDER])
    style_metric_axis(ax, title)
    add_bar_labels(ax, bars, uppers)

    cell_text = [
        [
            METRIC_TABLE_LABELS[metric],
            f"{estimate:.2f}",
            f"{lower:.2f}-{upper:.2f}",
        ]
        for metric, estimate, lower, upper in zip(
            METRIC_ORDER, estimates, lowers, uppers
        )
    ]
    table = table_ax.table(
        cellText=cell_text,
        colLabels=("Metric", "Score\n(%)", "95% bootstrap CI\n(%)"),
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=(0.42, 0.22, 0.36),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    table.scale(1.0, 1.32)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_text_props(weight="bold")

    table_ax.text(
        0.5,
        -0.13,
        f"N = {total_records:,} evaluated responses.",
        ha="center",
        va="top",
        fontsize=8.2,
        transform=table_ax.transAxes,
    )

    save_figure(fig, output_stem)

    return [
        {
            "plot": output_stem,
            "model": model_label,
            "sample_size": total_records,
            "metric": metric,
            "metric_label": METRIC_TABLE_LABELS[metric],
            "score_percentage": estimate,
            "ci_lower_percentage": lower,
            "ci_upper_percentage": upper,
        }
        for metric, estimate, lower, upper in zip(
            METRIC_ORDER, estimates, lowers, uppers
        )
    ]


# -----------------------------------------------------------------------------
# Generic grouped plot: several datasets/models and three metrics
# -----------------------------------------------------------------------------


def plot_grouped_datasets(
    datasets: Sequence[tuple[str, str, list[dict[str, Any]]]],
    title: str,
    output_stem: str,
    first_column_label: str,
    table_labels: Sequence[str] | None = None,
    separate_legend_row: bool = False,
) -> list[dict[str, Any]]:
    """Plot three metrics for several datasets or models.

    Each dataset tuple contains:
        (legend label, CSV/model label, plotting records)
    """
    if len(datasets) < 2:
        raise ValueError("A grouped plot requires at least two datasets.")

    number_of_datasets = len(datasets)
    number_of_metrics = len(METRIC_ORDER)
    estimates = np.zeros((number_of_datasets, number_of_metrics))
    lowers = np.zeros_like(estimates)
    uppers = np.zeros_like(estimates)
    sample_sizes: list[int] = []

    csv_rows: list[dict[str, Any]] = []
    for dataset_index, (legend_label, csv_label, records) in enumerate(datasets):
        total_records = get_total_records(records)
        sample_sizes.append(total_records)
        for metric_index, metric in enumerate(METRIC_ORDER):
            record = extract_metric_record(records, metric)
            estimate, lower, upper = percentage_values(record)
            estimates[dataset_index, metric_index] = estimate
            lowers[dataset_index, metric_index] = lower
            uppers[dataset_index, metric_index] = upper
            csv_rows.append(
                {
                    "plot": output_stem,
                    "model": csv_label,
                    "sample_size": total_records,
                    "metric": metric,
                    "metric_label": METRIC_TABLE_LABELS[metric],
                    "score_percentage": estimate,
                    "ci_lower_percentage": lower,
                    "ci_upper_percentage": upper,
                }
            )

    if separate_legend_row:
        # Reserve space above the plotting axes for a figure-level legend.
        # This keeps the full capability names at the top, directly below
        # the title, without covering the bars or their numerical labels.
        fig = plt.figure(figsize=THREE_LEVEL_FIGSIZE)
        grid = fig.add_gridspec(
            2,
            1,
            height_ratios=(3.25, 1.45),
            hspace=0.20,
            top=0.84,
            bottom=0.07,
            left=0.12,
            right=0.98,
        )
        ax = fig.add_subplot(grid[0])
        legend_ax = None
        table_ax = fig.add_subplot(grid[1])
    else:
        fig = plt.figure(figsize=GROUPED_FIGSIZE)
        grid = fig.add_gridspec(
            2,
            1,
            height_ratios=(3.25, 1.55),
            hspace=0.18,
            top=0.86,
            bottom=0.07,
            left=0.12,
            right=0.98,
        )
        ax = fig.add_subplot(grid[0])
        legend_ax = None
        table_ax = fig.add_subplot(grid[1])

    table_ax.axis("off")

    x = np.arange(number_of_metrics)
    group_width = 0.78
    bar_width = group_width / number_of_datasets
    hatches = ("", "//", "xx", "..", "\\\\")

    for dataset_index, (legend_label, _, _) in enumerate(datasets):
        positions = (
            x
            - group_width / 2
            + bar_width / 2
            + dataset_index * bar_width
        )
        dataset_estimates = estimates[dataset_index]
        dataset_lowers = lowers[dataset_index]
        dataset_uppers = uppers[dataset_index]
        errors = asymmetric_errors(
            dataset_estimates,
            dataset_lowers,
            dataset_uppers,
        )

        bars = ax.bar(
            positions,
            dataset_estimates,
            width=bar_width,
            yerr=errors,
            capsize=3.5,
            edgecolor="black",
            linewidth=1.0,
            hatch=hatches[dataset_index % len(hatches)],
            label=legend_label,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
        )
        add_bar_labels(
            ax,
            bars,
            dataset_uppers,
            fontsize=8.0,
            maximum_y=106.0,
        )

    ax.set_xticks(x, [METRIC_LABELS[metric] for metric in METRIC_ORDER])
    style_metric_axis(ax, "", ylim_top=110.0)
    fig.suptitle(title, y=0.975, fontsize=13.5, weight="bold")

    if separate_legend_row:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.905),
            frameon=False,
            ncol=number_of_datasets,
            columnspacing=1.15,
            handlelength=1.35,
            handletextpad=0.34,
            borderaxespad=0.0,
            fontsize=8.6,
        )
        for text in fig.legends[-1].get_texts():
            text.set_linespacing(1.05)
    else:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.085),
            frameon=False,
            ncol=number_of_datasets,
            columnspacing=2.0,
            handlelength=1.8,
            handletextpad=0.50,
            borderaxespad=0.0,
            fontsize=9.2,
        )

    if table_labels is None:
        table_labels = [csv_label for _, csv_label, _ in datasets]
    if len(table_labels) != number_of_datasets:
        raise ValueError("table_labels must match the number of datasets.")

    table_cell_text = []
    for dataset_index, table_label in enumerate(table_labels):
        row = [f"{table_label}\n(N={sample_sizes[dataset_index]:,})"]
        for metric_index in range(number_of_metrics):
            row.append(
                format_cell(
                    estimates[dataset_index, metric_index],
                    lowers[dataset_index, metric_index],
                    uppers[dataset_index, metric_index],
                )
            )
        table_cell_text.append(row)

    table = table_ax.table(
        cellText=table_cell_text,
        colLabels=(
            first_column_label,
            "Answer\naccuracy",
            "English\ncorrectness",
            "Grammar\ncorrectness",
        ),
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=(0.25, 0.25, 0.25, 0.25),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.0)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_height(0.20)
            cell.set_text_props(weight="bold")
        else:
            cell.set_height(0.22)
            if _ == 0:
                cell.set_text_props(weight="bold")

    table_ax.text(
        0.5,
        -0.10,
        "Each metric cell: score (%) [95% bootstrap CI].",
        ha="center",
        va="top",
        fontsize=8.2,
        transform=table_ax.transAxes,
    )

    save_figure(fig, output_stem)
    return csv_rows


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    training_summary = load_json(TRAINING_SUMMARY)
    rephrased_summary = load_json(REPHRASED_SUMMARY)
    validation_summary = load_json(VALIDATION_SUMMARY)
    ood_summary = load_json(OOD_SUMMARY)

    # Level 1: the model is evaluated on QA pairs included in training.
    training_records = select_dataset_records(
        training_summary,
        COMBINED_DATASET_NAME,
        TRAINING_SUMMARY,
    )

    # Level 2: the same answers are required, but the training questions are
    # rephrased. This summary contains only one dataset.
    rephrased_records = rephrased_summary.get("plotting_records", [])
    if not isinstance(rephrased_records, list) or not rephrased_records:
        raise ValueError(f"No plotting_records found in {REPHRASED_SUMMARY}.")

    # Level 3: Direct-QA and CoT-QA validation pairs are combined by record
    # count. These QA pairs were not used for model training but follow a
    # similar generation procedure and task format.
    validation_records = select_dataset_records(
        validation_summary,
        COMBINED_DATASET_NAME,
        VALIDATION_SUMMARY,
    )

    # Separate Gold-standard OOD comparison.
    ood_records = ood_summary.get("plotting_records", [])
    if not isinstance(ood_records, list) or not ood_records:
        raise ValueError(f"No plotting_records found in {OOD_SUMMARY}.")

    records_by_ood_dataset: dict[str, list[dict[str, Any]]] = {}
    for record in ood_records:
        dataset = record.get("dataset")
        if not isinstance(dataset, str):
            raise ValueError("An OOD plotting record has no valid dataset name.")
        records_by_ood_dataset.setdefault(dataset, []).append(record)

    missing_ood = [
        dataset_name
        for dataset_name in OOD_MODEL_ORDER
        if dataset_name not in records_by_ood_dataset
    ]
    if missing_ood:
        raise ValueError(f"Missing OOD dataset(s): {missing_ood}")

    all_csv_rows: list[dict[str, Any]] = []

    all_csv_rows.extend(
        plot_single_dataset(
            records=training_records,
            title="Level 1: Memorization on training QA pairs",
            output_stem="plot1_training_qa_evaluation",
            model_label="Designed model - Level 1 training QA",
        )
    )

    all_csv_rows.extend(
        plot_single_dataset(
            records=rephrased_records,
            title="Level 2: Generalization to rephrased training QA",
            output_stem="plot2_rephrased_qa_evaluation",
            model_label="Designed model - Level 2 rephrased QA",
        )
    )

    all_csv_rows.extend(
        plot_single_dataset(
            records=validation_records,
            title="Level 3: Generalization to similar unseen QA",
            output_stem="plot3_similar_unseen_qa_evaluation",
            model_label="Designed model - Level 3 validation QA",
        )
    )

    ood_datasets = [
        (
            OOD_MODEL_LABELS[dataset_name],
            OOD_MODEL_LABELS[dataset_name],
            records_by_ood_dataset[dataset_name],
        )
        for dataset_name in OOD_MODEL_ORDER
    ]
    all_csv_rows.extend(
        plot_grouped_datasets(
            datasets=ood_datasets,
            title="Gold-standard medical QA (OOD)",
            output_stem="plot4_goldstandard_ood_evaluation",
            first_column_label="Model",
            table_labels=[
                OOD_MODEL_LABELS[name] for name in OOD_MODEL_ORDER
            ],
        )
    )

    # Combined comparison of the first three LM capability levels.
    level_datasets = (
        (
            LEVEL_LABELS[0],
            LEVEL_TABLE_LABELS[0],
            training_records,
        ),
        (
            LEVEL_LABELS[1],
            LEVEL_TABLE_LABELS[1],
            rephrased_records,
        ),
        (
            LEVEL_LABELS[2],
            LEVEL_TABLE_LABELS[2],
            validation_records,
        ),
    )
    all_csv_rows.extend(
        plot_grouped_datasets(
            datasets=level_datasets,
            title="Three Levels of Language-Model Capability in Medical QA",
            output_stem="plot5_three_level_capability_comparison",
            first_column_label="Capability",
            table_labels=LEVEL_TABLE_LABELS,
            separate_legend_row=True,
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "plotted_evaluation_metrics.csv"
    fieldnames = (
        "plot",
        "model",
        "sample_size",
        "metric",
        "metric_label",
        "score_percentage",
        "ci_lower_percentage",
        "ci_upper_percentage",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_csv_rows)

    print(f"Saved plots and table data to: {OUTPUT_DIR}")
    print("Generated:")
    for filename in (
        "plot1_training_qa_evaluation.png/.pdf",
        "plot2_rephrased_qa_evaluation.png/.pdf",
        "plot3_similar_unseen_qa_evaluation.png/.pdf",
        "plot4_goldstandard_ood_evaluation.png/.pdf",
        "plot5_three_level_capability_comparison.png/.pdf",
        "plotted_evaluation_metrics.csv",
    ):
        print(f"  - {filename}")


if __name__ == "__main__":
    main()

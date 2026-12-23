#!/usr/bin/env python3
"""
Count evaluation scores for Direct QA, CoT QA, and their combined dataset,
and estimate bootstrap confidence intervals.

Run directly with:

    python analyze_combined_qa_evaluation_metrics.py

No command-line arguments are required. Place the two evaluated JSON files in
the same directory as this script. The script also checks an ``upload``
subdirectory for compatibility with files downloaded from ChatGPT.

The output is a JSON file containing detailed summaries for each input dataset
and for the combined dataset, plus a flat ``plotting_records`` table that can
be loaded directly with pandas.

For every metric, ``count_score_0`` and ``count_score_1`` report the numbers of
0 and 1 values, respectively. ``score_1_rate`` is the proportion of valid
(non-null) scores equal to 1; it is not computed from the count of 0 values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# Configuration: edit these values only if the file names or settings change.
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FILENAMES = (
    "evaluated_outputs_trainDirectQA(1).json",
    "evaluated_outputs_trainCoTQA(1).json",
)
OUTPUT_FILE = (
    SCRIPT_DIR / "combined_qa_evaluation_metric_bootstrap_summary.json"
)
BOOTSTRAP_SAMPLES = 10_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42

METRICS = (
    "answer_correctness",
    "cot_steps_correctness",
    "english_usage",
    "grammar",
)

METRIC_LABELS = {
    "answer_correctness": "Answer correctness",
    "cot_steps_correctness": "CoT-step correctness",
    "english_usage": "English usage",
    "grammar": "Grammar",
}

TARGET_PATTERN = {
    "answer_correctness": 0,
    "cot_steps_correctness": None,
    "english_usage": 1,
    "grammar": 1,
}

MISSING = object()


def resolve_input_file(filename: str) -> Path:
    """Find an input beside the script, with simple download-name fallbacks."""
    possible_names = (filename, filename.replace("(1)", ""))
    search_directories = (SCRIPT_DIR, SCRIPT_DIR / "upload")

    for directory in search_directories:
        for possible_name in possible_names:
            candidate = directory / possible_name
            if candidate.is_file():
                return candidate

    checked = [
        str(directory / possible_name)
        for directory in search_directories
        for possible_name in possible_names
    ]
    raise FileNotFoundError(
        f"Could not find {filename!r}. Place the two input JSON files in the "
        f"same directory as this script. Checked: {checked}"
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"{path}: top-level JSON value must be a list.")
    if not all(isinstance(record, dict) for record in data):
        raise ValueError(f"{path}: every list item must be a JSON object.")
    return data


def bootstrap_score_1_rate(
    count_1: int,
    valid_count: int,
    bootstrap_samples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, float | int] | None:
    """Bootstrap the proportion of valid binary scores equal to 1.

    Resampling a fixed binary sample is equivalent to drawing the number of
    ones in each replicate from Binomial(n, observed_proportion).
    """
    if valid_count == 0:
        return None

    observed_proportion = count_1 / valid_count
    bootstrap_means = (
        rng.binomial(valid_count, observed_proportion, size=bootstrap_samples)
        / valid_count
    )
    alpha = 1.0 - confidence_level
    lower_percentile = 100.0 * alpha / 2.0
    upper_percentile = 100.0 * (1.0 - alpha / 2.0)

    return {
        "samples": bootstrap_samples,
        "standard_error": float(np.std(bootstrap_means, ddof=1)),
        "ci_lower": float(np.percentile(bootstrap_means, lower_percentile)),
        "ci_upper": float(np.percentile(bootstrap_means, upper_percentile)),
    }


def summarize_metric(
    records: list[dict[str, Any]],
    metric: str,
    bootstrap_samples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    values = [record.get(metric, MISSING) for record in records]

    count_0 = sum(value == 0 and value is not False for value in values)
    count_1 = sum(value == 1 and value is not True for value in values)
    count_null = sum(value is None for value in values)
    count_missing = sum(value is MISSING for value in values)
    count_other = (
        len(values) - count_0 - count_1 - count_null - count_missing
    )

    if count_other:
        raise ValueError(
            f"Metric {metric!r} contains {count_other} value(s) other than "
            "0, 1, or null."
        )

    valid_count = count_0 + count_1
    score_1_rate = count_1 / valid_count if valid_count else None
    bootstrap = bootstrap_score_1_rate(
        count_1=count_1,
        valid_count=valid_count,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
        rng=rng,
    )

    return {
        "metric": metric,
        "metric_label": METRIC_LABELS[metric],
        "total_records": len(records),
        "valid_count": valid_count,
        "count_score_0": count_0,
        "count_score_1": count_1,
        "count_null": count_null,
        "count_missing": count_missing,
        "count_other": count_other,
        "score_1_rate": score_1_rate,
        "score_1_percentage": (
            100.0 * score_1_rate if score_1_rate is not None else None
        ),
        "bootstrap": bootstrap,
    }


def count_exact_pattern(records: list[dict[str, Any]]) -> int:
    return sum(
        all(record.get(key, MISSING) == value for key, value in TARGET_PATTERN.items())
        for record in records
    )


def format_number(value: float | None, scale: float = 1.0) -> str:
    if value is None:
        return "N/A"
    return f"{scale * value:.2f}"


def print_summary_table(
    dataset_summaries: list[dict[str, Any]],
    confidence_level: float,
) -> None:
    """Print a clear human-readable table without ambiguous count labels."""
    confidence_percentage = 100.0 * confidence_level
    headers = (
        "Dataset",
        "Metric",
        "Valid",
        "Score 0",
        "Score 1",
        "Null",
        "Score-1 rate (%)",
        f"{confidence_percentage:g}% bootstrap CI (%)",
    )
    rows: list[tuple[str, ...]] = []

    for dataset_summary in dataset_summaries:
        for summary in dataset_summary["metrics"]:
            bootstrap = summary["bootstrap"]
            ci = (
                "N/A"
                if bootstrap is None
                else (
                    f"{format_number(bootstrap['ci_lower'], 100.0)}-"
                    f"{format_number(bootstrap['ci_upper'], 100.0)}"
                )
            )
            rows.append(
                (
                    dataset_summary["dataset"],
                    summary["metric_label"],
                    str(summary["valid_count"]),
                    str(summary["count_score_0"]),
                    str(summary["count_score_1"]),
                    str(summary["count_null"]),
                    format_number(summary["score_1_rate"], 100.0),
                    ci,
                )
            )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    print("\nMetric summary")
    print(
        "Score 0 and Score 1 are separate counts. The Score-1 rate is "
        "Score 1 / Valid."
    )
    print(" | ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))

    print("\nExact specified pattern")
    for dataset_summary in dataset_summaries:
        exact = dataset_summary["exact_specified_pattern"]
        print(
            f"{dataset_summary['dataset']}: {exact['count']} of "
            f"{dataset_summary['total_records']} "
            f"({format_number(exact['percentage'])}%)"
        )


def main() -> None:
    if BOOTSTRAP_SAMPLES < 2:
        raise ValueError("BOOTSTRAP_SAMPLES must be at least 2.")
    if not 0.0 < CONFIDENCE_LEVEL < 1.0:
        raise ValueError("CONFIDENCE_LEVEL must be between 0 and 1.")

    rng = np.random.default_rng(RANDOM_SEED)
    input_files = tuple(resolve_input_file(name) for name in INPUT_FILENAMES)
    loaded_datasets: list[dict[str, Any]] = []

    for input_path in input_files:
        loaded_datasets.append(
            {
                "dataset": input_path.name,
                "source_files": [str(input_path)],
                "records": load_records(input_path),
            }
        )

    combined_records = [
        record
        for dataset in loaded_datasets
        for record in dataset["records"]
    ]
    loaded_datasets.append(
        {
            "dataset": "Combined Direct QA + CoT QA",
            "source_files": [str(path) for path in input_files],
            "records": combined_records,
        }
    )

    dataset_summaries: list[dict[str, Any]] = []
    plotting_records: list[dict[str, Any]] = []
    specified_pattern_records: list[dict[str, Any]] = []

    for dataset in loaded_datasets:
        records = dataset["records"]
        metric_summaries = [
            summarize_metric(
                records=records,
                metric=metric,
                bootstrap_samples=BOOTSTRAP_SAMPLES,
                confidence_level=CONFIDENCE_LEVEL,
                rng=rng,
            )
            for metric in METRICS
        ]

        exact_count = count_exact_pattern(records)
        exact_proportion = exact_count / len(records) if records else None
        dataset_summary = {
            "dataset": dataset["dataset"],
            "source_files": dataset["source_files"],
            "total_records": len(records),
            "exact_specified_pattern": {
                "pattern": TARGET_PATTERN,
                "count": exact_count,
                "proportion": exact_proportion,
                "percentage": (
                    100.0 * exact_proportion
                    if exact_proportion is not None
                    else None
                ),
            },
            "metrics": metric_summaries,
        }
        dataset_summaries.append(dataset_summary)
        specified_pattern_records.append(
            {
                "dataset": dataset["dataset"],
                "total_records": len(records),
                "pattern": TARGET_PATTERN,
                "count": exact_count,
                "proportion": exact_proportion,
                "percentage": (
                    100.0 * exact_proportion
                    if exact_proportion is not None
                    else None
                ),
            }
        )

        for summary in metric_summaries:
            bootstrap = summary["bootstrap"] or {}
            plotting_records.append(
                {
                    "dataset": dataset["dataset"],
                    "metric": summary["metric"],
                    "metric_label": summary["metric_label"],
                    "total_records": summary["total_records"],
                    "valid_count": summary["valid_count"],
                    "count_score_0": summary["count_score_0"],
                    "count_score_1": summary["count_score_1"],
                    "count_null": summary["count_null"],
                    "count_missing": summary["count_missing"],
                    "score_1_rate": summary["score_1_rate"],
                    "score_1_percentage": summary["score_1_percentage"],
                    "bootstrap_standard_error": bootstrap.get("standard_error"),
                    "ci_lower": bootstrap.get("ci_lower"),
                    "ci_upper": bootstrap.get("ci_upper"),
                    "ci_lower_percentage": (
                        100.0 * bootstrap["ci_lower"]
                        if bootstrap.get("ci_lower") is not None
                        else None
                    ),
                    "ci_upper_percentage": (
                        100.0 * bootstrap["ci_upper"]
                        if bootstrap.get("ci_upper") is not None
                        else None
                    ),
                }
            )

    output = {
        "metadata": {
            "metrics": list(METRICS),
            "score_definition": (
                "For every metric, 0 indicates failure and 1 indicates "
                "success. The score_1_rate equals count_score_1 / valid_count."
            ),
            "null_handling": (
                "Null and missing values are counted but excluded from "
                "score_1_rate and bootstrap calculations."
            ),
            "bootstrap_method": (
                "Nonparametric bootstrap of each binary mean using the "
                "equivalent conditional binomial distribution; percentile "
                "confidence interval."
            ),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "confidence_level": CONFIDENCE_LEVEL,
            "seed": RANDOM_SEED,
            "combined_dataset_definition": (
                "All records from both input JSON files pooled together. "
                "Combined rates are calculated from the pooled counts, not "
                "by averaging the two dataset-level rates."
            ),
        },
        "datasets": dataset_summaries,
        "plotting_records": plotting_records,
        "specified_pattern_records": specified_pattern_records,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print_summary_table(dataset_summaries, CONFIDENCE_LEVEL)
    print(f"Saved summary to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
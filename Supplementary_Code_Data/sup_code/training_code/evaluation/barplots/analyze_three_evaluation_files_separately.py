#!/usr/bin/env python3
"""
Analyze three evaluated JSON files separately.

Run directly:

    python analyze_three_evaluation_files_separately.py

Place this script beside the three JSON files. For compatibility with files
downloaded from ChatGPT, the script also checks an "upload" subdirectory.
No command-line arguments are required.

For each file and metric, the output includes:
  * counts of 0, 1, null, missing, and unexpected values;
  * the average of the valid 0/1 scores (the proportion equal to 1);
  * a bootstrap confidence interval for that average; and
  * the count of records matching all four requested values exactly.

The three files are never combined.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

INPUT_FILENAMES = (
    "evaluated_Custom_keyword_eval_outputs_step_28516.json",
    "evaluated_Biogpt_outputs_10_Goldstandard.json",
    "evaluated_Alldata_custom_keyword_eval_outputs_step_149040.json",
)

OUTPUT_FILE = (
    SCRIPT_DIR / "three_evaluation_files_separate_metric_summary.json"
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

REQUESTED_VALUES = {
    "answer_correctness": 0,
    "cot_steps_correctness": None,
    "english_usage": 1,
    "grammar": 1,
}

MISSING = object()


def find_input_file(filename: str) -> Path:
    """Find a JSON file beside this script or in its upload subdirectory."""
    checked_paths = (
        SCRIPT_DIR / filename,
        SCRIPT_DIR / "upload" / filename,
    )

    for path in checked_paths:
        if path.is_file():
            return path

    checked = "\n  ".join(str(path) for path in checked_paths)
    raise FileNotFoundError(
        f"Could not find {filename!r}. Checked:\n  {checked}\n"
        "Place the input JSON files beside this script."
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load and validate a top-level JSON list of objects."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"{path.name}: the top-level JSON value must be a list.")

    if not all(isinstance(record, dict) for record in data):
        raise ValueError(f"{path.name}: every record must be a JSON object.")

    return data


def bootstrap_score_1_rate(
    count_score_1: int,
    valid_count: int,
    rng: np.random.Generator,
) -> dict[str, float | int] | None:
    """Estimate uncertainty in the proportion of valid scores equal to 1."""
    if valid_count == 0:
        return None

    observed_rate = count_score_1 / valid_count

    # For binary 0/1 data, this is equivalent to repeatedly resampling the
    # valid scores with replacement and calculating their average.
    bootstrap_counts = rng.binomial(
        n=valid_count,
        p=observed_rate,
        size=BOOTSTRAP_SAMPLES,
    )
    bootstrap_rates = bootstrap_counts / valid_count

    excluded_fraction = 1.0 - CONFIDENCE_LEVEL
    lower_percentile = 100.0 * excluded_fraction / 2.0
    upper_percentile = 100.0 * (1.0 - excluded_fraction / 2.0)

    return {
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "standard_error": float(np.std(bootstrap_rates, ddof=1)),
        "ci_lower": float(
            np.percentile(bootstrap_rates, lower_percentile)
        ),
        "ci_upper": float(
            np.percentile(bootstrap_rates, upper_percentile)
        ),
        "ci_lower_percentage": float(
            100.0 * np.percentile(bootstrap_rates, lower_percentile)
        ),
        "ci_upper_percentage": float(
            100.0 * np.percentile(bootstrap_rates, upper_percentile)
        ),
    }


def summarize_metric(
    records: list[dict[str, Any]],
    metric: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Count metric values and calculate its valid score-1 average."""
    values = [record.get(metric, MISSING) for record in records]

    count_score_0 = sum(
        value == 0 and not isinstance(value, bool) for value in values
    )
    count_score_1 = sum(
        value == 1 and not isinstance(value, bool) for value in values
    )
    count_null = sum(value is None for value in values)
    count_missing = sum(value is MISSING for value in values)
    count_other = (
        len(values)
        - count_score_0
        - count_score_1
        - count_null
        - count_missing
    )

    valid_count = count_score_0 + count_score_1
    score_1_rate = (
        count_score_1 / valid_count if valid_count > 0 else None
    )

    return {
        "metric": metric,
        "metric_label": METRIC_LABELS[metric],
        "requested_value": REQUESTED_VALUES[metric],
        "count_requested_value": (
            count_null
            if REQUESTED_VALUES[metric] is None
            else (
                count_score_0
                if REQUESTED_VALUES[metric] == 0
                else count_score_1
            )
        ),
        "total_records": len(records),
        "valid_count": valid_count,
        "count_score_0": count_score_0,
        "count_score_1": count_score_1,
        "count_null": count_null,
        "count_missing": count_missing,
        "count_other": count_other,
        "score_1_rate": score_1_rate,
        "score_1_percentage": (
            100.0 * score_1_rate if score_1_rate is not None else None
        ),
        "bootstrap": bootstrap_score_1_rate(
            count_score_1=count_score_1,
            valid_count=valid_count,
            rng=rng,
        ),
    }


def matches_requested_pattern(record: dict[str, Any]) -> bool:
    """Return True only when all four fields equal the requested values."""
    return all(
        key in record and record[key] == requested_value
        for key, requested_value in REQUESTED_VALUES.items()
    )


def format_percentage(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def print_summary(dataset_summaries: list[dict[str, Any]]) -> None:
    confidence_percentage = 100.0 * CONFIDENCE_LEVEL
    headers = (
        "File",
        "Metric",
        "Score 0",
        "Score 1",
        "Null",
        "Valid",
        "Score-1 average (%)",
        f"{confidence_percentage:g}% bootstrap CI (%)",
    )
    rows: list[tuple[str, ...]] = []

    for dataset in dataset_summaries:
        for summary in dataset["metrics"]:
            bootstrap = summary["bootstrap"]
            confidence_interval = (
                "N/A"
                if bootstrap is None
                else (
                    f"{bootstrap['ci_lower_percentage']:.2f}-"
                    f"{bootstrap['ci_upper_percentage']:.2f}"
                )
            )
            rows.append(
                (
                    dataset["dataset"],
                    summary["metric_label"],
                    str(summary["count_score_0"]),
                    str(summary["count_score_1"]),
                    str(summary["count_null"]),
                    str(summary["valid_count"]),
                    format_percentage(summary["score_1_percentage"]),
                    confidence_interval,
                )
            )

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    print("\nSeparate per-file results")
    print(
        "Score-1 average = count_score_1 / valid_count; null values are "
        "excluded from the average."
    )
    print(" | ".join(
        header.ljust(width)
        for header, width in zip(headers, widths)
    ))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(
            value.ljust(width)
            for value, width in zip(row, widths)
        ))

    print("\nExact four-field pattern")
    print(json.dumps(REQUESTED_VALUES, ensure_ascii=False))
    for dataset in dataset_summaries:
        pattern = dataset["exact_requested_pattern"]
        print(
            f"{dataset['dataset']}: {pattern['count']} of "
            f"{dataset['total_records']} "
            f"({format_percentage(pattern['percentage'])}%)"
        )


def main() -> None:
    if BOOTSTRAP_SAMPLES < 2:
        raise ValueError("BOOTSTRAP_SAMPLES must be at least 2.")
    if not 0.0 < CONFIDENCE_LEVEL < 1.0:
        raise ValueError("CONFIDENCE_LEVEL must be between 0 and 1.")

    rng = np.random.default_rng(RANDOM_SEED)
    dataset_summaries: list[dict[str, Any]] = []
    plotting_records: list[dict[str, Any]] = []
    pattern_plotting_records: list[dict[str, Any]] = []

    # Each input is processed independently. No combined record list is made.
    for filename in INPUT_FILENAMES:
        input_path = find_input_file(filename)
        records = load_records(input_path)

        metric_summaries = [
            summarize_metric(records, metric, rng)
            for metric in METRICS
        ]

        exact_count = sum(
            matches_requested_pattern(record) for record in records
        )
        exact_rate = exact_count / len(records) if records else None

        dataset_summary = {
            "dataset": input_path.name,
            "source_file": str(input_path),
            "total_records": len(records),
            "exact_requested_pattern": {
                "pattern": REQUESTED_VALUES,
                "count": exact_count,
                "proportion": exact_rate,
                "percentage": (
                    100.0 * exact_rate if exact_rate is not None else None
                ),
            },
            "metrics": metric_summaries,
        }
        dataset_summaries.append(dataset_summary)

        pattern_plotting_records.append(
            {
                "dataset": input_path.name,
                "total_records": len(records),
                "count": exact_count,
                "proportion": exact_rate,
                "percentage": (
                    100.0 * exact_rate if exact_rate is not None else None
                ),
            }
        )

        for summary in metric_summaries:
            bootstrap = summary["bootstrap"] or {}
            plotting_records.append(
                {
                    "dataset": input_path.name,
                    "metric": summary["metric"],
                    "metric_label": summary["metric_label"],
                    "requested_value": summary["requested_value"],
                    "count_requested_value": (
                        summary["count_requested_value"]
                    ),
                    "total_records": summary["total_records"],
                    "valid_count": summary["valid_count"],
                    "count_score_0": summary["count_score_0"],
                    "count_score_1": summary["count_score_1"],
                    "count_null": summary["count_null"],
                    "count_missing": summary["count_missing"],
                    "count_other": summary["count_other"],
                    "score_1_rate": summary["score_1_rate"],
                    "score_1_percentage": summary["score_1_percentage"],
                    "bootstrap_standard_error": bootstrap.get(
                        "standard_error"
                    ),
                    "ci_lower": bootstrap.get("ci_lower"),
                    "ci_upper": bootstrap.get("ci_upper"),
                    "ci_lower_percentage": bootstrap.get(
                        "ci_lower_percentage"
                    ),
                    "ci_upper_percentage": bootstrap.get(
                        "ci_upper_percentage"
                    ),
                }
            )

    output = {
        "metadata": {
            "analysis_scope": (
                "Each input file is analyzed separately. No combined "
                "statistics are calculated."
            ),
            "score_1_average_definition": (
                "count_score_1 / valid_count, where valid_count is the "
                "number of 0 and 1 values. Null and missing values are "
                "excluded."
            ),
            "bootstrap_method": (
                "Binary nonparametric bootstrap using its equivalent "
                "conditional binomial calculation and a percentile "
                "confidence interval."
            ),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "confidence_level": CONFIDENCE_LEVEL,
            "random_seed": RANDOM_SEED,
            "requested_values": REQUESTED_VALUES,
        },
        "datasets": dataset_summaries,
        "plotting_records": plotting_records,
        "pattern_plotting_records": pattern_plotting_records,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print_summary(dataset_summaries)
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Analyze evaluation metrics in evaluated_outputs_rephraseQA_merged.json.

Run directly with:

    python analyze_merged_rephraseqa_metrics.py

No command-line arguments are required. Place the JSON file in the same
directory as this script. The script also checks an ``upload`` subdirectory
for compatibility with files downloaded from ChatGPT.

The generated JSON summary contains detailed results and a flat
``plotting_records`` section for future plotting.

For every metric:

* ``count_score_0`` is the number of records scored 0.
* ``count_score_1`` is the number of records scored 1.
* ``count_null`` is the number of records scored null.
* ``score_1_rate`` equals count_score_1 / valid_count.

Null and missing values are excluded from the score-1 rate and its bootstrap
confidence interval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# Configuration: edit these values only if the filename or settings change.
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FILENAME = "evaluated_outputs_rephraseQA_merged.json"
OUTPUT_FILE = (
    SCRIPT_DIR / "merged_rephraseqa_metric_bootstrap_summary.json"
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


def resolve_input_file() -> Path:
    """Find the merged input file beside the script or in upload/."""
    candidates = (
        SCRIPT_DIR / INPUT_FILENAME,
        SCRIPT_DIR / "upload" / INPUT_FILENAME,
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find {INPUT_FILENAME!r}.\n"
        "Place it in the same directory as this script.\n"
        f"Checked:\n{checked}"
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load and validate the top-level JSON list."""
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"{path}: the top-level JSON value must be a list.")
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
    """Estimate uncertainty in the proportion of valid scores equal to 1."""
    if valid_count == 0:
        return None

    observed_rate = count_1 / valid_count

    # For binary 0/1 scores, this generates the same distribution as
    # repeatedly resampling the original scores with replacement and taking
    # the average, while using much less memory.
    bootstrap_rates = (
        rng.binomial(valid_count, observed_rate, size=bootstrap_samples)
        / valid_count
    )

    alpha = 1.0 - confidence_level
    lower_percentile = 100.0 * alpha / 2.0
    upper_percentile = 100.0 * (1.0 - alpha / 2.0)

    return {
        "samples": bootstrap_samples,
        "standard_error": float(np.std(bootstrap_rates, ddof=1)),
        "ci_lower": float(
            np.percentile(bootstrap_rates, lower_percentile)
        ),
        "ci_upper": float(
            np.percentile(bootstrap_rates, upper_percentile)
        ),
    }


def summarize_metric(
    records: list[dict[str, Any]],
    metric: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Count 0, 1, null, missing, and unexpected values for one metric."""
    values = [record.get(metric, MISSING) for record in records]

    # The identity checks keep JSON booleans from being counted as 0 or 1.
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
        bootstrap_samples=BOOTSTRAP_SAMPLES,
        confidence_level=CONFIDENCE_LEVEL,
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
    """Count records matching all four values in TARGET_PATTERN."""
    return sum(
        all(
            record.get(metric, MISSING) == target_value
            for metric, target_value in TARGET_PATTERN.items()
        )
        for record in records
    )


def percentage_text(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{100.0 * value:.2f}"


def print_summary_table(
    metric_summaries: list[dict[str, Any]],
    exact_pattern_count: int,
    total_records: int,
) -> None:
    """Print an unambiguous table of counts, rates, and confidence intervals."""
    confidence_percentage = 100.0 * CONFIDENCE_LEVEL
    headers = (
        "Metric",
        "Valid",
        "Score 0",
        "Score 1",
        "Null",
        "Missing",
        "Score-1 rate (%)",
        f"{confidence_percentage:g}% bootstrap CI (%)",
    )
    rows: list[tuple[str, ...]] = []

    for summary in metric_summaries:
        bootstrap = summary["bootstrap"]
        confidence_interval = (
            "N/A"
            if bootstrap is None
            else (
                f"{percentage_text(bootstrap['ci_lower'])}-"
                f"{percentage_text(bootstrap['ci_upper'])}"
            )
        )
        rows.append(
            (
                summary["metric_label"],
                str(summary["valid_count"]),
                str(summary["count_score_0"]),
                str(summary["count_score_1"]),
                str(summary["count_null"]),
                str(summary["count_missing"]),
                percentage_text(summary["score_1_rate"]),
                confidence_interval,
            )
        )

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    print(f"\nDataset: {INPUT_FILENAME}")
    print(f"Total records: {total_records}")
    print(
        "Score 0 and Score 1 are separate counts. "
        "Score-1 rate = Score 1 / Valid."
    )
    print(
        " | ".join(
            header.ljust(width)
            for header, width in zip(headers, widths)
        )
    )
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(
            " | ".join(
                value.ljust(width)
                for value, width in zip(row, widths)
            )
        )

    exact_rate = (
        exact_pattern_count / total_records if total_records else None
    )
    print("\nExact specified pattern")
    print(
        f"{exact_pattern_count} of {total_records} records "
        f"({percentage_text(exact_rate)}%)"
    )


def main() -> None:
    if BOOTSTRAP_SAMPLES < 2:
        raise ValueError("BOOTSTRAP_SAMPLES must be at least 2.")
    if not 0.0 < CONFIDENCE_LEVEL < 1.0:
        raise ValueError("CONFIDENCE_LEVEL must be between 0 and 1.")

    input_path = resolve_input_file()
    records = load_records(input_path)
    rng = np.random.default_rng(RANDOM_SEED)

    metric_summaries = [
        summarize_metric(records, metric, rng)
        for metric in METRICS
    ]

    exact_pattern_count = count_exact_pattern(records)
    exact_pattern_rate = (
        exact_pattern_count / len(records) if records else None
    )

    plotting_records: list[dict[str, Any]] = []
    for summary in metric_summaries:
        bootstrap = summary["bootstrap"] or {}
        plotting_records.append(
            {
                "dataset": INPUT_FILENAME,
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
                "bootstrap_standard_error": bootstrap.get(
                    "standard_error"
                ),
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
            "input_file": INPUT_FILENAME,
            "metrics": list(METRICS),
            "score_definition": (
                "For every metric, 0 indicates failure and 1 indicates "
                "success. score_1_rate equals count_score_1 / valid_count."
            ),
            "null_handling": (
                "Null and missing values are counted but excluded from "
                "score_1_rate and bootstrap calculations."
            ),
            "bootstrap_method": (
                "Binary-score resampling with replacement using the "
                "equivalent conditional binomial distribution; percentile "
                "confidence interval."
            ),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "confidence_level": CONFIDENCE_LEVEL,
            "seed": RANDOM_SEED,
        },
        "dataset": {
            "dataset": INPUT_FILENAME,
            "source_file": str(input_path),
            "total_records": len(records),
            "exact_specified_pattern": {
                "pattern": TARGET_PATTERN,
                "count": exact_pattern_count,
                "proportion": exact_pattern_rate,
                "percentage": (
                    100.0 * exact_pattern_rate
                    if exact_pattern_rate is not None
                    else None
                ),
            },
            "metrics": metric_summaries,
        },
        "plotting_records": plotting_records,
        "specified_pattern_records": [
            {
                "dataset": INPUT_FILENAME,
                "total_records": len(records),
                "pattern": TARGET_PATTERN,
                "count": exact_pattern_count,
                "proportion": exact_pattern_rate,
                "percentage": (
                    100.0 * exact_pattern_rate
                    if exact_pattern_rate is not None
                    else None
                ),
            }
        ],
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print_summary_table(
        metric_summaries=metric_summaries,
        exact_pattern_count=exact_pattern_count,
        total_records=len(records),
    )
    print(f"\nSaved summary to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
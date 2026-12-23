#!/usr/bin/env python3
"""
Count evaluation scores and estimate bootstrap confidence intervals.

The output is a JSON file containing both detailed per-file summaries and a
flat ``plotting_records`` table that can be loaded directly with pandas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


METRICS = (
    "answer_correctness",
    "cot_steps_correctness",
    "english_usage",
    "grammar",
)

TARGET_PATTERN = {
    "answer_correctness": 0,
    "cot_steps_correctness": None,
    "english_usage": 1,
    "grammar": 1,
}

MISSING = object()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count 0/1/null evaluation scores, calculate averages, and "
            "estimate bootstrap confidence intervals for each input JSON file."
        )
    )
    parser.add_argument(
        "input_files",
        nargs="+",
        type=Path,
        help="One or more evaluated JSON files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("evaluation_metric_bootstrap_summary.json"),
        help="Output JSON path (default: evaluation_metric_bootstrap_summary.json).",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
        help="Number of bootstrap replicates (default: 10000).",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Bootstrap confidence level between 0 and 1 (default: 0.95).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible bootstrapping (default: 42).",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"{path}: top-level JSON value must be a list.")
    if not all(isinstance(record, dict) for record in data):
        raise ValueError(f"{path}: every list item must be a JSON object.")
    return data


def bootstrap_binary_mean(
    count_1: int,
    valid_count: int,
    bootstrap_samples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, float | int] | None:
    """Bootstrap the mean of binary scores.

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
    average = count_1 / valid_count if valid_count else None
    bootstrap = bootstrap_binary_mean(
        count_1=count_1,
        valid_count=valid_count,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
        rng=rng,
    )

    return {
        "metric": metric,
        "total_records": len(records),
        "valid_count": valid_count,
        "count_0": count_0,
        "count_1": count_1,
        "count_null": count_null,
        "count_missing": count_missing,
        "count_other": count_other,
        "average": average,
        "bootstrap": bootstrap,
    }


def count_exact_pattern(records: list[dict[str, Any]]) -> int:
    return sum(
        all(record.get(key, MISSING) == value for key, value in TARGET_PATTERN.items())
        for record in records
    )


def main() -> None:
    args = parse_args()

    if args.bootstrap_samples < 2:
        raise ValueError("--bootstrap-samples must be at least 2.")
    if not 0.0 < args.confidence_level < 1.0:
        raise ValueError("--confidence-level must be between 0 and 1.")

    rng = np.random.default_rng(args.seed)
    file_summaries: list[dict[str, Any]] = []
    plotting_records: list[dict[str, Any]] = []

    for input_path in args.input_files:
        records = load_records(input_path)
        metric_summaries = [
            summarize_metric(
                records=records,
                metric=metric,
                bootstrap_samples=args.bootstrap_samples,
                confidence_level=args.confidence_level,
                rng=rng,
            )
            for metric in METRICS
        ]

        exact_count = count_exact_pattern(records)
        exact_proportion = exact_count / len(records) if records else None
        file_summary = {
            "file": input_path.name,
            "path": str(input_path),
            "total_records": len(records),
            "exact_target_pattern": {
                "pattern": TARGET_PATTERN,
                "count": exact_count,
                "proportion": exact_proportion,
            },
            "metrics": metric_summaries,
        }
        file_summaries.append(file_summary)

        for summary in metric_summaries:
            bootstrap = summary["bootstrap"] or {}
            plotting_records.append(
                {
                    "file": input_path.name,
                    "metric": summary["metric"],
                    "total_records": summary["total_records"],
                    "valid_count": summary["valid_count"],
                    "count_0": summary["count_0"],
                    "count_1": summary["count_1"],
                    "count_null": summary["count_null"],
                    "count_missing": summary["count_missing"],
                    "average": summary["average"],
                    "bootstrap_standard_error": bootstrap.get("standard_error"),
                    "ci_lower": bootstrap.get("ci_lower"),
                    "ci_upper": bootstrap.get("ci_upper"),
                    "exact_target_pattern_count": exact_count,
                    "exact_target_pattern_proportion": exact_proportion,
                }
            )

    output = {
        "metadata": {
            "metrics": list(METRICS),
            "null_handling": (
                "Null and missing values are counted but excluded from averages "
                "and bootstrap calculations."
            ),
            "bootstrap_method": (
                "Nonparametric bootstrap of each binary mean using the "
                "equivalent conditional binomial distribution; percentile "
                "confidence interval."
            ),
            "bootstrap_samples": args.bootstrap_samples,
            "confidence_level": args.confidence_level,
            "seed": args.seed,
        },
        "files": file_summaries,
        "plotting_records": plotting_records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"Saved summary to {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Parse ablation-training .out files and update Ablation_code.xlsx.

Direct use
----------
Place these files in the same folder:

1. process_ablation_outs_with_end_training_loss.py
2. Ablation_code.xlsx
3. All training .out files

Then run:

    python process_ablation_outs_with_end_training_loss.py

The script creates Ablation_code_filled_with_end_training_loss.xlsx in the same folder.

Dependency
----------
This script uses openpyxl, not artifact_tool. If openpyxl is missing, install it
once with:

    python -m pip install openpyxl
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
except ModuleNotFoundError as exc:
    if exc.name == "openpyxl":
        print(
            "Error: the Python package 'openpyxl' is not installed.\n"
            "Install it with:\n\n"
            "    python -m pip install openpyxl\n",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    raise


# =============================================================================
# CONFIGURATION
# =============================================================================
# Paths are resolved relative to this Python file, not to the terminal's
# current working directory. No command-line arguments are needed.
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR
OUT_PATTERN = "*.out"
EXCEL_PATH = SCRIPT_DIR / "Ablation_code.xlsx"
OUTPUT_PATH = SCRIPT_DIR / "Ablation_code_filled_with_end_training_loss.xlsx"

# Set to 1 to use only filenames containing sd1. Set to None to include all
# seeds and retain the lowest validation loss among matching files.
SEED: int | None = 1

MODEL_MIN = 1
MODEL_MAX = 72
SUPPORTED_LRS = {
    5e-4: "lr5e-4",
    1e-4: "lr1e-4",
    5e-5: "lr5e-5",
}

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
MODEL_RE = re.compile(r"(?:^|[_-])M(?P<model>\d+)(?:[_-]|$)", re.IGNORECASE)
LR_RE = re.compile(
    r"(?:^|[_-])lr(?P<lr>\d+(?:\.\d+)?e-?\d+)(?:[_-]|$)",
    re.IGNORECASE,
)
SEED_RE = re.compile(r"(?:^|[_-])sd(?P<seed>\d+)(?:[_-]|\.)", re.IGNORECASE)
TOTAL_PARAMS_RE = re.compile(r"Total parameters:\s*([\d,]+)", re.IGNORECASE)
TOTAL_PARAMS_DICT_RE = re.compile(r"['\"]total_params['\"]\s*:\s*([\d,]+)")
EVAL_LOSS_RE = re.compile(
    r"['\"]eval_loss['\"]\s*:\s*['\"]?([+\-\d.eE]+)['\"]?.*?"
    r"['\"]epoch['\"]\s*:\s*['\"]?([+\-\d.eE]+)['\"]?"
)
PHASE_VAL_RE = re.compile(
    r"['\"]phase['\"]\s*:\s*['\"]FinetuneQA['\"].*?"
    r"['\"]step['\"]\s*:\s*(\d+).*?"
    r"['\"]val1_loss['\"]\s*:\s*([+\-\d.eE]+)"
)
PHASE_TRAIN_RE = re.compile(
    r"['\"]phase['\"]\s*:\s*['\"]FinetuneQA['\"].*?"
    r"['\"]train_loss['\"]\s*:\s*([+\-\d.eE]+)"
)
TRAIN_EXAMPLES_RE = re.compile(
    r"\[Data\]\s*train examples\s*=\s*(\d+)", re.IGNORECASE
)
OOM_BATCH_RE = re.compile(
    r"\[OOM\].*?batch_size=(\d+).*?Retrying with batch_size=(\d+)",
    re.IGNORECASE,
)
PHASE_STEP_RE = re.compile(
    r"['\"]phase['\"]\s*:\s*['\"]FinetuneQA['\"].*?"
    r"['\"]step['\"]\s*:\s*(\d+)"
)
ANY_EPOCH_RE = re.compile(
    r"['\"]epoch['\"]\s*:\s*['\"]?([+\-\d.eE]+)['\"]?"
)


@dataclass(frozen=True)
class ValidationRecord:
    loss: float
    epoch: float
    source: Path
    exact: bool


@dataclass(frozen=True)
class ParsedOutput:
    model: int
    learning_rate: float
    seed: int | None
    total_params: int | None
    batch_size: int | None
    max_epoch: float | None
    end_training_loss: float | None
    best: ValidationRecord | None
    source: Path


def normalize_lr_token(token: str) -> float:
    """Convert filename tokens such as 1e4 or 1e-4 to 1e-4."""
    token = token.lower()
    if "e-" not in token:
        coefficient, exponent = token.split("e", maxsplit=1)
        token = f"{coefficient}e-{exponent}"
    return float(token)


def lr_header(value: float) -> str:
    for supported, header in SUPPORTED_LRS.items():
        if math.isclose(value, supported, rel_tol=1e-12, abs_tol=0.0):
            return header
    raise ValueError(
        f"Unsupported learning rate {value:g}. Supported values: "
        + ", ".join(SUPPORTED_LRS.values())
    )


def parse_filename(path: Path) -> tuple[int, float, int | None] | None:
    name = path.name
    model_match = MODEL_RE.search(name)
    lr_match = LR_RE.search(name)
    if not model_match or not lr_match:
        return None

    model = int(model_match.group("model"))
    learning_rate = normalize_lr_token(lr_match.group("lr"))
    seed_match = SEED_RE.search(name)
    seed = int(seed_match.group("seed")) if seed_match else None
    return model, learning_rate, seed


def safe_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def parse_output(path: Path) -> ParsedOutput | None:
    filename_data = parse_filename(path)
    if filename_data is None:
        return None

    model, learning_rate, seed = filename_data
    text = path.read_text(encoding="utf-8", errors="replace")
    text = ANSI_RE.sub("", text).replace("\r", "\n")

    total_params: int | None = None
    batch_size: int | None = None
    train_examples: int | None = None
    max_epoch: float | None = None
    end_training_loss: float | None = None
    last_phase_step: int | None = None
    records: list[ValidationRecord] = []
    pending_epoch: float | None = None
    pending_rounded_loss: float | None = None

    for line in text.splitlines():
        if train_examples is None:
            train_match = TRAIN_EXAMPLES_RE.search(line)
            if train_match:
                train_examples = int(train_match.group(1))

        oom_match = OOM_BATCH_RE.search(line)
        if oom_match:
            # Keep the final retry value when more than one OOM reduction occurs.
            batch_size = int(oom_match.group(2))

        phase_step_match = PHASE_STEP_RE.search(line)
        if phase_step_match:
            last_phase_step = int(phase_step_match.group(1))

        epoch_matches = ANY_EPOCH_RE.findall(line)
        for epoch_text in epoch_matches:
            epoch_value = safe_float(epoch_text)
            if epoch_value is None:
                continue
            if max_epoch is None or epoch_value > max_epoch:
                max_epoch = epoch_value

            # Logs without an OOM line do not print the initial batch size.
            # Infer it from train examples and the optimizer step at an exact
            # completed epoch, for example 228098 / 3565 -> batch size 64.
            rounded_epoch = round(epoch_value)
            if (
                batch_size is None
                and train_examples is not None
                and last_phase_step is not None
                and last_phase_step > 0
                and rounded_epoch >= 1
                and math.isclose(epoch_value, rounded_epoch, abs_tol=1e-9)
            ):
                inferred_batch_size = round(
                    train_examples * rounded_epoch / last_phase_step
                )
                if inferred_batch_size > 0:
                    batch_size = inferred_batch_size

        if total_params is None:
            match = TOTAL_PARAMS_RE.search(line) or TOTAL_PARAMS_DICT_RE.search(line)
            if match:
                total_params = int(match.group(1).replace(",", ""))

        # Retain the last full-precision FinetuneQA training loss in the file.
        train_loss_match = PHASE_TRAIN_RE.search(line)
        if train_loss_match:
            training_loss = safe_float(train_loss_match.group(1))
            if training_loss is not None:
                end_training_loss = training_loss

        # eval_loss contains the completed validation epoch, although its loss
        # is usually rounded to three decimals. Epoch 0 is intentionally ignored.
        eval_match = EVAL_LOSS_RE.search(line)
        if eval_match:
            loss = safe_float(eval_match.group(1))
            epoch = safe_float(eval_match.group(2))
            if loss is not None and epoch is not None and epoch > 0:
                pending_rounded_loss = loss
                pending_epoch = epoch
            continue

        # The following FinetuneQA line normally contains the same validation
        # loss at full precision. Associate it with the preceding eval epoch.
        phase_match = PHASE_VAL_RE.search(line)
        if phase_match and pending_epoch is not None:
            step = int(phase_match.group(1))
            exact_loss = safe_float(phase_match.group(2))
            if step > 0 and exact_loss is not None:
                records.append(
                    ValidationRecord(
                        loss=exact_loss,
                        epoch=pending_epoch,
                        source=path,
                        exact=True,
                    )
                )
                pending_epoch = None
                pending_rounded_loss = None

    # If the final eval_loss was not followed by the full-precision statistics
    # line, retain the rounded value rather than discarding the epoch.
    if pending_epoch is not None and pending_rounded_loss is not None:
        records.append(
            ValidationRecord(
                loss=pending_rounded_loss,
                epoch=pending_epoch,
                source=path,
                exact=False,
            )
        )

    best = min(records, key=lambda record: (record.loss, record.epoch)) if records else None
    return ParsedOutput(
        model=model,
        learning_rate=learning_rate,
        seed=seed,
        total_params=total_params,
        batch_size=batch_size,
        max_epoch=max_epoch,
        end_training_loss=end_training_loss,
        best=best,
        source=path,
    )


def collect_results() -> tuple[dict[tuple[int, str], ParsedOutput], list[str]]:
    """Select the best output for each model and learning-rate combination."""
    grouped: dict[tuple[int, str], list[ParsedOutput]] = {}
    warnings: list[str] = []

    for path in sorted(OUT_DIR.glob(OUT_PATTERN)):
        if not path.is_file():
            continue

        parsed = parse_output(path)
        if parsed is None:
            continue
        if not (MODEL_MIN <= parsed.model <= MODEL_MAX):
            continue
        if SEED is not None and parsed.seed != SEED:
            continue

        try:
            header = lr_header(parsed.learning_rate)
        except ValueError as exc:
            warnings.append(f"Skipping {path.name}: {exc}")
            continue

        grouped.setdefault((parsed.model, header), []).append(parsed)

    selected: dict[tuple[int, str], ParsedOutput] = {}
    for key, candidates in grouped.items():
        candidates_with_loss = [item for item in candidates if item.best is not None]

        if candidates_with_loss:
            chosen = min(
                candidates_with_loss,
                key=lambda item: (
                    item.best.loss,  # type: ignore[union-attr]
                    item.best.epoch,  # type: ignore[union-attr]
                    item.source.name,
                ),
            )
        else:
            chosen = max(candidates, key=lambda item: item.source.stat().st_mtime)
            warnings.append(
                f"No completed post-training validation epoch found for "
                f"M{chosen.model} ({key[1]})."
            )

        parameter_values = {
            item.total_params for item in candidates if item.total_params is not None
        }
        if len(parameter_values) > 1:
            warnings.append(
                f"Parameter mismatch for M{key[0]} ({key[1]}): "
                + ", ".join(f"{value:,}" for value in sorted(parameter_values))
            )

        selected[key] = chosen

    return selected, warnings


def find_template_locations(worksheet) -> dict[int, tuple[int, int, dict[str, int]]]:
    """Map model number to row, parameter column, and LR columns.

    All returned rows and columns use openpyxl's one-based indexing.
    """
    header_values = [cell.value for cell in worksheet[1]]
    name_columns = [
        index + 1 for index, value in enumerate(header_values) if value == "Name"
    ]
    if not name_columns:
        raise RuntimeError("Could not find a 'Name' header in Sheet1.")

    locations: dict[int, tuple[int, int, dict[str, int]]] = {}

    for block_index, name_column in enumerate(name_columns):
        next_name_column = (
            name_columns[block_index + 1]
            if block_index + 1 < len(name_columns)
            else worksheet.max_column + 1
        )
        block_end = next_name_column - 1
        block_headers = {
            str(worksheet.cell(1, column).value): column
            for column in range(name_column, block_end + 1)
            if worksheet.cell(1, column).value is not None
        }

        if "Param" not in block_headers:
            raise RuntimeError(
                f"Could not find 'Param' in the table beginning at column "
                f"{name_column}."
            )

        lr_columns = {
            lr_name: block_headers[lr_name]
            for lr_name in SUPPORTED_LRS.values()
            if lr_name in block_headers
        }

        for row in range(2, worksheet.max_row + 1):
            value = worksheet.cell(row, name_column).value
            if not isinstance(value, str):
                continue

            model_match = re.fullmatch(r"M(\d+)", value.strip(), re.IGNORECASE)
            if model_match:
                locations[int(model_match.group(1))] = (
                    row,
                    block_headers["Param"],
                    lr_columns,
                )

    return locations


def update_workbook(selected: dict[tuple[int, str], ParsedOutput]) -> None:
    """Write parsed results to the original workbook layout and detail sheet."""
    workbook = load_workbook(EXCEL_PATH)
    if "Sheet1" not in workbook.sheetnames:
        raise RuntimeError("The workbook does not contain a worksheet named 'Sheet1'.")

    summary = workbook["Sheet1"]
    locations = find_template_locations(summary)

    parameters_by_model: dict[int, int] = {}
    detail_rows: list[list[object]] = []

    for (model, lr_name), parsed in sorted(selected.items()):
        if parsed.total_params is not None:
            existing = parameters_by_model.get(model)
            if existing is not None and existing != parsed.total_params:
                raise RuntimeError(
                    f"Different parameter counts were selected for M{model}: "
                    f"{existing:,} and {parsed.total_params:,}."
                )
            parameters_by_model[model] = parsed.total_params

        if parsed.best is not None:
            epoch_value: int | float
            if parsed.best.epoch.is_integer():
                epoch_value = int(parsed.best.epoch)
            else:
                epoch_value = parsed.best.epoch

            detail_rows.append(
                [
                    f"M{model}",
                    lr_name,
                    parsed.best.loss,
                    epoch_value,
                    parsed.end_training_loss,
                    parsed.total_params,
                    parsed.batch_size,
                    (
                        int(parsed.max_epoch)
                        if parsed.max_epoch is not None
                        and parsed.max_epoch.is_integer()
                        else parsed.max_epoch
                    ),
                    parsed.source.name,
                    "Full precision" if parsed.best.exact else "Rounded fallback",
                ]
            )

    # Fill parameter cells in the existing two-table summary layout.
    for model, total_params in sorted(parameters_by_model.items()):
        if model not in locations:
            raise RuntimeError(f"M{model} was not found in Sheet1.")
        row, parameter_column, _ = locations[model]
        cell = summary.cell(row, parameter_column)
        cell.value = total_params
        cell.number_format = "#,##0"

    # Fill each learning-rate column with the lowest validation loss.
    # The corresponding epoch remains numeric in the Parsed Results sheet.
    for (model, lr_name), parsed in sorted(selected.items()):
        if parsed.best is None:
            continue
        if model not in locations:
            raise RuntimeError(f"M{model} was not found in Sheet1.")

        row, _, lr_columns = locations[model]
        if lr_name not in lr_columns:
            raise RuntimeError(f"Column '{lr_name}' was not found for M{model}.")

        cell = summary.cell(row, lr_columns[lr_name])
        cell.value = parsed.best.loss
        cell.number_format = "0.000000"

    # Recreate the detail sheet so rerunning the script does not leave stale rows.
    if "Parsed Results" in workbook.sheetnames:
        del workbook["Parsed Results"]
    details = workbook.create_sheet("Parsed Results")

    headers = [
        "Model",
        "Learning Rate",
        "Lowest Validation Loss",
        "Epoch",
        "End Training Loss",
        "Total Parameters",
        "Batch Size Used",
        "Maximum Epoch Reached",
        "Source File",
        "Loss Precision",
    ]
    details.append(headers)
    for row in detail_rows:
        details.append(row)

    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    for cell in details[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    details.freeze_panes = "A2"
    details.auto_filter.ref = details.dimensions

    for row in range(2, details.max_row + 1):
        details.cell(row, 3).number_format = "0.000000"
        details.cell(row, 4).number_format = "0.########"
        details.cell(row, 5).number_format = "0.000000"
        details.cell(row, 6).number_format = "#,##0"
        details.cell(row, 7).number_format = "0"
        details.cell(row, 8).number_format = "0.########"

    column_widths = {
        "A": 10,
        "B": 16,
        "C": 24,
        "D": 10,
        "E": 20,
        "F": 20,
        "G": 16,
        "H": 23,
        "I": 52,
        "J": 18,
    }
    for column, width in column_widths.items():
        details.column_dimensions[column].width = width

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT_PATH)


def main() -> int:
    if not OUT_DIR.is_dir():
        print(f"Error: folder does not exist: {OUT_DIR}", file=sys.stderr)
        return 2

    if not EXCEL_PATH.is_file():
        print(
            f"Error: Excel template not found: {EXCEL_PATH}\n"
            "Place Ablation_code.xlsx in the same folder as this Python file.",
            file=sys.stderr,
        )
        return 2

    selected, warnings = collect_results()
    if not selected:
        print(
            f"Error: no matching M{MODEL_MIN}-M{MODEL_MAX} .out files were "
            f"found in {OUT_DIR}",
            file=sys.stderr,
        )
        return 1

    try:
        update_workbook(selected)
    except PermissionError:
        print(
            f"Error: could not write {OUTPUT_PATH.name}. Close the workbook in "
            "Excel and run the script again.",
            file=sys.stderr,
        )
        return 3
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3

    completed_combinations = sum(
        1 for result in selected.values() if result.best is not None
    )
    completed_models = sorted(
        {model for (model, _), result in selected.items() if result.best is not None}
    )
    missing_models = [
        model
        for model in range(MODEL_MIN, MODEL_MAX + 1)
        if model not in completed_models
    ]

    print(f"Created: {OUTPUT_PATH}")
    print(
        f"Recorded {completed_combinations} completed model/learning-rate "
        f"combination(s) across {len(completed_models)} model(s)."
    )
    for (model, lr_name), result in sorted(selected.items()):
        batch_text = str(result.batch_size) if result.batch_size is not None else "unknown"
        if result.max_epoch is None:
            max_epoch_text = "unknown"
        elif result.max_epoch.is_integer():
            max_epoch_text = str(int(result.max_epoch))
        else:
            max_epoch_text = f"{result.max_epoch:g}"
        training_loss_text = (
            f"{result.end_training_loss:.10g}"
            if result.end_training_loss is not None
            else "unknown"
        )
        print(
            f"M{model} ({lr_name}): batch size = {batch_text}, "
            f"maximum epoch reached = {max_epoch_text}, "
            f"end training loss = {training_loss_text}"
        )

    if missing_models:
        print(
            "Models without a completed validation result: "
            + ", ".join(f"M{model}" for model in missing_models)
        )
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Process training .out files and update an ablation Excel workbook.

Direct use
----------
1. Put this script, the .out files, and Ablation_code2.xlsx in the same folder.
2. Run:
       python process_out_to_excel.py

The script:
- scans all matching .out files in the script folder;
- extracts the lowest validation loss and its epoch;
- extracts the total model parameter count;
- detects or infers the effective training batch size;
- finds the maximum epoch reached;
- writes the best loss into the corresponding learning-rate cell;
- writes the model parameter count into the Param column;
- creates or updates a Run Details sheet containing all extracted fields;
- prints batch size and maximum epoch for every processed file;
- creates a backup before overwriting the workbook.
"""

from __future__ import print_function

import math
import re
import shutil
import sys
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
except ImportError:
    print("ERROR: openpyxl is required. Install it with: pip install openpyxl")
    sys.exit(1)


# -----------------------------------------------------------------------------
# Settings. Direct execution works without command-line arguments.
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_EXCEL_NAME = "Ablation_code2.xlsx"
OUT_FILE_GLOB = "*.out"
DETAILS_SHEET_NAME = "Run Details"
CREATE_BACKUP = True


@dataclass
class RunResult:
    source_file: str
    model_name: str
    learning_rate: float
    learning_rate_label: str
    seed: Optional[int]
    best_val_loss: float
    best_epoch: float
    model_parameters: Optional[int]
    batch_size: Optional[int]
    batch_size_source: str
    max_epoch: float
    steps_per_epoch: Optional[int]
    train_examples: Optional[int]


def read_text(path: Path) -> str:
    """Read a log file while tolerating non-UTF-8 progress-bar characters."""
    return path.read_text(encoding="utf-8", errors="replace")


def extract_first_int(text: str, patterns: Sequence[str]) -> Optional[int]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return int(match.group(1).replace(",", ""))
    return None


def parse_model_name(filename: str) -> str:
    """Extract a model name such as M28_3 from a filename."""
    prefix = re.split(r"_lr\d+(?:p\d+)?e\d+", filename, maxsplit=1, flags=re.IGNORECASE)[0]

    # Preferred form used by the supplied files, for example M28_3.
    match = re.search(r"([A-Za-z]+\d+(?:_\d+)*)$", prefix)
    if match:
        return match.group(1)

    # Fallback: final underscore-delimited token before _lr.
    fallback = prefix.rsplit("_", 1)[-1]
    return fallback


def parse_learning_rate_from_filename(filename: str) -> Tuple[float, str]:
    """Convert filename text such as lr1e4 or lr5e5 to 1e-4 or 5e-5."""
    match = re.search(
        r"_lr(?P<mantissa>\d+(?:p\d+)?)e(?P<exponent>\d+)",
        filename,
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError("Cannot find learning rate in filename: {0}".format(filename))

    mantissa_text = match.group("mantissa").replace("p", ".")
    exponent = int(match.group("exponent"))
    mantissa = float(mantissa_text)
    learning_rate = mantissa * (10.0 ** (-exponent))

    if mantissa.is_integer():
        mantissa_label = str(int(mantissa))
    else:
        mantissa_label = str(mantissa).rstrip("0").rstrip(".")

    return learning_rate, "lr{0}e-{1}".format(mantissa_label, exponent)


def parse_seed(filename: str, text: str) -> Optional[int]:
    match = re.search(r"_sd(\d+)", filename, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))

    match = re.search(r"\[Seed\]\s*seed\s*=\s*(\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))

    return None


def parse_epoch_values(text: str) -> List[float]:
    values = []
    pattern = re.compile(r"['\"]epoch['\"]\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)")
    for match in pattern.finditer(text):
        values.append(float(match.group(1)))
    return values


def parse_eval_records(text: str) -> List[Tuple[float, float]]:
    """Return (validation_loss, epoch) records from eval_loss lines."""
    records = []
    for line in text.splitlines():
        if "eval_loss" not in line or "epoch" not in line:
            continue

        loss_match = re.search(
            r"['\"]eval_loss['\"]\s*:\s*['\"]?([-+0-9.eE]+)", line
        )
        epoch_match = re.search(
            r"['\"]epoch['\"]\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)", line
        )
        if loss_match and epoch_match:
            records.append((float(loss_match.group(1)), float(epoch_match.group(1))))
    return records


def parse_full_precision_validation_records(text: str) -> List[Tuple[int, float]]:
    """Return deduplicated (step, full_precision_val_loss) records."""
    ordered: List[Tuple[int, float]] = []
    index_by_step: Dict[int, int] = {}

    for line in text.splitlines():
        if "'phase': 'FinetuneQA'" not in line or "'val1_loss':" not in line:
            continue

        step_match = re.search(r"['\"]step['\"]\s*:\s*(\d+)", line)
        loss_match = re.search(
            r"['\"]val1_loss['\"]\s*:\s*([-+0-9.eE]+)", line
        )
        if not step_match or not loss_match:
            continue

        step = int(step_match.group(1))
        loss = float(loss_match.group(1))

        if step in index_by_step:
            ordered[index_by_step[step]] = (step, loss)
        else:
            index_by_step[step] = len(ordered)
            ordered.append((step, loss))

    return ordered


def infer_steps_per_epoch(
    full_records: Sequence[Tuple[int, float]],
    eval_records: Sequence[Tuple[float, float]],
) -> Optional[int]:
    """Infer steps per epoch from logged evaluation steps."""
    positive_steps = sorted(set(step for step, _ in full_records if step > 0))
    if not positive_steps:
        return None

    # When eval records include their epoch, estimate step/epoch directly.
    positive_eval = [(loss, epoch) for loss, epoch in eval_records if epoch > 0]
    positive_full = [(step, loss) for step, loss in full_records if step > 0]
    ratios = []

    if len(positive_eval) == len(positive_full):
        for (step, _), (_, epoch) in zip(positive_full, positive_eval):
            if epoch > 0:
                ratios.append(int(round(step / epoch)))

    if ratios and all(value == ratios[0] for value in ratios):
        return ratios[0]

    # Fallback for regularly spaced evaluation steps.
    return reduce(math.gcd, positive_steps)


def pair_validation_loss_with_epoch(
    full_records: Sequence[Tuple[int, float]],
    eval_records: Sequence[Tuple[float, float]],
    steps_per_epoch: Optional[int],
) -> List[Tuple[float, float]]:
    """Return full-precision (loss, epoch) pairs when possible."""
    positive_full = [(step, loss) for step, loss in full_records if step > 0]
    positive_eval = [(loss, epoch) for loss, epoch in eval_records if epoch > 0]

    pairs: List[Tuple[float, float]] = []

    # The supplied logs have one full-precision val record for each eval record.
    if positive_full and len(positive_full) == len(positive_eval):
        for (_, full_loss), (_, epoch) in zip(positive_full, positive_eval):
            pairs.append((full_loss, epoch))
    elif positive_full and steps_per_epoch:
        for step, full_loss in positive_full:
            pairs.append((full_loss, float(step) / float(steps_per_epoch)))
    elif eval_records:
        pairs.extend(eval_records)

    # Include epoch 0 only when no positive-epoch validation record exists.
    if not pairs:
        zero_full = [(loss, 0.0) for step, loss in full_records if step == 0]
        if zero_full:
            pairs.extend(zero_full)

    return pairs


def detect_or_infer_batch_size(
    text: str,
    train_examples: Optional[int],
    steps_per_epoch: Optional[int],
) -> Tuple[Optional[int], str]:
    """Detect an explicit batch size or infer the effective batch size."""
    explicit_patterns = [
        r"\bper_device_train_batch_size\b\s*[=:]\s*(\d+)",
        r"\btrain_batch_size\b\s*[=:]\s*(\d+)",
        r"\bglobal_batch_size\b\s*[=:]\s*(\d+)",
        r"\bbatch_size\b\s*[=:]\s*(\d+)",
    ]
    explicit = extract_first_int(text, explicit_patterns)
    if explicit is not None:
        return explicit, "explicitly logged"

    if train_examples and steps_per_epoch and steps_per_epoch > 0:
        inferred = int(math.ceil(float(train_examples) / float(steps_per_epoch)))
        return inferred, "inferred from train examples / steps per epoch"

    return None, "not available"


def parse_log(path: Path) -> RunResult:
    text = read_text(path)
    model_name = parse_model_name(path.name)
    learning_rate, learning_rate_label = parse_learning_rate_from_filename(path.name)
    seed = parse_seed(path.name, text)

    model_parameters = extract_first_int(
        text,
        [
            r"^Total parameters:\s*([\d,]+)",
            r"['\"]total_params['\"]\s*:\s*([\d,]+)",
        ],
    )
    train_examples = extract_first_int(
        text,
        [r"\[Data\]\s*train examples\s*=\s*([\d,]+)"],
    )

    eval_records = parse_eval_records(text)
    full_records = parse_full_precision_validation_records(text)
    steps_per_epoch = infer_steps_per_epoch(full_records, eval_records)

    validation_pairs = pair_validation_loss_with_epoch(
        full_records, eval_records, steps_per_epoch
    )
    if not validation_pairs:
        raise ValueError("No validation loss records found in {0}".format(path.name))

    best_val_loss, best_epoch = min(validation_pairs, key=lambda item: item[0])

    epoch_values = parse_epoch_values(text)
    if epoch_values:
        max_epoch = max(epoch_values)
    else:
        max_epoch = max(epoch for _, epoch in validation_pairs)

    batch_size, batch_size_source = detect_or_infer_batch_size(
        text, train_examples, steps_per_epoch
    )

    return RunResult(
        source_file=path.name,
        model_name=model_name,
        learning_rate=learning_rate,
        learning_rate_label=learning_rate_label,
        seed=seed,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        model_parameters=model_parameters,
        batch_size=batch_size,
        batch_size_source=batch_size_source,
        max_epoch=max_epoch,
        steps_per_epoch=steps_per_epoch,
        train_examples=train_examples,
    )


def find_excel_file(folder: Path) -> Path:
    preferred = folder / DEFAULT_EXCEL_NAME
    if preferred.exists():
        return preferred

    candidates = sorted(
        path
        for path in folder.glob("*.xlsx")
        if not path.name.startswith("~$")
        and ".backup" not in path.stem.lower()
        and path.name != "Ablation_code2_updated.xlsx"
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError("No .xlsx file found in {0}".format(folder))

    raise RuntimeError(
        "Multiple .xlsx files were found. Set DEFAULT_EXCEL_NAME at the top of the script."
    )


def normalize_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def parse_lr_header(value: object) -> Optional[float]:
    text = normalize_text(value).lower().replace(" ", "")
    match = re.fullmatch(r"lr(\d+(?:\.\d+)?)e-?(\d+)", text)
    if not match:
        return None
    return float(match.group(1)) * (10.0 ** (-int(match.group(2))))


def nearly_equal(a: float, b: float) -> bool:
    tolerance = max(abs(a), abs(b), 1.0) * 1e-12
    return abs(a - b) <= tolerance


def locate_main_sheet(workbook: Workbook):
    for worksheet in workbook.worksheets:
        headers = [normalize_text(cell.value).lower() for cell in worksheet[1]]
        if "name" in headers and "param" in headers:
            return worksheet
    raise ValueError("No worksheet with Name and Param headers was found.")


def header_map(worksheet) -> Dict[str, int]:
    return {
        normalize_text(cell.value).lower(): cell.column
        for cell in worksheet[1]
        if normalize_text(cell.value)
    }


def find_or_add_model_row(worksheet, name_column: int, model_name: str) -> int:
    for row in range(2, worksheet.max_row + 1):
        if normalize_text(worksheet.cell(row=row, column=name_column).value) == model_name:
            return row

    new_row = worksheet.max_row + 1
    worksheet.cell(row=new_row, column=name_column, value=model_name)
    return new_row


def find_or_add_lr_column(worksheet, learning_rate: float, label: str) -> int:
    for cell in worksheet[1]:
        header_lr = parse_lr_header(cell.value)
        if header_lr is not None and nearly_equal(header_lr, learning_rate):
            return cell.column

    new_column = worksheet.max_column + 1
    worksheet.cell(row=1, column=new_column, value=label)
    return new_column


def format_epoch(epoch: float) -> object:
    rounded = round(epoch)
    if abs(epoch - rounded) < 1e-9:
        return int(rounded)
    return epoch


def upsert_details_sheet(workbook: Workbook, results: Sequence[RunResult]) -> None:
    headers = [
        "Name",
        "Learning Rate",
        "Best Validation Loss",
        "Best Epoch",
        "Model Parameters",
        "Batch Size",
        "Batch Size Source",
        "Maximum Epoch Reached",
        "Steps per Epoch",
        "Training Examples",
        "Seed",
        "Source File",
    ]

    if DETAILS_SHEET_NAME in workbook.sheetnames:
        worksheet = workbook[DETAILS_SHEET_NAME]
    else:
        worksheet = workbook.create_sheet(DETAILS_SHEET_NAME)

    # Ensure the expected header row exists.
    for column, header in enumerate(headers, start=1):
        worksheet.cell(row=1, column=column, value=header)

    header_index = {header: index + 1 for index, header in enumerate(headers)}

    # Existing rows are keyed by source filename, so rerunning updates rather than duplicates.
    row_by_source: Dict[str, int] = {}
    source_column = header_index["Source File"]
    for row in range(2, worksheet.max_row + 1):
        source = normalize_text(worksheet.cell(row=row, column=source_column).value)
        if source:
            row_by_source[source] = row

    for result in results:
        row = row_by_source.get(result.source_file)
        if row is None:
            row = worksheet.max_row + 1
            row_by_source[result.source_file] = row

        values = {
            "Name": result.model_name,
            "Learning Rate": result.learning_rate,
            "Best Validation Loss": result.best_val_loss,
            "Best Epoch": format_epoch(result.best_epoch),
            "Model Parameters": result.model_parameters,
            "Batch Size": result.batch_size,
            "Batch Size Source": result.batch_size_source,
            "Maximum Epoch Reached": format_epoch(result.max_epoch),
            "Steps per Epoch": result.steps_per_epoch,
            "Training Examples": result.train_examples,
            "Seed": result.seed,
            "Source File": result.source_file,
        }
        for header, value in values.items():
            worksheet.cell(row=row, column=header_index[header], value=value)

    # Simple readable formatting.
    fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row in range(2, worksheet.max_row + 1):
        worksheet.cell(row=row, column=header_index["Learning Rate"]).number_format = "0.00E+00"
        worksheet.cell(row=row, column=header_index["Best Validation Loss"]).number_format = "0.000000"
        worksheet.cell(row=row, column=header_index["Model Parameters"]).number_format = "#,##0"
        worksheet.cell(row=row, column=header_index["Training Examples"]).number_format = "#,##0"

    widths = {
        "Name": 14,
        "Learning Rate": 15,
        "Best Validation Loss": 21,
        "Best Epoch": 12,
        "Model Parameters": 18,
        "Batch Size": 12,
        "Batch Size Source": 43,
        "Maximum Epoch Reached": 23,
        "Steps per Epoch": 16,
        "Training Examples": 18,
        "Seed": 10,
        "Source File": 52,
    }
    for header, width in widths.items():
        worksheet.column_dimensions[get_column_letter(header_index[header])].width = width

    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = "A1:{0}{1}".format(
        get_column_letter(len(headers)), worksheet.max_row
    )


def update_main_matrix(workbook: Workbook, results: Sequence[RunResult]) -> None:
    worksheet = locate_main_sheet(workbook)
    headers = header_map(worksheet)
    name_column = headers["name"]
    param_column = headers["param"]

    # If multiple files map to the same model/LR cell, place the lowest loss there.
    grouped: Dict[Tuple[str, float], List[RunResult]] = {}
    for result in results:
        grouped.setdefault((result.model_name, result.learning_rate), []).append(result)

    for (model_name, learning_rate), group in grouped.items():
        selected = min(group, key=lambda result: result.best_val_loss)
        row = find_or_add_model_row(worksheet, name_column, model_name)
        lr_column = find_or_add_lr_column(
            worksheet, learning_rate, selected.learning_rate_label
        )

        parameter_values = [
            result.model_parameters
            for result in group
            if result.model_parameters is not None
        ]
        if parameter_values:
            worksheet.cell(row=row, column=param_column, value=parameter_values[0])
            worksheet.cell(row=row, column=param_column).number_format = "#,##0"

        loss_cell = worksheet.cell(row=row, column=lr_column)
        loss_cell.value = selected.best_val_loss
        loss_cell.number_format = "0.000000"

        comment_lines = [
            "Selected lowest validation loss for this model and learning rate.",
            "Best validation loss: {0:.12g}".format(selected.best_val_loss),
            "Corresponding epoch: {0}".format(format_epoch(selected.best_epoch)),
            "Model parameters: {0}".format(
                "N/A"
                if selected.model_parameters is None
                else "{0:,}".format(selected.model_parameters)
            ),
            "Batch size: {0}".format(
                "N/A" if selected.batch_size is None else selected.batch_size
            ),
            "Maximum epoch reached: {0}".format(format_epoch(selected.max_epoch)),
            "Seed: {0}".format("N/A" if selected.seed is None else selected.seed),
            "Source file: {0}".format(selected.source_file),
        ]
        if len(group) > 1:
            comment_lines.append(
                "Compared {0} files mapped to this cell.".format(len(group))
            )
        loss_cell.comment = Comment("\n".join(comment_lines), "Python log processor")

    # Make newly added headers readable without changing the existing design heavily.
    for cell in worksheet[1]:
        cell.alignment = Alignment(horizontal="center", vertical="center")
    worksheet.freeze_panes = worksheet.freeze_panes or "A2"


def backup_workbook(excel_path: Path) -> Optional[Path]:
    if not CREATE_BACKUP:
        return None

    backup_path = excel_path.with_name(excel_path.stem + ".backup" + excel_path.suffix)
    shutil.copy2(str(excel_path), str(backup_path))
    return backup_path


def print_result(result: RunResult) -> None:
    batch_text = "N/A" if result.batch_size is None else str(result.batch_size)
    print("\nFile: {0}".format(result.source_file))
    print("  Model: {0}".format(result.model_name))
    print("  Learning rate: {0:.6g}".format(result.learning_rate))
    print("  Lowest validation loss: {0:.12g}".format(result.best_val_loss))
    print("  Corresponding epoch: {0}".format(format_epoch(result.best_epoch)))
    print(
        "  Model parameters: {0}".format(
            "N/A"
            if result.model_parameters is None
            else "{0:,}".format(result.model_parameters)
        )
    )
    print("  Batch size: {0} ({1})".format(batch_text, result.batch_size_source))
    print("  Maximum epoch reached: {0}".format(format_epoch(result.max_epoch)))


def main() -> int:
    try:
        excel_path = find_excel_file(SCRIPT_DIR)
    except Exception as exc:
        print("ERROR: {0}".format(exc))
        return 1

    out_files = sorted(SCRIPT_DIR.glob(OUT_FILE_GLOB))
    if not out_files:
        print("ERROR: No files matching {0} were found in {1}".format(OUT_FILE_GLOB, SCRIPT_DIR))
        return 1

    print("Excel file: {0}".format(excel_path.name))
    print("Found {0} .out file(s).".format(len(out_files)))

    results: List[RunResult] = []
    failures: List[Tuple[str, str]] = []

    for path in out_files:
        try:
            result = parse_log(path)
            results.append(result)
            print_result(result)
        except Exception as exc:
            failures.append((path.name, str(exc)))
            print("\nWARNING: skipped {0}: {1}".format(path.name, exc))

    if not results:
        print("ERROR: None of the .out files could be processed.")
        return 1

    try:
        backup_path = backup_workbook(excel_path)
        workbook = load_workbook(str(excel_path))
        update_main_matrix(workbook, results)
        upsert_details_sheet(workbook, results)
        workbook.save(str(excel_path))
    except PermissionError:
        print(
            "ERROR: The Excel file could not be saved. Close it in Excel and run the script again."
        )
        return 1
    except Exception as exc:
        print("ERROR while updating workbook: {0}".format(exc))
        return 1

    print("\nUpdated workbook: {0}".format(excel_path))
    if backup_path is not None:
        print("Backup created: {0}".format(backup_path))
    print("Successfully processed: {0}".format(len(results)))
    print("Skipped: {0}".format(len(failures)))

    if failures:
        for filename, message in failures:
            print("  - {0}: {1}".format(filename, message))

    return 0


if __name__ == "__main__":
    sys.exit(main())

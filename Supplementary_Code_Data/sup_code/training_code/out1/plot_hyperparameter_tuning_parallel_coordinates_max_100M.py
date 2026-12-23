#!/usr/bin/env python3

from pathlib import Path
import math
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle
from openpyxl import load_workbook


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_EXCEL = SCRIPT_DIR / "Ablation_code_filled.xlsx"
SHEET_NAME = "Sheet1"

OUTPUT_IMAGE = SCRIPT_DIR / "hyperparameter_tuning_parallel_coordinates_banded_curved_max_100M.png"
OUTPUT_PDF = SCRIPT_DIR / "hyperparameter_tuning_parallel_coordinates_banded_curved_max_100M.pdf"


# ---------------------------------------------------------------------------
# Plot configuration
# ---------------------------------------------------------------------------

# Learning Rate is removed. Validation Loss remains last on the right.
PLOT_COLUMNS = [
    "Layers",
    "emb_dim",
    "ffn_neurons",
    "q_heads",
    "kv_heads",
    "Vocab",
    "Validation Loss",
]

DISPLAY_NAMES = {
    "Layers": "Layers",
    "emb_dim": "Embedding\ndimension",
    "ffn_neurons": "Feedforward\nneurons",
    "q_heads": "Query\nheads",
    "kv_heads": "Key-value\nheads",
    "Vocab": "Vocabulary\nsize",
    "Validation Loss": "Lowest\nvalidation loss",
}

FIGURE_SIZE = (22, 12)
LINE_WIDTH = 1.55
LINE_ALPHA = 0.78
AXIS_TITLE_SIZE = 19
TICK_SIZE = 15
TITLE_SIZE = 24
COLOR_MAP = "viridis_r"#"inferno_r"#
SHOW_FIGURE = True

# Every discrete hyperparameter value gets a vertical band rather than a point.
BAND_MARGIN = 0.035
BAND_INNER_PADDING = 0.12
AXIS_HALF_WIDTH = 0.06

# Plot only models with parameter counts less than or equal to this value.
# Set this to None to disable the parameter-count limit.
MAX_PARAMETERS = 100_000_000


def to_finite_float(value):
    """Convert a cell value to a finite float. Return None for empty/NaN."""
    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if not value:
            return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def parse_learning_rate(header):
    """
    Convert a learning-rate column name to a number.

    Examples:
      lr1e-4 -> 1e-4
      lr5e-5 -> 5e-5
      lr1e-5 -> 1e-5

    It also accepts compact names such as lr1e4 and interprets them as 1e-4.
    """
    text = str(header).strip().lower()

    if not text.startswith("lr"):
        return None

    body = text[2:]
    match = re.fullmatch(r"([0-9]*\.?[0-9]+)e([+-]?\d+)", body)

    if not match:
        return None

    mantissa = float(match.group(1))
    exponent_text = match.group(2)

    if exponent_text.startswith(("+", "-")):
        exponent = int(exponent_text)
    else:
        exponent = -int(exponent_text)

    learning_rate = mantissa * (10.0 ** exponent)
    return learning_rate if math.isfinite(learning_rate) else None


def parse_vocab(value):
    """Convert values such as 2K and 4K to 2048 and 4096."""
    numeric_value = to_finite_float(value)
    if numeric_value is not None:
        return numeric_value

    if not isinstance(value, str):
        return None

    text = value.strip().upper().replace(",", "")
    match = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([KM])", text)

    if not match:
        return None

    amount = float(match.group(1))
    unit = match.group(2)

    if unit == "K":
        return amount * 1024
    if unit == "M":
        return amount * 1024 * 1024

    return None


def convert_hyperparameter(column, value):
    """Convert a workbook hyperparameter to a finite numeric value."""
    if column == "Vocab":
        return parse_vocab(value)

    return to_finite_float(value)


def find_table_blocks(worksheet):
    """Find side-by-side tables by locating every 'Name' cell in row 1."""
    name_columns = []

    for column_index in range(1, worksheet.max_column + 1):
        header = worksheet.cell(row=1, column=column_index).value
        if str(header).strip().lower() == "name":
            name_columns.append(column_index)

    if not name_columns:
        raise ValueError("No table beginning with a 'Name' header was found.")

    blocks = []

    for index, start_column in enumerate(name_columns):
        if index + 1 < len(name_columns):
            end_column = name_columns[index + 1] - 1
        else:
            end_column = worksheet.max_column

        header_map = {}

        for column_index in range(start_column, end_column + 1):
            header = worksheet.cell(row=1, column=column_index).value

            if header is None or str(header).strip() == "":
                continue

            header_map[str(header).strip()] = column_index

        blocks.append(header_map)

    return blocks


def read_runs_from_excel():
    """
    Read every available model-learning-rate result from Sheet1.

    Each nonempty learning-rate cell becomes one run. Blank hyperparameter
    cells are inherited from the preceding row within each table block.
    """
    if not INPUT_EXCEL.exists():
        raise FileNotFoundError(
            f"Excel file not found:\n{INPUT_EXCEL}\n\n"
            "Place this script in the same folder as Ablation_code_filled.xlsx."
        )

    workbook = load_workbook(INPUT_EXCEL, data_only=True, read_only=True)

    if SHEET_NAME not in workbook.sheetnames:
        raise KeyError(
            f"Sheet '{SHEET_NAME}' was not found. "
            f"Available sheets: {workbook.sheetnames}"
        )

    worksheet = workbook[SHEET_NAME]
    table_blocks = find_table_blocks(worksheet)

    required_hyperparameters = [
        column
        for column in PLOT_COLUMNS
        if column != "Validation Loss"
    ]

    runs = []
    skipped_incomplete = 0
    skipped_above_parameter_limit = 0

    for header_map in table_blocks:
        if "Name" not in header_map:
            continue

        learning_rate_headers = [
            header
            for header in header_map
            if parse_learning_rate(header) is not None
        ]

        inherited_values = {}

        for row_index in range(2, worksheet.max_row + 1):
            model_name = worksheet.cell(
                row=row_index,
                column=header_map["Name"],
            ).value

            if model_name is None or str(model_name).strip() == "":
                continue

            if "Param" not in header_map:
                raise KeyError("The Excel table does not contain a 'Param' column.")

            parameter_count = to_finite_float(
                worksheet.cell(
                    row=row_index,
                    column=header_map["Param"],
                ).value
            )

            if parameter_count is None:
                skipped_incomplete += 1
                continue

            if (
                MAX_PARAMETERS is not None
                and parameter_count > MAX_PARAMETERS
            ):
                skipped_above_parameter_limit += 1
                continue

            base_values = {}
            base_is_complete = True

            for column in required_hyperparameters:
                if column not in header_map:
                    base_is_complete = False
                    break

                cell_value = worksheet.cell(
                    row=row_index,
                    column=header_map[column],
                ).value

                converted_value = convert_hyperparameter(column, cell_value)

                if converted_value is not None:
                    inherited_values[column] = converted_value
                else:
                    converted_value = inherited_values.get(column)

                if converted_value is None:
                    base_is_complete = False
                    break

                base_values[column] = converted_value

            for lr_header in learning_rate_headers:
                validation_loss = to_finite_float(
                    worksheet.cell(
                        row=row_index,
                        column=header_map[lr_header],
                    ).value
                )

                if validation_loss is None:
                    continue

                if not base_is_complete:
                    skipped_incomplete += 1
                    continue

                run = {
                    "Name": str(model_name).strip(),
                    "Param": parameter_count,
                    **base_values,
                    "Validation Loss": validation_loss,
                }

                if all(
                    value is not None and math.isfinite(float(value))
                    for value in (run[column] for column in PLOT_COLUMNS)
                ):
                    runs.append(run)
                else:
                    skipped_incomplete += 1

    workbook.close()

    if not runs:
        raise RuntimeError("No complete hyperparameter-tuning results were found.")

    print(f"Complete runs plotted: {len(runs)}")
    print(f"Incomplete nonempty runs skipped: {skipped_incomplete}")
    print(
        "Models above the parameter limit skipped: "
        f"{skipped_above_parameter_limit}"
    )
    if MAX_PARAMETERS is not None:
        print(f"Parameter upper bound: {MAX_PARAMETERS:,}")

    return runs


def format_tick(column, value):
    """Format tick labels for each parallel axis."""
    if column == "Validation Loss":
        return f"{value:.4f}"

    # if column == "Vocab":
    #     if value >= 1024 and value % 1024 == 0:
    #         return f"{int(value / 1024)}K"
    #     return f"{int(value):,}"

    if column in {
        "Layers",
        "emb_dim",
        "ffn_neurons",
        "q_heads",
        "kv_heads",
    }:
        return f"{int(round(value)):,}"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"

    if float(value).is_integer():
        return f"{int(value):,}"

    return f"{value:g}"


def build_dimension(column, values):
    """
    Build one plotting dimension.

    Discrete hyperparameter columns use equal-height vertical bands so the
    figure uses the full available space. Validation Loss stays continuous.
    """
    numeric_values = np.array([float(value) for value in values])

    if column == "Validation Loss":
        unique_values = np.array(sorted(set(numeric_values)))
        minimum = float(unique_values.min())
        maximum = float(unique_values.max())

        if math.isclose(minimum, maximum):
            minimum -= 0.5
            maximum += 0.5

        def normalize(value):
            return (float(value) - minimum) / (maximum - minimum)

        tick_values = np.linspace(minimum, maximum, 6)
        tick_positions = np.array([normalize(value) for value in tick_values])

        return {
            "column": column,
            "type": "continuous",
            "minimum": minimum,
            "maximum": maximum,
            "normalize": normalize,
            "tick_values": tick_values,
            "tick_positions": tick_positions,
        }

    # Discrete hyperparameter axis with equal-height ranges.
    unique_values = np.array(sorted(set(numeric_values)))
    count = len(unique_values)

    if count == 1:
        centers = np.array([0.5])
        lower_edges = np.array([BAND_MARGIN])
        upper_edges = np.array([1.0 - BAND_MARGIN])
    else:
        band_edges = np.linspace(BAND_MARGIN, 1.0 - BAND_MARGIN, count + 1)
        lower_edges = band_edges[:-1]
        upper_edges = band_edges[1:]
        centers = (lower_edges + upper_edges) / 2.0

    bands = {
        float(value): (float(low), float(high), float(center))
        for value, low, high, center in zip(
            unique_values,
            lower_edges,
            upper_edges,
            centers,
        )
    }

    return {
        "column": column,
        "type": "banded",
        "tick_values": unique_values,
        "tick_positions": centers,
        "bands": bands,
    }


def assign_positions_within_bands(runs, dimensions):
    """
    Assign y-positions to all runs.

    For banded axes, each unique hyperparameter value gets a vertical range.
    Runs sharing that value are spread inside that range.
    """
    positions = {
        run["Name"]: {}
        for run in runs
    }

    for dimension in dimensions:
        column = dimension["column"]

        if dimension["type"] == "continuous":
            for run in runs:
                positions[run["Name"]][column] = dimension["normalize"](run[column])
            continue

        groups = {}
        for run in runs:
            groups.setdefault(float(run[column]), []).append(run)

        for value, grouped_runs in groups.items():
            low, high, center = dimension["bands"][float(value)]
            band_height = high - low
            inner_low = low + BAND_INNER_PADDING * band_height
            inner_high = high - BAND_INNER_PADDING * band_height

            grouped_runs = sorted(
                grouped_runs,
                key=lambda run: (run["Validation Loss"], run["Name"]),
            )

            if len(grouped_runs) == 1:
                y_positions = [center]
            else:
                y_positions = np.linspace(inner_low, inner_high, len(grouped_runs))

            for run, y_position in zip(grouped_runs, y_positions):
                positions[run["Name"]][column] = float(y_position)

    return positions


def make_smooth_path(x_positions, y_positions):
    """Create a smooth cubic Bézier path through all parallel axes."""
    vertices = [(x_positions[0], y_positions[0])]
    codes = [MplPath.MOVETO]

    for index in range(len(x_positions) - 1):
        x_start = x_positions[index]
        x_end = x_positions[index + 1]
        y_start = y_positions[index]
        y_end = y_positions[index + 1]
        x_middle = (x_start + x_end) / 2.0

        vertices.extend(
            [
                (x_middle, y_start),
                (x_middle, y_end),
                (x_end, y_end),
            ]
        )
        codes.extend(
            [
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
            ]
        )

    return MplPath(vertices, codes)


def draw_axis_background(axis, x_position, dimension):
    """Draw the visible ranges for one axis."""
    if dimension["type"] == "continuous":
        axis.plot(
            [x_position, x_position],
            [0, 1],
            linewidth=1.6,
            color="black",
            zorder=3,
        )
        return

    for band_index, tick_value in enumerate(dimension["tick_values"]):
        low, high, center = dimension["bands"][float(tick_value)]

        fill_color = "#eeeeee" if band_index % 2 == 0 else "#dcdcdc"

        rectangle = Rectangle(
            (x_position - AXIS_HALF_WIDTH, low),
            2 * AXIS_HALF_WIDTH,
            high - low,
            facecolor=fill_color,
            edgecolor="none",
            alpha=0.55,
            zorder=0,
        )
        axis.add_patch(rectangle)

    axis.plot(
        [x_position, x_position],
        [0, 1],
        linewidth=1.6,
        color="black",
        zorder=3,
    )


def plot_parallel_coordinates(runs):
    """Create and save the static parallel-coordinates figure."""
    dimensions = [
        build_dimension(column, [run[column] for run in runs])
        for column in PLOT_COLUMNS
    ]

    positions = assign_positions_within_bands(runs, dimensions)

    x_positions = np.arange(len(PLOT_COLUMNS), dtype=float)

    losses = np.array([run["Validation Loss"] for run in runs], dtype=float)
    color_minimum = float(losses.min())
    color_maximum = float(losses.max())

    if math.isclose(color_minimum, color_maximum):
        color_minimum -= 1e-9
        color_maximum += 1e-9

    color_normalization = Normalize(vmin=color_minimum, vmax=color_maximum)
    color_map = plt.get_cmap(COLOR_MAP)

    fig, axis = plt.subplots(figsize=FIGURE_SIZE)

    # Background bands first.
    for axis_index, dimension in enumerate(dimensions):
        x_position = x_positions[axis_index]
        draw_axis_background(axis, x_position, dimension)

    # Plot higher losses first so lower-loss lines remain visible on top.
    sorted_runs = sorted(
        runs,
        key=lambda run: run["Validation Loss"],
        reverse=True,
    )

    for run in sorted_runs:
        y_positions = [
            positions[run["Name"]][dimension["column"]]
            for dimension in dimensions
        ]

        path = make_smooth_path(x_positions, y_positions)
        line_color = color_map(color_normalization(run["Validation Loss"]))

        patch = PathPatch(
            path,
            facecolor="none",
            edgecolor=line_color,
            linewidth=LINE_WIDTH,
            alpha=LINE_ALPHA,
            zorder=2,
            capstyle="round",
            joinstyle="round",
        )
        axis.add_patch(patch)

    # Ticks, labels, and axis titles.
    for axis_index, dimension in enumerate(dimensions):
        x_position = x_positions[axis_index]

        for tick_position, tick_value in zip(
            dimension["tick_positions"],
            dimension["tick_values"],
        ):
            axis.plot(
                [x_position - 0.03, x_position + 0.03],
                [tick_position, tick_position],
                linewidth=1.1,
                color="black",
                zorder=4,
            )

            text_x = x_position - 0.08
            horizontal_alignment = "right"

            if axis_index == len(dimensions) - 1:
                text_x = x_position + 0.08
                horizontal_alignment = "left"

            axis.text(
                text_x,
                tick_position,
                format_tick(dimension["column"], tick_value),
                ha=horizontal_alignment,
                va="center",
                fontsize=TICK_SIZE,
                zorder=5,
            )

        axis.text(
            x_position,
            1.065,
            DISPLAY_NAMES.get(dimension["column"], dimension["column"]),
            ha="center",
            va="bottom",
            fontsize=AXIS_TITLE_SIZE,
            fontweight="bold",
            zorder=5,
        )

    scalar_mappable = ScalarMappable(norm=color_normalization, cmap=color_map)
    scalar_mappable.set_array([])

    color_bar = fig.colorbar(
        scalar_mappable,
        ax=axis,
        pad=0.04,
        fraction=0.04,
    )
    color_bar.set_label(
        "Lowest validation loss (lower is better)",
        fontsize=16,
    )
    color_bar.ax.tick_params(labelsize=14)

    axis.set_xlim(x_positions[0] - 0.35, x_positions[-1] + 0.65)
    axis.set_ylim(-0.02, 1.08)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)

    axis.set_title(
        "Results of Hyperparameter Tuning",
        fontsize=TITLE_SIZE,
        pad=50,
        fontweight="bold",
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")

    print(f"Saved PNG: {OUTPUT_IMAGE}")
    print(f"Saved PDF: {OUTPUT_PDF}")

    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)


def main():
    runs = read_runs_from_excel()
    plot_parallel_coordinates(runs)


if __name__ == "__main__":
    main()

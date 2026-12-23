#!/usr/bin/env python3

from pathlib import Path
import math
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

MIN_EPOCH = 0
MAX_EPOCH = 15

# Keep only models with parameter counts less than or equal to this value.
# Set to None to disable the filter.
MAX_PARAMETERS = 100_000_000

# Highlight M28 because it is the best model.
BEST_MODEL_CODE = "M28"

VAL_COLOR = "gray"
TRAIN_COLOR = "tab:blue"
BEST_VAL_COLOR = "tab:orange"
BEST_TRAIN_COLOR = "tab:red"

# Transparent curves make dense collections of runs readable.
VAL_ALPHA = 0.18
TRAIN_ALPHA = 0.18
BEST_VAL_ALPHA = 0.9
BEST_TRAIN_ALPHA = 0.9

LINE_WIDTH = 0.9
BEST_LINE_WIDTH = 1.8
MARKER_SIZE = 1.8
BEST_MARKER_SIZE = 2.6

# Compact figure with large, readable text.
FIGURE_SIZE = (6.5, 4.5)
TITLE_SIZE = 16
AXIS_LABEL_SIZE = 14
TICK_LABEL_SIZE = 12
LEGEND_SIZE = 12

SHOW_LEGEND = False  # Set to True if plotting only a small number of files.

VAL_ONLY_FIGURE = SCRIPT_DIR / "validation_loss_all_runs.png"
TRAIN_ONLY_FIGURE = SCRIPT_DIR / "training_loss_all_runs.png"
BOTH_FIGURE = SCRIPT_DIR / "training_and_validation_loss_all_runs.png"

# Fourth figure: training loss with model names at the end of the curves.
TRAIN_LABELED_FIGURE = SCRIPT_DIR / "training_loss_all_runs_labeled.png"

# Extra room and label settings for the fourth figure.
LABELED_FIGURE_SIZE = (8.0, 6.0)
MODEL_LABEL_SIZE = 8
MODEL_LABEL_X = MAX_EPOCH + 0.35
MODEL_LABEL_MIN_GAP = 0.014


# ---------------------------------------------------------------------------
# Log patterns
# ---------------------------------------------------------------------------

# Example:
# {'phase': 'FinetuneQA', 'step': 3565, ..., 'train_loss': 3.745580808080808, ...}
TRAIN_PHASE_PATTERN = re.compile(
    r"'phase'\s*:\s*'FinetuneQA'.*?"
    r"'train_loss'\s*:\s*(?P<loss>[-+0-9.eE]+)"
)

# Example:
# {'loss': '3.746', 'grad_norm': '5.586', 'learning_rate': '0.0001', 'epoch': '1'}
TRAIN_EPOCH_PATTERN = re.compile(
    r"'loss'\s*:\s*'?(?P<loss>[-+0-9.eE]+)'?.*?"
    r"'epoch'\s*:\s*'?(?P<epoch>[-+0-9.eE]+)'?"
)

# Example:
# {'eval_loss': '2.338', ..., 'epoch': '1'}
EVAL_PATTERN = re.compile(
    r"'eval_loss'\s*:\s*'?(?P<loss>[-+0-9.eE]+)'?.*?"
    r"'epoch'\s*:\s*'?(?P<epoch>[-+0-9.eE]+)'?"
)

# Example:
# {'val1_loss': '9.81', ..., 'epoch': 0}
VAL_WITH_EPOCH_PATTERN = re.compile(
    r"'val1_loss'\s*:\s*'?(?P<loss>[-+0-9.eE]+)'?.*?"
    r"'epoch'\s*:\s*'?(?P<epoch>[-+0-9.eE]+)'?"
)

# Example:
# {'phase': 'FinetuneQA', 'step': 3565, ..., 'val1_loss': 2.3384344577789307, ...}
FULL_PRECISION_VAL_PATTERN = re.compile(
    r"'phase'\s*:\s*'FinetuneQA'.*?"
    r"'val1_loss'\s*:\s*(?P<loss>[-+0-9.eE]+)"
)

TOTAL_PARAMS_PATTERN = re.compile(
    r"Total parameters:\s*(?P<params>[\d,]+)"
)


def natural_sort_key(path: Path):
    """Sort filenames by model number, learning rate, seed, then name."""
    name = path.name

    model_match = re.search(r"(?:^|[-_])M(\d+)(?:[-_]|$)", name, re.IGNORECASE)
    lr_match = re.search(r"(?:^|[-_])lr([0-9eE+-]+)(?:[-_.]|$)", name)
    seed_match = re.search(r"(?:^|[-_])sd(\d+)(?:[-_.]|$)", name, re.IGNORECASE)

    model_number = int(model_match.group(1)) if model_match else float("inf")
    learning_rate = lr_match.group(1) if lr_match else ""
    seed = int(seed_match.group(1)) if seed_match else float("inf")

    return model_number, learning_rate, seed, name


def get_model_code(path: Path):
    """Return model code such as M28 from a filename."""
    match = re.search(r"(?:^|[-_])(M\d+)(?:[-_]|$)", path.stem, re.IGNORECASE)
    if not match:
        return None
    return match.group(1).upper()


def extract_total_parameters(out_file: Path):
    """Extract the total parameter count from a log file."""
    with out_file.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            match = TOTAL_PARAMS_PATTERN.search(line)
            if match:
                return int(match.group("params").replace(",", ""))
    return None


def extract_train_and_validation_losses(out_file: Path):
    """
    Return:
      train_losses: {epoch: train_loss}
      val_losses:   {epoch: validation_loss}

    The parser prefers full-precision losses when available.
    """
    train_losses = {}
    val_losses = {}

    pending_train_loss = None
    current_val_epoch = None

    with out_file.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            # Full-precision train loss appears before the rounded epoch line.
            match = TRAIN_PHASE_PATTERN.search(line)
            if match:
                pending_train_loss = float(match.group("loss"))
                continue

            # The rounded loss line gives the corresponding epoch.
            match = TRAIN_EPOCH_PATTERN.search(line)
            if match:
                epoch = int(round(float(match.group("epoch"))))
                rounded_loss = float(match.group("loss"))

                if MIN_EPOCH <= epoch <= MAX_EPOCH:
                    if pending_train_loss is not None:
                        train_losses[epoch] = pending_train_loss
                    else:
                        train_losses[epoch] = rounded_loss

                pending_train_loss = None
                continue

            # Rounded validation loss with epoch.
            match = EVAL_PATTERN.search(line)
            if match:
                epoch = int(round(float(match.group("epoch"))))
                current_val_epoch = epoch

                if MIN_EPOCH <= epoch <= MAX_EPOCH:
                    val_losses.setdefault(epoch, float(match.group("loss")))
                continue

            # Epoch 0 validation line and any val1_loss line that includes epoch.
            match = VAL_WITH_EPOCH_PATTERN.search(line)
            if match:
                epoch = int(round(float(match.group("epoch"))))
                current_val_epoch = epoch

                if MIN_EPOCH <= epoch <= MAX_EPOCH:
                    val_losses.setdefault(epoch, float(match.group("loss")))
                continue

            # Replace the rounded validation loss with the following
            # full-precision val1_loss whenever available.
            match = FULL_PRECISION_VAL_PATTERN.search(line)
            if match and current_val_epoch is not None:
                if MIN_EPOCH <= current_val_epoch <= MAX_EPOCH:
                    val_losses[current_val_epoch] = float(match.group("loss"))

    return dict(sorted(train_losses.items())), dict(sorted(val_losses.items()))


def make_single_plot(
    all_series,
    default_color,
    best_color,
    default_alpha,
    best_alpha,
    title,
    ylabel,
    output_path,
    default_legend_label,
    best_legend_label,
):
    """Plot one family of curves with M28 highlighted."""
    plotted_files = 0
    plotted_best = 0

    plt.figure(figsize=FIGURE_SIZE)

    for label, losses, is_best in all_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=BEST_MARKER_SIZE if is_best else MARKER_SIZE,
            linewidth=BEST_LINE_WIDTH if is_best else LINE_WIDTH,
            alpha=best_alpha if is_best else default_alpha,
            color=best_color if is_best else default_color,
        )
        plotted_files += 1
        if is_best:
            plotted_best += 1

    if plotted_files == 0:
        raise RuntimeError(f"No curves were found for: {title}")

    plt.xlabel("Epoch", fontsize=AXIS_LABEL_SIZE)
    plt.ylabel(ylabel, fontsize=AXIS_LABEL_SIZE)
    plt.yscale("log")
    plt.title(title, fontsize=TITLE_SIZE)
    plt.xlim(MIN_EPOCH, MAX_EPOCH)
    plt.xticks(
        range(MIN_EPOCH, MAX_EPOCH + 1),
        fontsize=TICK_LABEL_SIZE,
    )
    plt.yticks(fontsize=TICK_LABEL_SIZE)
    plt.grid(True, alpha=0.22)

    legend_handles = [
        Line2D(
            [0], [0],
            color=default_color,
            lw=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
            alpha=default_alpha,
            label=default_legend_label,
        ),
        Line2D(
            [0], [0],
            color=best_color,
            lw=BEST_LINE_WIDTH,
            marker="o",
            markersize=BEST_MARKER_SIZE,
            alpha=best_alpha,
            label=best_legend_label,
        ),
    ]
    plt.legend(
        handles=legend_handles,
        fontsize=LEGEND_SIZE,
        frameon=False,
    )

    plt.tight_layout(pad=0.35)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return plotted_files, plotted_best


def make_both_plot(train_series, val_series, output_path):
    """Plot validation and training curves together with M28 highlighted."""
    n_train = 0
    n_val = 0
    n_best_train = 0
    n_best_val = 0

    plt.figure(figsize=FIGURE_SIZE)

    for label, losses, is_best in val_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=BEST_MARKER_SIZE if is_best else MARKER_SIZE,
            linewidth=BEST_LINE_WIDTH if is_best else LINE_WIDTH,
            alpha=BEST_VAL_ALPHA if is_best else VAL_ALPHA,
            color=BEST_VAL_COLOR if is_best else VAL_COLOR,
        )
        n_val += 1
        if is_best:
            n_best_val += 1

    for label, losses, is_best in train_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=BEST_MARKER_SIZE if is_best else MARKER_SIZE,
            linewidth=BEST_LINE_WIDTH if is_best else LINE_WIDTH,
            alpha=BEST_TRAIN_ALPHA if is_best else TRAIN_ALPHA,
            color=BEST_TRAIN_COLOR if is_best else TRAIN_COLOR,
        )
        n_train += 1
        if is_best:
            n_best_train += 1

    if n_train == 0 and n_val == 0:
        raise RuntimeError("No training or validation curves were found.")

    plt.xlabel("Epoch", fontsize=AXIS_LABEL_SIZE)
    plt.ylabel("Loss", fontsize=AXIS_LABEL_SIZE)
    plt.yscale("log")
    plt.title(
        "Training and Validation Loss vs. Epoch",
        fontsize=TITLE_SIZE,
    )
    plt.xlim(MIN_EPOCH, MAX_EPOCH)
    plt.xticks(
        range(MIN_EPOCH, MAX_EPOCH + 1),
        fontsize=TICK_LABEL_SIZE,
    )
    plt.yticks(fontsize=TICK_LABEL_SIZE)
    plt.grid(True, alpha=0.22)

    legend_handles = [
        Line2D(
            [0], [0], color=VAL_COLOR, lw=LINE_WIDTH, marker="o",
            markersize=MARKER_SIZE, alpha=VAL_ALPHA,
            label="Validation loss (other models)"
        ),
        Line2D(
            [0], [0], color=TRAIN_COLOR, lw=LINE_WIDTH, marker="o",
            markersize=MARKER_SIZE, alpha=TRAIN_ALPHA,
            label="Training loss (other models)"
        ),
        Line2D(
            [0], [0], color=BEST_VAL_COLOR, lw=BEST_LINE_WIDTH, marker="o",
            markersize=BEST_MARKER_SIZE, alpha=BEST_VAL_ALPHA,
            label="Validation loss (best model)"
        ),
        Line2D(
            [0], [0], color=BEST_TRAIN_COLOR, lw=BEST_LINE_WIDTH, marker="o",
            markersize=BEST_MARKER_SIZE, alpha=BEST_TRAIN_ALPHA,
            label="Training loss (best model)"
        ),
    ]
    plt.legend(
        handles=legend_handles,
        fontsize=LEGEND_SIZE,
        frameon=False,
    )

    plt.tight_layout(pad=0.35)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return n_train, n_val, n_best_train, n_best_val



def model_code_from_series_label(label):
    """Extract a model name such as M28 from a stored series label."""
    match = re.search(
        r"(?:^|[-_])(M\d+)(?:[-_]|$)",
        label,
        re.IGNORECASE,
    )
    return match.group(1).upper() if match else label


def spread_label_positions_log(final_values, y_min, y_max):
    """
    Spread final label positions in logarithmic space.

    The curve endpoints are unchanged. Only the text positions are moved
    slightly to reduce label overlap.
    """
    if not final_values:
        return {}

    log_min = math.log10(y_min)
    log_max = math.log10(y_max)
    log_range = log_max - log_min

    if log_range <= 0:
        return {
            key: value
            for key, value in final_values
        }

    items = sorted(
        (
            (key, (math.log10(value) - log_min) / log_range)
            for key, value in final_values
        ),
        key=lambda item: item[1],
    )

    lower_bound = 0.015
    upper_bound = 0.985

    # Reduce the requested gap automatically when there are many labels.
    gap = min(
        MODEL_LABEL_MIN_GAP,
        (upper_bound - lower_bound) / max(len(items) - 1, 1),
    )

    adjusted = []

    for index, (key, original_position) in enumerate(items):
        if index == 0:
            position = max(original_position, lower_bound)
        else:
            position = max(
                original_position,
                adjusted[-1][1] + gap,
            )

        adjusted.append([key, position])

    # Shift downward if the highest label exceeds the available range.
    overflow = adjusted[-1][1] - upper_bound
    if overflow > 0:
        for item in adjusted:
            item[1] -= overflow

    # Backward pass to preserve the minimum gap and lower bound.
    for index in range(len(adjusted) - 2, -1, -1):
        allowed_maximum = adjusted[index + 1][1] - gap
        adjusted[index][1] = min(
            adjusted[index][1],
            allowed_maximum,
        )

    underflow = lower_bound - adjusted[0][1]
    if underflow > 0:
        for item in adjusted:
            item[1] += underflow

    positions = {}

    for key, normalized_position in adjusted:
        log_value = log_min + normalized_position * log_range
        positions[key] = 10 ** log_value

    return positions


def make_labeled_training_plot(train_series, output_path):
    """
    Create the fourth figure.

    Each training curve is labeled with its model name at the right end.
    """
    fig, axis = plt.subplots(figsize=LABELED_FIGURE_SIZE)

    plotted_curves = []
    all_positive_values = []

    for label, losses, is_best in train_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        positive_pairs = [
            (epoch, value)
            for epoch, value in zip(epochs, values)
            if value > 0
        ]

        if not positive_pairs:
            continue

        epochs = [pair[0] for pair in positive_pairs]
        values = [pair[1] for pair in positive_pairs]

        line_color = BEST_TRAIN_COLOR if is_best else TRAIN_COLOR
        line_alpha = BEST_TRAIN_ALPHA if is_best else TRAIN_ALPHA
        line_width = BEST_LINE_WIDTH if is_best else LINE_WIDTH
        marker_size = BEST_MARKER_SIZE if is_best else MARKER_SIZE

        axis.plot(
            epochs,
            values,
            marker="o",
            markersize=marker_size,
            linewidth=line_width,
            alpha=line_alpha,
            color=line_color,
        )

        model_code = model_code_from_series_label(label)

        plotted_curves.append(
            {
                "model_code": model_code,
                "last_epoch": epochs[-1],
                "last_value": values[-1],
                "color": line_color,
                "alpha": line_alpha,
                "is_best": is_best,
            }
        )

        all_positive_values.extend(values)

    if not plotted_curves:
        raise RuntimeError(
            "No positive training-loss values were found for the labeled plot."
        )

    axis.set_xlabel("Epoch", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Training loss", fontsize=AXIS_LABEL_SIZE)
    axis.set_yscale("log")
    axis.set_title(
        "Training Loss vs. Epoch with Model Names",
        fontsize=TITLE_SIZE,
    )

    axis.set_xlim(MIN_EPOCH, MAX_EPOCH + 1.55)
    axis.set_xticks(range(MIN_EPOCH, MAX_EPOCH + 1))
    axis.tick_params(
        axis="both",
        labelsize=TICK_LABEL_SIZE,
    )
    axis.grid(True, alpha=0.22)

    # Determine the final logarithmic limits before spreading labels.
    y_min = min(all_positive_values)
    y_max = max(all_positive_values)

    lower_limit = y_min / 1.08
    upper_limit = y_max * 1.08
    axis.set_ylim(lower_limit, upper_limit)

    final_values = [
        (index, curve["last_value"])
        for index, curve in enumerate(plotted_curves)
    ]

    label_positions = spread_label_positions_log(
        final_values,
        lower_limit,
        upper_limit,
    )

    for index, curve in enumerate(plotted_curves):
        label_y = label_positions[index]

        axis.plot(
            [curve["last_epoch"], MODEL_LABEL_X],
            [curve["last_value"], label_y],
            color=curve["color"],
            alpha=max(curve["alpha"], 0.45),
            linewidth=0.65,
            clip_on=False,
        )

        axis.text(
            MODEL_LABEL_X + 0.05,
            label_y,
            curve["model_code"],
            color=curve["color"],
            alpha=1.0 if curve["is_best"] else 0.9,
            fontsize=MODEL_LABEL_SIZE,
            fontweight="bold" if curve["is_best"] else "normal",
            ha="left",
            va="center",
            clip_on=False,
        )

    legend_handles = [
        Line2D(
            [0], [0],
            color=TRAIN_COLOR,
            lw=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
            alpha=TRAIN_ALPHA,
            label="Training loss (other models)",
        ),
        Line2D(
            [0], [0],
            color=BEST_TRAIN_COLOR,
            lw=BEST_LINE_WIDTH,
            marker="o",
            markersize=BEST_MARKER_SIZE,
            alpha=BEST_TRAIN_ALPHA,
            label="Training loss (best model)",
        ),
    ]

    axis.legend(
        handles=legend_handles,
        fontsize=LEGEND_SIZE,
        frameon=False,
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return len(plotted_curves)

def main():
    out_files = sorted(SCRIPT_DIR.glob("*.out"), key=natural_sort_key)

    if not out_files:
        raise FileNotFoundError(
            f"No .out files were found in:\n{SCRIPT_DIR}"
        )

    train_series = []
    val_series = []
    skipped_above_limit = 0
    skipped_missing_params = 0

    for out_file in out_files:
        parameter_count = extract_total_parameters(out_file)

        if MAX_PARAMETERS is not None:
            if parameter_count is None:
                skipped_missing_params += 1
                print(f"Skipped, missing parameter count: {out_file.name}")
                continue
            if parameter_count > MAX_PARAMETERS:
                skipped_above_limit += 1
                continue

        train_losses, val_losses = extract_train_and_validation_losses(out_file)

        if not train_losses and not val_losses:
            print(f"Skipped, no losses found: {out_file.name}")
            continue

        label = out_file.stem
        model_code = get_model_code(out_file)
        is_best = (model_code == BEST_MODEL_CODE)

        train_series.append((label, train_losses, is_best))
        val_series.append((label, val_losses, is_best))

    n_val, n_best_val = make_single_plot(
        all_series=val_series,
        default_color=VAL_COLOR,
        best_color=BEST_VAL_COLOR,
        default_alpha=VAL_ALPHA,
        best_alpha=BEST_VAL_ALPHA,
        title="Validation Loss vs. Epoch",
        ylabel="Validation loss",
        output_path=VAL_ONLY_FIGURE,
        default_legend_label="Validation loss (other models)",
        best_legend_label="Validation loss (best model)",
    )

    n_train, n_best_train = make_single_plot(
        all_series=train_series,
        default_color=TRAIN_COLOR,
        best_color=BEST_TRAIN_COLOR,
        default_alpha=TRAIN_ALPHA,
        best_alpha=BEST_TRAIN_ALPHA,
        title="Training Loss vs. Epoch",
        ylabel="Training loss",
        output_path=TRAIN_ONLY_FIGURE,
        default_legend_label="Training loss (other models)",
        best_legend_label="Training loss (best model)",
    )

    both_train, both_val, both_best_train, both_best_val = make_both_plot(
        train_series=train_series,
        val_series=val_series,
        output_path=BOTH_FIGURE,
    )

    labeled_train_count = make_labeled_training_plot(
        train_series=train_series,
        output_path=TRAIN_LABELED_FIGURE,
    )

    print(f"Validation-only figure saved to: {VAL_ONLY_FIGURE}")
    print(f"Training-only figure saved to: {TRAIN_ONLY_FIGURE}")
    print(f"Combined figure saved to: {BOTH_FIGURE}")
    print(f"Labeled training figure saved to: {TRAIN_LABELED_FIGURE}")
    print()
    if MAX_PARAMETERS is not None:
        print(f"Parameter upper bound: {MAX_PARAMETERS:,}")
    print(f"Skipped above parameter limit: {skipped_above_limit}")
    print(f"Skipped with missing parameter count: {skipped_missing_params}")
    print(f"Validation curves plotted: {n_val}")
    print(f"Training curves plotted: {n_train}")
    print(f"Highlighted {BEST_MODEL_CODE} validation curves: {n_best_val}")
    print(f"Highlighted {BEST_MODEL_CODE} training curves: {n_best_train}")
    print(
        f"Combined figure includes {both_val} validation curves and "
        f"{both_train} training curves."
    )
    print(
        f"Labeled training figure includes {labeled_train_count} curves."
    )


if __name__ == "__main__":
    main()

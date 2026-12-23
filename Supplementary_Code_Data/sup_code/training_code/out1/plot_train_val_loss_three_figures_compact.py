#!/usr/bin/env python3

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

MIN_EPOCH = 0
MAX_EPOCH = 15

VAL_COLOR = "gray"
TRAIN_COLOR = "tab:blue"

# Transparent curves make dense collections of runs readable.
VAL_ALPHA = 0.18
TRAIN_ALPHA = 0.18

LINE_WIDTH = 0.9
MARKER_SIZE = 1.8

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


def make_single_plot(all_series, color, title, ylabel, output_path):
    """Plot one family of curves."""
    plotted_files = 0

    plt.figure(figsize=FIGURE_SIZE)

    for label, losses in all_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
            alpha=VAL_ALPHA if color == VAL_COLOR else TRAIN_ALPHA,
            color=color,
            label=label,
        )
        plotted_files += 1

    if plotted_files == 0:
        raise RuntimeError(f"No curves were found for: {title}")

    plt.xlabel("Epoch", fontsize=AXIS_LABEL_SIZE)
    plt.ylabel(ylabel, fontsize=AXIS_LABEL_SIZE)
    plt.title(title, fontsize=TITLE_SIZE)
    plt.xlim(MIN_EPOCH, MAX_EPOCH)
    plt.xticks(
        range(MIN_EPOCH, MAX_EPOCH + 1),
        fontsize=TICK_LABEL_SIZE,
    )
    plt.yticks(fontsize=TICK_LABEL_SIZE)
    plt.grid(True, alpha=0.22)

    if SHOW_LEGEND:
        plt.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=LEGEND_SIZE,
        )

    plt.tight_layout(pad=0.35)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return plotted_files


def make_both_plot(train_series, val_series, output_path):
    """Plot validation and training curves together."""
    n_train = 0
    n_val = 0

    plt.figure(figsize=FIGURE_SIZE)

    for label, losses in val_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
            alpha=VAL_ALPHA,
            color=VAL_COLOR,
        )
        n_val += 1

    for label, losses in train_series:
        if not losses:
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
            alpha=TRAIN_ALPHA,
            color=TRAIN_COLOR,
        )
        n_train += 1

    if n_train == 0 and n_val == 0:
        raise RuntimeError("No training or validation curves were found.")

    plt.xlabel("Epoch", fontsize=AXIS_LABEL_SIZE)
    plt.ylabel("Loss", fontsize=AXIS_LABEL_SIZE)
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
        Line2D([0], [0], color=VAL_COLOR, lw=2, marker="o",
               markersize=MARKER_SIZE, label="Validation loss"),
        Line2D([0], [0], color=TRAIN_COLOR, lw=2, marker="o",
               markersize=MARKER_SIZE, label="Training loss"),
    ]
    plt.legend(
        handles=legend_handles,
        fontsize=LEGEND_SIZE,
        frameon=False,
    )

    plt.tight_layout(pad=0.35)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return n_train, n_val


def main():
    out_files = sorted(SCRIPT_DIR.glob("*.out"), key=natural_sort_key)

    if not out_files:
        raise FileNotFoundError(
            f"No .out files were found in:\n{SCRIPT_DIR}"
        )

    train_series = []
    val_series = []

    for out_file in out_files:
        train_losses, val_losses = extract_train_and_validation_losses(out_file)

        if not train_losses and not val_losses:
            print(f"Skipped, no losses found: {out_file.name}")
            continue

        label = out_file.stem
        train_series.append((label, train_losses))
        val_series.append((label, val_losses))

    n_val = make_single_plot(
        all_series=val_series,
        color=VAL_COLOR,
        title="Validation Loss vs. Epoch",
        ylabel="Validation loss",
        output_path=VAL_ONLY_FIGURE,
    )

    n_train = make_single_plot(
        all_series=train_series,
        color=TRAIN_COLOR,
        title="Training Loss vs. Epoch",
        ylabel="Training loss",
        output_path=TRAIN_ONLY_FIGURE,
    )

    both_train, both_val = make_both_plot(
        train_series=train_series,
        val_series=val_series,
        output_path=BOTH_FIGURE,
    )

    print(f"Validation-only figure saved to: {VAL_ONLY_FIGURE}")
    print(f"Training-only figure saved to: {TRAIN_ONLY_FIGURE}")
    print(f"Combined figure saved to: {BOTH_FIGURE}")
    print()
    print(f"Validation curves plotted: {n_val}")
    print(f"Training curves plotted: {n_train}")
    print(f"Combined figure includes {both_val} validation curves and {both_train} training curves.")


if __name__ == "__main__":
    main()

from pathlib import Path
import re

import matplotlib.pyplot as plt


# The script reads every .out file in the same folder as this Python file.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_FIGURE = SCRIPT_DIR / "validation_loss_vs_epoch.png"

MIN_EPOCH = 0
MAX_EPOCH = 15
SHOW_LEGEND = False  # Set to True when plotting only a small number of files.


# Rounded evaluation line, for example:
# {'eval_loss': '2.338', ..., 'epoch': '1'}
EVAL_PATTERN = re.compile(
    r"'eval_loss'\s*:\s*'?(?P<loss>[-+0-9.eE]+)'?.*?"
    r"'epoch'\s*:\s*'?(?P<epoch>[-+0-9.eE]+)'?"
)

# Validation line containing an epoch, including epoch 0, for example:
# {'val1_loss': '9.81', ..., 'epoch': 0}
VAL_WITH_EPOCH_PATTERN = re.compile(
    r"'val1_loss'\s*:\s*'?(?P<loss>[-+0-9.eE]+)'?.*?"
    r"'epoch'\s*:\s*'?(?P<epoch>[-+0-9.eE]+)'?"
)

# Full-precision validation line, for example:
# {'phase': 'FinetuneQA', ..., 'val1_loss': 1.537554383277893, ...}
FULL_PRECISION_VAL_PATTERN = re.compile(
    r"'phase'\s*:\s*'FinetuneQA'.*?"
    r"'val1_loss'\s*:\s*(?P<loss>[-+0-9.eE]+)"
)


def natural_sort_key(path: Path):
    """Sort filenames by model number, learning rate, seed, and filename."""
    name = path.name

    model_match = re.search(r"(?:^|[-_])M(\d+)(?:[-_]|$)", name, re.IGNORECASE)
    lr_match = re.search(r"(?:^|[-_])lr([0-9eE+-]+)(?:[-_.]|$)", name)
    seed_match = re.search(r"(?:^|[-_])sd(\d+)(?:[-_.]|$)", name, re.IGNORECASE)

    model_number = int(model_match.group(1)) if model_match else float("inf")
    learning_rate = lr_match.group(1) if lr_match else ""
    seed = int(seed_match.group(1)) if seed_match else float("inf")

    return model_number, learning_rate, seed, name


def extract_validation_losses(out_file: Path):
    """
    Return {epoch: validation_loss} for epochs 0 through 15.

    Full-precision val1_loss values are preferred. Rounded eval_loss or
    val1_loss values are retained as fallbacks.
    """
    losses = {}
    current_epoch = None

    with out_file.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            # Record the epoch from an eval_loss line.
            match = EVAL_PATTERN.search(line)
            if match:
                epoch = int(round(float(match.group("epoch"))))
                current_epoch = epoch
                if MIN_EPOCH <= epoch <= MAX_EPOCH:
                    losses.setdefault(epoch, float(match.group("loss")))
                continue

            # Record epoch 0 and any other val1_loss line that includes epoch.
            match = VAL_WITH_EPOCH_PATTERN.search(line)
            if match:
                epoch = int(round(float(match.group("epoch"))))
                current_epoch = epoch
                if MIN_EPOCH <= epoch <= MAX_EPOCH:
                    losses.setdefault(epoch, float(match.group("loss")))
                continue

            # Replace the rounded value with the following full-precision value.
            match = FULL_PRECISION_VAL_PATTERN.search(line)
            if match and current_epoch is not None:
                if MIN_EPOCH <= current_epoch <= MAX_EPOCH:
                    losses[current_epoch] = float(match.group("loss"))

    return dict(sorted(losses.items()))


def main():
    out_files = sorted(SCRIPT_DIR.glob("*.out"), key=natural_sort_key)

    if not out_files:
        raise FileNotFoundError(
            f"No .out files were found in:\n{SCRIPT_DIR}"
        )

    plotted_files = 0

    plt.figure(figsize=(12, 7))

    for out_file in out_files:
        losses = extract_validation_losses(out_file)

        if not losses:
            print(f"Skipped, no validation losses found: {out_file.name}")
            continue

        epochs = list(losses.keys())
        values = list(losses.values())

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=3,
            linewidth=1,
            alpha=0.75,
            label=out_file.stem,
        )
        plotted_files += 1

    if plotted_files == 0:
        raise RuntimeError("No validation-loss data were found in the .out files.")

    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Validation Loss vs. Epoch")
    plt.xlim(MIN_EPOCH, MAX_EPOCH)
    plt.xticks(range(MIN_EPOCH, MAX_EPOCH + 1))
    plt.grid(True, alpha=0.3)

    if SHOW_LEGEND:
        plt.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=7,
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Plotted {plotted_files} of {len(out_files)} .out files.")
    print(f"Saved figure to: {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()

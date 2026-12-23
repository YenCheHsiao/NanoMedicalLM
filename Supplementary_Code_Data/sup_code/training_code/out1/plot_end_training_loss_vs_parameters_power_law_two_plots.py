#!/usr/bin/env python3
"""Plot end training loss against model parameters and fit a power-law curve.

Direct use
----------
Place these files in the same folder:

1. plot_end_training_loss_vs_parameters_power_law.py
2. Ablation_code_filled_with_end_training_loss.xlsx

Then run:

    python plot_end_training_loss_vs_parameters_power_law.py

The script creates:

    end_training_loss_vs_parameters_power_law.png
    end_training_loss_vs_parameters_power_law_no_validation.png

For each model, the script keeps the learning-rate run with the lowest
validation loss. Models with fewer than 100 million parameters are used to fit
the regression. Models with more than 100 million parameters are treated as
validation data. A model with exactly 100 million parameters is plotted but is
not used for either fitting or validation.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import numpy as np
    from openpyxl import load_workbook
    from scipy.optimize import curve_fit
except ModuleNotFoundError as exc:
    print(
        f"Error: missing Python package '{exc.name}'.\n"
        "Install the required packages with:\n\n"
        "    python -m pip install matplotlib numpy openpyxl scipy\n",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


# =============================================================================
# CONFIGURATION
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
EXCEL_PATH = SCRIPT_DIR / "Ablation_code_filled_with_end_training_loss.xlsx"
OUTPUT_PATH = SCRIPT_DIR / "end_training_loss_vs_parameters_power_law.png"
OUTPUT_PATH_NO_VALIDATION = (
    SCRIPT_DIR / "end_training_loss_vs_parameters_power_law_no_validation.png"
)
SHEET_NAME = "Parsed Results"
PARAMETER_THRESHOLD = 100_000_000

# Compact physical size with large text, markers, and lines.
FIGURE_SIZE = (5.2, 4.0)
FIGURE_DPI = 400
TITLE_FONT_SIZE = 16
LABEL_FONT_SIZE = 15
TICK_FONT_SIZE = 13
LEGEND_FONT_SIZE = 11
MARKER_SIZE = 95
VALIDATION_MARKER_SIZE = 120
LINE_WIDTH = 3.0


@dataclass(frozen=True)
class ModelResult:
    model_name: str
    model_number: int
    validation_loss: float
    training_loss: float
    total_parameters: int
    learning_rate: str


def as_finite_float(value: object) -> float | None:
    """Return a finite float, or None for empty/non-numeric values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def parse_model_number(value: object) -> int | None:
    """Parse model names such as M28."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if len(value) < 2 or value[0].lower() != "m":
        return None
    try:
        return int(value[1:])
    except ValueError:
        return None


def read_best_result_per_model(path: Path) -> list[ModelResult]:
    """Read Parsed Results and retain the lowest-validation-loss row per model."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    if SHEET_NAME not in workbook.sheetnames:
        raise RuntimeError(
            f"Worksheet '{SHEET_NAME}' was not found in {path.name}."
        )

    worksheet = workbook[SHEET_NAME]
    header_row = next(worksheet.iter_rows(min_row=1, max_row=1, values_only=True))
    headers = {
        str(value).strip(): index
        for index, value in enumerate(header_row)
        if value is not None
    }

    required = {
        "Model",
        "Learning Rate",
        "Lowest Validation Loss",
        "End Training Loss",
        "Total Parameters",
    }
    missing = sorted(required - headers.keys())
    if missing:
        raise RuntimeError(
            "Missing required column(s) in Parsed Results: " + ", ".join(missing)
        )

    best_by_model: dict[int, ModelResult] = {}

    for row in worksheet.iter_rows(min_row=2, values_only=True):
        model_value = row[headers["Model"]]
        model_number = parse_model_number(model_value)
        validation_loss = as_finite_float(row[headers["Lowest Validation Loss"]])
        training_loss = as_finite_float(row[headers["End Training Loss"]])
        parameters = as_finite_float(row[headers["Total Parameters"]])

        if (
            model_number is None
            or validation_loss is None
            or training_loss is None
            or parameters is None
            or parameters <= 0
        ):
            continue

        learning_rate_value = row[headers["Learning Rate"]]
        learning_rate = (
            str(learning_rate_value).strip()
            if learning_rate_value is not None
            else ""
        )

        result = ModelResult(
            model_name=f"M{model_number}",
            model_number=model_number,
            validation_loss=validation_loss,
            training_loss=training_loss,
            total_parameters=int(round(parameters)),
            learning_rate=learning_rate,
        )

        current = best_by_model.get(model_number)
        if current is None or (
            result.validation_loss,
            result.training_loss,
            result.learning_rate,
        ) < (
            current.validation_loss,
            current.training_loss,
            current.learning_rate,
        ):
            best_by_model[model_number] = result

    workbook.close()

    if not best_by_model:
        raise RuntimeError(
            "No rows with model, validation loss, end training loss, and "
            "parameter count were found."
        )

    return sorted(best_by_model.values(), key=lambda item: item.model_number)


def power_law(
    x: np.ndarray,
    asymptote: float,
    scale: float,
    exponent: float,
) -> np.ndarray:
    """Saturating power law: y = asymptote + scale * x^(-exponent)."""
    return asymptote + scale * np.power(x, -exponent)


def fit_power_law(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float, float]:
    """Fit a nonnegative saturating power law to models below 100M."""
    if x.size < 4:
        raise RuntimeError(
            "At least four models below 100M are recommended for the "
            "three-parameter power-law fit."
        )
    if np.any(x <= 0):
        raise RuntimeError("All parameter counts must be positive.")

    initial_asymptote = max(0.0, float(np.min(y)) * 0.8)
    initial_exponent = 0.5
    initial_scale = max(
        1e-8,
        (float(np.max(y)) - initial_asymptote)
        * float(np.min(x)) ** initial_exponent,
    )

    parameters, _ = curve_fit(
        power_law,
        x,
        y,
        p0=(initial_asymptote, initial_scale, initial_exponent),
        bounds=(
            (0.0, 0.0, 0.0),
            (np.inf, np.inf, np.inf),
        ),
        maxfev=100_000,
    )

    asymptote, scale, exponent = map(float, parameters)
    return asymptote, scale, exponent


def calculate_metrics(
    actual: np.ndarray, predicted: np.ndarray
) -> tuple[float, float, float | None]:
    """Return MAE, RMSE, and R-squared when R-squared is defined."""
    errors = actual - predicted
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    if actual.size < 2:
        return mae, rmse, None

    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    if math.isclose(denominator, 0.0):
        return mae, rmse, None

    r_squared = 1.0 - float(np.sum(errors**2)) / denominator
    return mae, rmse, r_squared


def format_equation(
    asymptote: float,
    scale: float,
    exponent: float,
) -> str:
    """Format the fitted power-law equation for the legend."""
    return (
        f"ŷ = {asymptote:.4g} + {scale:.4g}"
        f"x$^{{-{exponent:.4g}}}$"
    )


def main() -> int:
    if not EXCEL_PATH.is_file():
        print(
            f"Error: workbook not found: {EXCEL_PATH}\n"
            "Place the workbook in the same folder as this script.",
            file=sys.stderr,
        )
        return 2

    try:
        results = read_best_result_per_model(EXCEL_PATH)

        # Use millions of parameters for a readable regression equation.
        x_all = np.array(
            [item.total_parameters / 1_000_000 for item in results], dtype=float
        )
        y_all = np.array([item.training_loss for item in results], dtype=float)
        raw_parameters = np.array(
            [item.total_parameters for item in results], dtype=np.int64
        )

        fit_mask = raw_parameters < PARAMETER_THRESHOLD
        validation_mask = raw_parameters > PARAMETER_THRESHOLD
        boundary_mask = raw_parameters == PARAMETER_THRESHOLD

        x_fit = x_all[fit_mask]
        y_fit = y_all[fit_mask]
        asymptote, scale, exponent = fit_power_law(x_fit, y_fit)

        y_fit_predicted = power_law(
            x_fit, asymptote, scale, exponent
        )
        train_mae, train_rmse, train_r2 = calculate_metrics(
            y_fit, y_fit_predicted
        )

        x_validation = x_all[validation_mask]
        y_validation = y_all[validation_mask]
        if x_validation.size:
            y_validation_predicted = power_law(
                x_validation, asymptote, scale, exponent
            )
            validation_mae, validation_rmse, validation_r2 = calculate_metrics(
                y_validation, y_validation_predicted
            )
        else:
            validation_mae = validation_rmse = validation_r2 = None

        equation = format_equation(asymptote, scale, exponent)

        plt.rcParams.update(
            {
                "font.size": TICK_FONT_SIZE,
                "axes.titlesize": TITLE_FONT_SIZE,
                "axes.labelsize": LABEL_FONT_SIZE,
                "xtick.labelsize": TICK_FONT_SIZE,
                "ytick.labelsize": TICK_FONT_SIZE,
                "legend.fontsize": LEGEND_FONT_SIZE,
            }
        )

        fig, ax = plt.subplots(figsize=FIGURE_SIZE)

        ax.scatter(
            x_fit,
            y_fit,
            s=MARKER_SIZE,
            marker="o",
            linewidths=1.8,
            facecolors='#0173b2', 
            edgecolors='k', 
            label="Fitted models (<100M)",
            zorder=4,
        )

        if x_validation.size:
            ax.scatter(
                x_validation,
                y_validation,
                s=VALIDATION_MARKER_SIZE,
                marker="^",
                linewidths=2.0,
                facecolors='#0173b2', 
                edgecolors='k', 
                label="Validation models (>100M)",
                zorder=5,
            )

        if np.any(boundary_mask):
            ax.scatter(
                x_all[boundary_mask],
                y_all[boundary_mask],
                s=VALIDATION_MARKER_SIZE,
                marker="s",
                linewidths=2.0,
                facecolors='#0173b2', 
                edgecolors='k', 
                label="100M boundary (unused)",
                zorder=5,
            )

        # Draw the fitted curve over the full observed parameter range so
        # models above 100M show out-of-range extrapolation performance.
        line_x = np.linspace(float(np.min(x_all)), float(np.max(x_all)), 500)
        line_y = power_law(line_x, asymptote, scale, exponent)
        ax.plot(
            line_x,
            line_y,
            linewidth=LINE_WIDTH,
            color="#de8f05",
            label=equation + "\n, x in millions",
            zorder=3,
        )

        ax.axvline(
            PARAMETER_THRESHOLD / 1_000_000,
            linestyle="--",
            linewidth=2.0,
            color="#029e73",
            label="100M threshold",
            zorder=2,
        )

        ax.set_title("End Training Loss vs. Model Parameters", pad=12, weight="bold")
        ax.set_xlabel("Model Parameters (Millions)", labelpad=5, weight="bold")
        ax.set_ylabel("End Training Loss", labelpad=5, weight="bold")
        ax.grid(True, linewidth=0.8, alpha=0.35)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="both", width=1.5, length=5)

        # Small margins keep the figure compact without clipping obvious points.
        ax.margins(x=0.04, y=0.08)
        ax.legend(
            loc="best",
            frameon=True,
            borderpad=0.45,
            labelspacing=0.35,
            handlelength=2.2,
            handletextpad=0.55,
        )

        fig.tight_layout(pad=0.55)
        fig.savefig(OUTPUT_PATH, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)

        # ---------------------------------------------------------------------
        # Second plot: show only the models used to fit the power law.
        # Validation models are omitted, but the fitted curve is extrapolated
        # to 200 million parameters.
        # ---------------------------------------------------------------------
        fig_no_validation, ax_no_validation = plt.subplots(figsize=FIGURE_SIZE)

        ax_no_validation.scatter(
            x_fit,
            y_fit,
            s=MARKER_SIZE,
            marker="o",
            linewidths=1.8,
            facecolors='#0173b2', 
            edgecolors='k', 
            label="Fitted models (<100M)",
            zorder=4,
        )

        no_validation_line_x = np.linspace(
            float(np.min(x_fit)),
            200.0,
            500,
        )
        no_validation_line_y = power_law(
            no_validation_line_x,
            asymptote,
            scale,
            exponent,
        )
        ax_no_validation.plot(
            no_validation_line_x,
            no_validation_line_y,
            linewidth=LINE_WIDTH,
            color="#de8f05",
            label=equation + "\n, x in millions",
            zorder=3,
        )

        ax_no_validation.axvline(
            PARAMETER_THRESHOLD / 1_000_000,
            linestyle="--",
            linewidth=2.0,
            color="#029e73",
            label="100M threshold",
            zorder=2,
        )

        ax_no_validation.set_title(
            "End Training Loss vs. Model Parameters",
            pad=12,
            weight="bold",
        )
        ax_no_validation.set_xlabel(
            "Model Parameters (Millions)",
            labelpad=5,
            weight="bold",
        )
        ax_no_validation.set_ylabel(
            "End Training Loss",
            labelpad=5,
            weight="bold",
        )
        ax_no_validation.set_xlim(
            left=max(0.0, float(np.min(x_fit)) - 5.0),
            right=200.0,
        )
        ax_no_validation.set_ylim(bottom=0)
        ax_no_validation.grid(True, linewidth=0.8, alpha=0.35)
        ax_no_validation.tick_params(axis="both", width=1.5, length=5)
        ax_no_validation.margins(y=0.08)
        ax_no_validation.legend(
            loc="best",
            frameon=True,
            borderpad=0.45,
            labelspacing=0.35,
            handlelength=2.2,
            handletextpad=0.55,
        )

        fig_no_validation.tight_layout(pad=0.55)
        fig_no_validation.savefig(
            OUTPUT_PATH_NO_VALIDATION,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
        plt.close(fig_no_validation)

        print(f"Created: {OUTPUT_PATH}")
        print(f"Created: {OUTPUT_PATH_NO_VALIDATION}")
        print(
            f"Models used for regression (<100M): {int(np.sum(fit_mask))}"
        )
        print(
            f"Models used for validation (>100M): "
            f"{int(np.sum(validation_mask))}"
        )
        print("Power law uses x = model parameters in millions.")
        print(f"Equation: {equation}")
        print(f"Asymptotic loss: {asymptote:.8g}")
        print(f"Scale:           {scale:.8g}")
        print(f"Exponent:        {exponent:.8g}")
        print(f"Training MAE:  {train_mae:.8g}")
        print(f"Training RMSE: {train_rmse:.8g}")
        if train_r2 is not None:
            print(f"Training R^2:  {train_r2:.8g}")

        if validation_mae is not None and validation_rmse is not None:
            print(f"Validation MAE:  {validation_mae:.8g}")
            print(f"Validation RMSE: {validation_rmse:.8g}")
            if validation_r2 is not None:
                print(f"Validation R^2:  {validation_r2:.8g}")
            else:
                print("Validation R^2:  undefined (fewer than two distinct values)")
        else:
            print("Validation metrics: no model has more than 100M parameters.")

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

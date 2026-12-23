from pathlib import Path
import math
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox


# Read every .out file in the same folder as this Python file.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_FIGURE = SCRIPT_DIR / "lowest_validation_loss_vs_parameters.png"

# Validation epochs considered when finding the lowest loss.
MIN_EPOCH = 1
MAX_EPOCH = 15

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
MODEL_RE = re.compile(r"(?:^|[_-])M(?P<model>\d+)(?:[_-]|$)", re.IGNORECASE)
TOTAL_PARAMS_RE = re.compile(r"Total parameters:\s*([\d,]+)", re.IGNORECASE)
TOTAL_PARAMS_DICT_RE = re.compile(r"['\"]total_params['\"]\s*:\s*([\d,]+)")

EVAL_LOSS_RE = re.compile(
    r"['\"]eval_loss['\"]\s*:\s*['\"]?(?P<loss>[+\-\d.eE]+)['\"]?.*?"
    r"['\"]epoch['\"]\s*:\s*['\"]?(?P<epoch>[+\-\d.eE]+)['\"]?"
)

PHASE_VAL_RE = re.compile(
    r"['\"]phase['\"]\s*:\s*['\"]FinetuneQA['\"].*?"
    r"['\"]step['\"]\s*:\s*(?P<step>\d+).*?"
    r"['\"]val1_loss['\"]\s*:\s*(?P<loss>[+\-\d.eE]+)"
)


def safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def get_model_code(path):
    match = MODEL_RE.search(path.name)
    if not match:
        return None
    return f"M{int(match.group('model'))}"


def model_sort_key(model_code):
    return int(model_code[1:])


def parse_out_file(path):
    """
    Extract:
      - model code
      - total model parameters
      - lowest validation loss from epochs MIN_EPOCH through MAX_EPOCH
      - epoch corresponding to that loss

    Full-precision FinetuneQA val1_loss values are preferred over rounded
    eval_loss values.
    """
    model_code = get_model_code(path)
    if model_code is None:
        return None

    text = path.read_text(encoding="utf-8", errors="replace")
    text = ANSI_RE.sub("", text).replace("\r", "\n")

    total_params = None
    validation_records = []

    pending_epoch = None
    pending_rounded_loss = None

    for line in text.splitlines():
        if total_params is None:
            match = TOTAL_PARAMS_RE.search(line) or TOTAL_PARAMS_DICT_RE.search(line)
            if match:
                total_params = int(match.group(1).replace(",", ""))

        # This line supplies the completed validation epoch, but its loss is
        # often rounded.
        eval_match = EVAL_LOSS_RE.search(line)
        if eval_match:
            epoch = safe_float(eval_match.group("epoch"))
            loss = safe_float(eval_match.group("loss"))

            if (
                epoch is not None
                and loss is not None
                and MIN_EPOCH <= epoch <= MAX_EPOCH
            ):
                pending_epoch = epoch
                pending_rounded_loss = loss
            else:
                pending_epoch = None
                pending_rounded_loss = None
            continue

        # The following FinetuneQA line normally gives the same validation
        # loss at full precision.
        phase_match = PHASE_VAL_RE.search(line)
        if phase_match and pending_epoch is not None:
            step = int(phase_match.group("step"))
            exact_loss = safe_float(phase_match.group("loss"))

            if step > 0 and exact_loss is not None:
                validation_records.append((exact_loss, pending_epoch))
                pending_epoch = None
                pending_rounded_loss = None

    # Retain a final rounded eval_loss if the file ended before the
    # full-precision FinetuneQA line was written.
    if pending_epoch is not None and pending_rounded_loss is not None:
        validation_records.append((pending_rounded_loss, pending_epoch))

    if total_params is None or not validation_records:
        return None

    lowest_loss, corresponding_epoch = min(
        validation_records,
        key=lambda item: item[0],
    )

    return {
        "model": model_code,
        "parameters": total_params,
        "lowest_loss": lowest_loss,
        "epoch": corresponding_epoch,
        "source": path.name,
    }



def overlap_area(first_box, second_box):
    """Return the overlapping area of two display-coordinate bounding boxes."""
    width = min(first_box.x1, second_box.x1) - max(first_box.x0, second_box.x0)
    height = min(first_box.y1, second_box.y1) - max(first_box.y0, second_box.y0)

    if width <= 0 or height <= 0:
        return 0.0

    return width * height


def make_candidate_offsets(minimum_radius=8):
    """
    Generate increasingly distant label positions in points.

    Crowded points use a larger minimum radius so their labels are moved away
    from the cluster and connected back to the correct point with a line.
    """
    offsets = []

    angles = [
        90, 45, 0, 135, 180, -45, -90, -135,
        25, 65, 115, 155, -25, -65, -115, -155,
    ]

    radii = [8, 12, 17, 23, 30, 39, 49, 61, 74, 90, 108]

    for radius in radii:
        if radius < minimum_radius:
            continue

        for angle in angles:
            radians = math.radians(angle)
            offsets.append(
                (
                    radius * math.cos(radians),
                    radius * math.sin(radians),
                )
            )

    return offsets


def calculate_point_geometry(fig, ax, results):
    """Calculate point positions and crowding in display coordinates."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    point_positions = [
        ax.transData.transform((item["parameters"], item["lowest_loss"]))
        for item in results
    ]

    nearest_distances = []

    for index, (x_position, y_position) in enumerate(point_positions):
        distances = [
            math.hypot(
                x_position - other_x,
                y_position - other_y,
            )
            for other_index, (other_x, other_y) in enumerate(point_positions)
            if other_index != index
        ]
        nearest_distances.append(min(distances) if distances else float("inf"))

    return renderer, point_positions, nearest_distances


def plan_label_positions(fig, ax, results, fontsize):
    """
    Find non-overlapping label positions for a proposed font size.

    Returns:
      placements: selected position for each model
      successful: True when every label avoids all other labels and points
    """
    renderer, point_positions, nearest_distances = calculate_point_geometry(
        fig,
        ax,
        results,
    )
    axes_box = ax.get_window_extent(renderer)

    point_radius = 5.5
    point_boxes = [
        Bbox.from_extents(
            x - point_radius,
            y - point_radius,
            x + point_radius,
            y + point_radius,
        )
        for x, y in point_positions
    ]

    # A point is crowded when another point is close in screen pixels.
    crowded_threshold_pixels = max(28.0, fontsize * 3.2)
    crowded = [
        distance < crowded_threshold_pixels
        for distance in nearest_distances
    ]

    # Place the most crowded points first.
    placement_order = sorted(
        range(len(results)),
        key=lambda index: nearest_distances[index],
    )

    placed_label_boxes = []
    placements = {}
    successful = True

    for index in placement_order:
        item = results[index]

        # Crowded points start farther from the cluster.
        minimum_radius = max(26, int(fontsize * 2.8)) if crowded[index] else 8
        candidate_offsets = make_candidate_offsets(minimum_radius)

        best_offset = None
        best_box = None
        best_score = float("inf")
        best_is_clear = False

        for offset_x, offset_y in candidate_offsets:
            temporary_label = ax.annotate(
                item["model"],
                (item["parameters"], item["lowest_loss"]),
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=fontsize,
                fontweight="medium",
                bbox={
                    "boxstyle": "round,pad=0.08",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.88,
                },
                annotation_clip=False,
            )

            fig.canvas.draw()
            label_box = temporary_label.get_window_extent(renderer).expanded(
                1.10,
                1.22,
            )
            temporary_label.remove()

            label_overlap = sum(
                overlap_area(label_box, previous_box)
                for previous_box in placed_label_boxes
            )

            point_overlap = sum(
                overlap_area(label_box, point_box)
                for point_index, point_box in enumerate(point_boxes)
                if point_index != index
            )

            outside_width = (
                max(0.0, axes_box.x0 - label_box.x0)
                + max(0.0, label_box.x1 - axes_box.x1)
            )
            outside_height = (
                max(0.0, axes_box.y0 - label_box.y0)
                + max(0.0, label_box.y1 - axes_box.y1)
            )

            distance = math.hypot(offset_x, offset_y)

            score = (
                2000.0 * label_overlap
                + 600.0 * point_overlap
                + 250.0 * (outside_width + outside_height)
                + distance
            )

            is_clear = (
                label_overlap == 0
                and point_overlap == 0
                and outside_width == 0
                and outside_height == 0
            )

            if score < best_score:
                best_score = score
                best_offset = (offset_x, offset_y)
                best_box = label_box
                best_is_clear = is_clear

            if is_clear:
                break

        if best_offset is None:
            successful = False
            continue

        if not best_is_clear:
            successful = False

        placements[index] = {
            "offset": best_offset,
            "box": best_box,
            "crowded": crowded[index],
        }
        placed_label_boxes.append(best_box)

    return placements, successful


def place_labels_with_largest_font(
    fig,
    ax,
    results,
    maximum_fontsize=14,
    minimum_fontsize=7,
):
    """
    Use the largest font size for which collision-free label placement works.

    Crowded points always receive leader lines. Other labels receive leader
    lines when they are moved far enough away from their points.
    """
    selected_placements = None
    selected_fontsize = minimum_fontsize

    for fontsize in range(maximum_fontsize, minimum_fontsize - 1, -1):
        placements, successful = plan_label_positions(
            fig,
            ax,
            results,
            fontsize,
        )

        if successful and len(placements) == len(results):
            selected_placements = placements
            selected_fontsize = fontsize
            break

        if fontsize == minimum_fontsize:
            selected_placements = placements
            selected_fontsize = fontsize

    if selected_placements is None:
        raise RuntimeError("Unable to place model labels.")

    for index, item in enumerate(results):
        placement = selected_placements[index]
        offset_x, offset_y = placement["offset"]
        distance = math.hypot(offset_x, offset_y)

        # Always use a line for crowded points. Also use one whenever a label
        # has been moved farther away from its point.
        use_leader_line = placement["crowded"] or distance >= 19

        arrow_properties = None
        if use_leader_line:
            arrow_properties = {
                "arrowstyle": "-",
                "linewidth": 0.75,
                "alpha": 0.78,
                "shrinkA": 2,
                "shrinkB": 4,
                "connectionstyle": "arc3,rad=0.0",
            }

        ax.annotate(
            item["model"],
            (item["parameters"], item["lowest_loss"]),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=selected_fontsize,
            fontweight="medium",
            arrowprops=arrow_properties,
            bbox={
                "boxstyle": "round,pad=0.08",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.88,
            },
            annotation_clip=False,
            zorder=3,
        )

    print(f"Model-label font size used: {selected_fontsize}")
    return selected_fontsize

def main():
    out_files = sorted(SCRIPT_DIR.glob("*.out"))

    if not out_files:
        raise FileNotFoundError(
            f"No .out files were found in:\n{SCRIPT_DIR}"
        )

    # Store one result per model. When several files exist for a model,
    # retain the file with the lowest validation loss.
    best_by_model = {}

    for out_file in out_files:
        result = parse_out_file(out_file)

        if result is None:
            print(f"Skipped: {out_file.name}")
            continue

        model = result["model"]
        previous = best_by_model.get(model)

        if previous is None or result["lowest_loss"] < previous["lowest_loss"]:
            best_by_model[model] = result

    if not best_by_model:
        raise RuntimeError(
            "No model parameter counts and validation losses were found."
        )

    results = sorted(
        best_by_model.values(),
        key=lambda item: model_sort_key(item["model"]),
    )

    parameters = [item["parameters"] for item in results]
    losses = [item["lowest_loss"] for item in results]

    fig, ax = plt.subplots(figsize=(20, 11.25))
    ax.scatter(parameters, losses, s=52, zorder=2)

    ax.set_xlabel("Model parameters", fontsize=32)
    ax.set_ylabel("Lowest validation loss", fontsize=32)
    ax.tick_params(axis="both", labelsize=26)
    ax.set_title(
        f"Lowest Validation Loss vs. Model Parameters "
        f"(Epochs {MIN_EPOCH}-{MAX_EPOCH})", fontsize=36
    )
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.08, y=0.12)

    # # Display parameter counts with commas, for example 205,701,120.
    # ax.xaxis.set_major_formatter(
    #     FuncFormatter(lambda value, position: f"{int(value):,}")
    # )
    # plt.setp(ax.get_xticklabels(), rotation=20)
    # To display them in millions instead:
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{value / 1_000_000:.0f}M")
    )
    plt.setp(ax.get_xticklabels(), rotation=0)

    # Finalize the axes layout before calculating label collisions.
    fig.tight_layout()
    place_labels_with_largest_font(
        fig,
        ax,
        results,
        maximum_fontsize=14,
        minimum_fontsize=7,
    )

    fig.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Plotted {len(results)} models.")
    print(f"Saved figure to: {OUTPUT_FIGURE}")
    print()
    print("Selected result for each model:")

    for item in results:
        print(
            f"{item['model']}: "
            f"parameters={item['parameters']:,}, "
            f"lowest loss={item['lowest_loss']:.10f}, "
            f"epoch={item['epoch']:g}, "
            f"source={item['source']}"
        )


if __name__ == "__main__":
    main()
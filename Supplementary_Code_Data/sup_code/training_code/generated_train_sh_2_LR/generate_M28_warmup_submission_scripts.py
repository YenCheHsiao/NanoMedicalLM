#!/usr/bin/env python3

from pathlib import Path
from typing import List
import re
import stat


# Place this Python file in the same folder as the original M28 script.
SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATE_FILE = SCRIPT_DIR / "run_train_M28_lr1e4_sd1.sh"

SEED = 1

# The maximum learning rates represented by the three Excel columns.
LEARNING_RATES = {
    "lr1e4": "1e-4",
    "lr5e5": "5e-5",
    "lr1e5": "1e-5",
}

# Values from the new table. All other settings are inherited from M28.
EXPERIMENTS = {
    "M28_1": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 0,
        "weight_decay": 0.1,
    },
    "M28_2": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 500,
        "weight_decay": 0.1,
    },
    "M28_3": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 1000,
        "weight_decay": 0.1,
    },
    "M28_4": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 1500,
        "weight_decay": 0.1,
    },
    "M28_5": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 2000,
        "weight_decay": 0.1,
    },
    "M28_6": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 2500,
        "weight_decay": 0.1,
    },
    "M28_7": {
        "lr_schedule": "warmup_cosine",
        "warmup_steps": 3000,
        "weight_decay": 0.1,
    },
}


def replace_flag(script_text: str, flag: str, new_value: str) -> str:
    """Replace exactly one command-line argument in the template."""
    pattern = rf"(?m)^(\s*--{re.escape(flag)}\s+)(\"[^\"]*\"|'[^']*'|[^\s\\]+)(\s*\\?)$"

    updated_text, count = re.subn(
        pattern,
        lambda match: f"{match.group(1)}{new_value}{match.group(3)}",
        script_text,
        count=1,
    )

    if count != 1:
        raise ValueError(
            f"Expected to replace --{flag} exactly once, but found {count} matches."
        )

    return updated_text


def write_unix_text(path: Path, text: str) -> None:
    """Write UTF-8 text using UNIX LF line endings on every operating system."""
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalized_text.encode("utf-8"))


def make_executable(path: Path) -> None:
    """Add executable permissions without removing existing permissions."""
    current_mode = path.stat().st_mode
    path.chmod(
        current_mode
        | stat.S_IXUSR
        | stat.S_IXGRP
        | stat.S_IXOTH
    )


def generate_training_scripts() -> List[Path]:
    if not TEMPLATE_FILE.exists():
        raise FileNotFoundError(
            f"Template script not found:\n{TEMPLATE_FILE}\n\n"
            "Place run_train_M28_lr1e4_sd1.sh in the same folder as this "
            "Python generator."
        )

    template_text = TEMPLATE_FILE.read_text(
        encoding="utf-8",
        errors="replace",
    )

    generated_files = []

    for experiment_name, settings in EXPERIMENTS.items():
        for lr_code, max_lr in LEARNING_RATES.items():
            script_name = (
                f"run_train_{experiment_name}_{lr_code}_sd{SEED}.sh"
            )
            output_path = SCRIPT_DIR / script_name

            output_root = (
                "/home/ych22001/LLM/AI_Physician/Instruction_tuning/"
                "dynbatch_ITqamix_conversation/"
                f"{experiment_name}_{lr_code}_sd{SEED}"
            )

            script_text = template_text

            # Keep --model_name pointing to save_files/M28 because all new
            # experiments inherit the architecture and model setup of M28.
            script_text = replace_flag(
                script_text,
                "lr_schedule",
                settings["lr_schedule"],
            )
            # The learning rate represented by the table column is the
            # maximum learning rate. The starting/minimum learning rate is
            # automatically set to one-tenth of the maximum learning rate.
            start_lr = format(float(max_lr) / 10.0, ".10g")

            script_text = replace_flag(
                script_text,
                "start_lr",
                start_lr,
            )
            script_text = replace_flag(
                script_text,
                "max_lr",
                max_lr,
            )
            script_text = replace_flag(
                script_text,
                "warmup_steps",
                str(settings["warmup_steps"]),
            )
            script_text = replace_flag(
                script_text,
                "weight_decay",
                str(settings["weight_decay"]),
            )
            script_text = replace_flag(
                script_text,
                "output_root",
                f'"{output_root}"',
            )
            script_text = replace_flag(
                script_text,
                "seed",
                str(SEED),
            )

            write_unix_text(output_path, script_text)
            make_executable(output_path)
            generated_files.append(output_path)

            print(
                f"Created {script_name}: "
                f"start_lr={start_lr}, "
                f"max_lr={max_lr}, "
                f"warmup_steps={settings['warmup_steps']}, "
                f"weight_decay={settings['weight_decay']}"
            )

    return generated_files


def generate_submit_all_script(training_scripts: List[Path]) -> Path:
    submit_path = SCRIPT_DIR / "submit_all_M28_warmup_ablation.sh"

    lines = [
        "#!/bin/bash",
        "",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        "",
    ]

    for script_path in training_scripts:
        lines.append(f'sbatch "$SCRIPT_DIR/{script_path.name}"')

    lines.append("")

    write_unix_text(submit_path, "\n".join(lines) + "\n")
    make_executable(submit_path)

    return submit_path


def main() -> None:
    training_scripts = generate_training_scripts()
    submit_script = generate_submit_all_script(training_scripts)

    print()
    print(f"Generated {len(training_scripts)} training scripts.")
    print(f"Generated submission script: {submit_script.name}")
    print()
    print("Submit all runs with:")
    print(f"  ./{submit_script.name}")


if __name__ == "__main__":
    main()
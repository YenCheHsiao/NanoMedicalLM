#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate a text file like:

sbatch a.sh; sbatch b.sh; ... sbatch j.sh;

sbatch k.sh; sbatch l.sh; ...

Adds TWO newlines every 10 files.
"""

from pathlib import Path


def main(output_file="sbatch_all.txt", group_size=10, sort_files=True):
    cwd = Path.cwd()

    # Collect .sh files
    sh_files = [p.name for p in cwd.glob("*.sh")]

    if sort_files:
        sh_files.sort()

    if not sh_files:
        print("No .sh files found.")
        return

    # Build grouped output
    lines = []
    for i in range(0, len(sh_files), group_size):
        group = sh_files[i:i + group_size]
        line = "; ".join(f"sbatch {f}" for f in group) + ";"
        lines.append(line)

    # Join with TWO newlines between groups
    text = "\n\n".join(lines) + "\n"

    out_path = cwd / output_file
    out_path.write_text(text, encoding="utf-8")

    print(f"Generated: {out_path}")
    print("\nPreview:\n")
    print(text)


if __name__ == "__main__":
    main()
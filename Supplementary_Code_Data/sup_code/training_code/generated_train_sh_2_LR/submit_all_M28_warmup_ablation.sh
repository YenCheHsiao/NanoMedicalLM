#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

sbatch "$SCRIPT_DIR/run_train_M28_1_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_1_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_1_lr1e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_2_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_2_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_2_lr1e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_3_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_3_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_3_lr1e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_4_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_4_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_4_lr1e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_5_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_5_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_5_lr1e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_6_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_6_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_6_lr1e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_7_lr1e4_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_7_lr5e5_sd1.sh"
sbatch "$SCRIPT_DIR/run_train_M28_7_lr1e5_sd1.sh"


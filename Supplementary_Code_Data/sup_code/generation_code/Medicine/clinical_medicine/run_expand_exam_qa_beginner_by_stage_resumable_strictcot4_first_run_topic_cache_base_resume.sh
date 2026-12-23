#!/bin/bash

#SBATCH --partition=general-gpu               # Name of Partition
#SBATCH --gres=gpu:1                          # Request 1 GPU card for the job
#SBATCH --constraint=epyc64
#SBATCH --constraint=a100
#SBATCH --mem=256G                            # Request 256GB of available RAM
#SBATCH --output=R-%x_%j.out

module purge

source /gpfs/homefs1/ych22001/miniconda3/etc/profile.d/conda.sh

conda activate HF_LLM

python expand_exam_qa_beginner_by_stage_resumable_strictcot4_first_run_topic_cache_base_resume.py \
  --input_stage base \
  --subject clinical_medicine
  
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

python gen_beginner_knowledge_summaries_from_qa_files_resumable_regenerate.py \
  --subject clinical_medicine \
  --qa_5w1h2ex_json clinical_medicine_exam_qa_beginner_no_dataset_teacher_toc_5w1h2ex_per_topic_exactdup_double1_combined.json \
  --qa_strictcot4_json clinical_medicine_exam_qa_beginner_no_dataset_teacher_toc_strictcot4_per_topic_clean_double0_combined.json \
  --regenerate_from_start \
  --force_new_regeneration

  
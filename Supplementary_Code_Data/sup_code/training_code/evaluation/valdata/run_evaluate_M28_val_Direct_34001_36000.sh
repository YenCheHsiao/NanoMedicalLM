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

python script_dataqa_format_keep_special_tokens_custom_module_index_range.py \
  --model_type custom \
  --model_path /home/ych22001/LLM/AI_Physician/Instruction_tuning/dynbatch_ITqamix_conversation/M28_2_lr1e4_GELU_sd1_notrainacc_save/train/checkpoint-28516 \
  --custom_model_module save_Model_2Kvocab_GK_5w1h2ex_conv_noGoldinVal_all_lowercase \
  --data_path /home/ych22001/LLM/AI_Physician/Instruction_tuning_data/qa_jsonl_5w1h2ex_conv_noGoldinVal/combined_grouped_match_5w1h2ex_Direct_val_qa_only.jsonl \
  --output_name outputs_valDirectQA_34001_36000.json \
  --format json \
  --start_index 34001 \
  --end_index 36000

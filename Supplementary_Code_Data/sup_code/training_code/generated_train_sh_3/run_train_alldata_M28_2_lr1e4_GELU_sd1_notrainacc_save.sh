#!/bin/bash

#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=epyc64
#SBATCH --constraint=a100
#SBATCH --mem=256G
#SBATCH --output=R-%x_%j.out

module purge

source /gpfs/homefs1/ych22001/miniconda3/etc/profile.d/conda.sh

conda activate HF_LLM

cd "/home/ych22001/LLM/AI_Physician/Instruction_tuning/dynbatch_ITqamix_conversation"

python finetune_qa_separate_goldstandard_eval_external_loader_auto_oom.py \
  --model_name "/home/ych22001/LLM/AI_Physician/Instruction_tuning/dynbatch_ITqamix_conversation/save_files/M28" \
  --custom_model_module save_Model_2Kvocab_GK_5w1h2ex_conv_noGoldinVal_all_lowercase \
  --dynamic_batching \
  --seq_len 512 \
  --dtype float32 \
  --lr_schedule warmup_cosine \
  --start_lr 1e-05 \
  --max_lr 1e-4 \
  --warmup_steps 500 \
  --batch_size 32 \
  --grad_accum_steps 1 \
  --eval_batch_size 32 \
  --epochs 15 \
  --logging_strategy epoch \
  --eval_strategy epoch \
  --save_strategy epoch \
  --weight_decay 0.1 \
  --Adam_beta1 0.9 \
  --Adam_beta2 0.999 \
  --max_grad_norm 1.0 \
  --save_total_limit 1 \
  --train_file /home/ych22001/LLM/AI_Physician/Instruction_tuning_data/qa_jsonl_5w1h2ex_conv_noGoldinVal/combined_GKStat_TeacherMD_Conv_noGoldinVal_All.jsonl \
  --val_file /home/ych22001/LLM/AI_Physician/Instruction_tuning_data/qa_jsonl_5w1h2ex_conv_noGoldinVal/combined_grouped_match_val_qa_only.jsonl \
  --output_root "/home/ych22001/LLM/AI_Physician/Instruction_tuning/dynbatch_ITqamix_conversation/alldata_M28_2_lr1e4_GELU_sd1_notrainacc_save" \
  --seed 1 \
  --run_name "" \
  --shuffle_train \
  --no_train_accuracy \
  --enable_keyword_eval \
  --keyword_eval_file /home/ych22001/LLM/AI_Physician/Instruction_tuning/evaluate_FT_GPTGoldStandard/MedGoldQAregex_10.jsonl

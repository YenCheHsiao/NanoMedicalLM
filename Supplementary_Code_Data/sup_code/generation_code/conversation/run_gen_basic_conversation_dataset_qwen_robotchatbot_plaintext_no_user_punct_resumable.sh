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

python gen_basic_conversation_dataset_qwen_robotchatbot_plaintext_no_user_punct_resumable.py \
  --model_name Qwen/Qwen3-14B \
  --out_jsonl basic_robot_chatbot_conversation_qwen_no_user_punct.jsonl \
  --out_json basic_robot_chatbot_conversation_qwen_no_user_punct.json \
  --stats_json basic_robot_chatbot_conversation_qwen_stats_no_user_punct.json \
  --target_records 14000 \
  --batch_size 20
  
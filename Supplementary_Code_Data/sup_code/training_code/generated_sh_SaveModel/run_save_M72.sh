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

python save_Model_4Kvocab_GK_5w1h2ex_conv_all_lowercase.py \
  --num_layers 16 \
  --q_heads 8 \
  --kv_heads 8 \
  --embed_dim 1024 \
  --ffn_neurons 4096 \
  --emb_dropout 0.0 \
  --attn_dropout 0.0 \
  --ffn_dropout 0.0 \
  --resid_dropout 0.0 \
  --save_name "M72" \
  --dtype float32

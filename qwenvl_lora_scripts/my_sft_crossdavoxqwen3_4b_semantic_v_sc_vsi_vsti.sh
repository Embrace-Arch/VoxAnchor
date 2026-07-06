#!/bin/bash
# LoRA Training Script for QwenVL with Cross-Attention DA Integration
# ======================
# Distributed Configuration
# ======================
MASTER_ADDR="127.0.0.1"
MASTER_PORT=$(shuf -i 20000-29999 -n 1)
NPROC_PER_NODE=4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_LOAD_WEIGHTS_ONLY=0
# ======================
# Path Configuration
# ======================
MODEL_PATH="Qwen3-VL-4B-Instruct"
OUTPUT_DIR="./work_dirs/crossdavoxsemantic_v_scqwen4B_lora_vsi_vsti128"
CACHE_DIR="./work_dirs/crossdavoxsemantic_v_scqwen4B_lora_vsi_vsti128/cache"

# ======================
# Data Configuration
# ======================
DATASETS="vsti_train_data%100,vsi_train_data%100" 

# ======================
# LoRA Hyperparameters
# ======================
LORA_R=128                   # LoRA rank (8/16/32/64)
LORA_ALPHA=256               # LoRA alpha (typically 2x of r)
LORA_DROPOUT=0.05           # LoRA dropout (0.05-0.1)
LORA_TARGET_MODULES="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
# ======================
# Training Command
# ======================
torchrun --nproc_per_node=$NPROC_PER_NODE \
         --master_addr=$MASTER_ADDR \
         --master_port=$MASTER_PORT \
         qwenvl_lora/train/train_qwen_cross_davoxsemantic_v_sc_lora_mine.py \
         --model_name_or_path "$MODEL_PATH" \
         --dataset_use "$DATASETS" \
         --output_dir "$OUTPUT_DIR" \
         --cache_dir "$CACHE_DIR" \
         --lora_r $LORA_R \
         --lora_alpha $LORA_ALPHA \
         --lora_dropout $LORA_DROPOUT \
         --lora_target_modules "$LORA_TARGET_MODULES" \
         --bf16 \
         --per_device_train_batch_size 1 \
         --gradient_accumulation_steps 16 \
         --learning_rate 1e-4 \
         --optim adamw_torch \
         --model_max_length 2048 \
         --data_flatten True \
         --data_packing True \
         --max_pixels 451584 \
         --min_pixels 12544 \
         --video_fps 24 \
         --video_max_frames 32 \
         --video_min_frames 32 \
         --video_max_pixels 10436608 \
         --video_min_pixels 200704 \
         --num_train_epochs 2 \
         --warmup_ratio 0.03 \
         --lr_scheduler_type "cosine" \
         --weight_decay 0.01 \
         --logging_steps 10 \
         --save_steps 500 \
         --save_total_limit 2 \
         --dataloader_num_workers 8 \
         --gradient_checkpointing True \
         --deepspeed qwenvl_scripts/zero2.json

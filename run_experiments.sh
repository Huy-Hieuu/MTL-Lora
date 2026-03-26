#!/bin/bash
# Don't use set -e — we want the script to continue even if one step fails

cd "$(dirname "$0")"

echo "========================================="
echo "  MTL-LoRA vs LoRA Reproduction"
echo "========================================="

# 1. Export HF token and CUDA_HOME
export HF_TOKEN=$(grep HF_TOKEN .env | cut -d= -f2)
export CUDA_HOME=/home/user/cuda_home
export PATH="/home/user/.local/bin:$PATH"
python3 -c "from huggingface_hub import login; login(token='$HF_TOKEN')"

# 2. Download eval datasets
echo ""
echo ">>> Step 1: Download eval datasets"
python3 download_eval_data.py

# 3. Create output directories
mkdir -p output/mlora output/lora results experiment

# Helper: find latest checkpoint dir for resume
find_latest_checkpoint() {
    local dir="$1"
    ls -d "${dir}"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1
}

# 4. Train MTL-LoRA (saves checkpoints every 1000 steps, supports resume)
if [ ! -f "./output/mlora/checkpoint/final_checkpoint.pt" ]; then
    echo ""
    echo "========================================="
    echo ">>> Step 2: Training MTL-LoRA"
    echo "========================================="
    RESUME_CKPT=$(find_latest_checkpoint "./output/mlora")
    RESUME_ARG=""
    if [ -n "$RESUME_CKPT" ]; then
        echo "Resuming from checkpoint: $RESUME_CKPT"
        RESUME_ARG="--resume_from_checkpoint $RESUME_CKPT"
    fi
    python3 -u mlora_finetune.py \
        --base_model 'TinyLlama/TinyLlama-1.1B-Chat-v1.0' \
        --data_path ./commonsense_170k_taskid.json \
        --output_dir ./output/mlora \
        --batch_size 8 \
        --num_epochs 3 \
        --learning_rate 3e-4 \
        --cutoff_len 256 \
        --save_step 1000 \
        --adapter_name mlora \
        --lora_target_modules '["q_proj", "k_proj", "v_proj", "o_proj"]' \
        --lora_r 8 \
        --lora_alpha 16 \
        --lambda_num 8 \
        --num_B 3 \
        --temperature 0.1 \
        $RESUME_ARG \
        2>&1 | tee results/train_mlora.log
else
    echo ">>> Step 2: SKIP MTL-LoRA training (checkpoint exists)"
fi

# 5. Train LoRA (saves checkpoints every 1000 steps, supports resume)
if [ ! -f "./output/lora/adapter_model.bin" ]; then
    echo ""
    echo "========================================="
    echo ">>> Step 3: Training LoRA"
    echo "========================================="
    RESUME_CKPT=$(find_latest_checkpoint "./output/lora")
    RESUME_ARG=""
    if [ -n "$RESUME_CKPT" ]; then
        echo "Resuming from checkpoint: $RESUME_CKPT"
        RESUME_ARG="--resume_from_checkpoint $RESUME_CKPT"
    fi
    python3 -u lora_finetune.py \
        --base_model 'TinyLlama/TinyLlama-1.1B-Chat-v1.0' \
        --data_path ./commonsense_170k_taskid.json \
        --output_dir ./output/lora \
        --batch_size 8 \
        --num_epochs 3 \
        --learning_rate 2e-4 \
        --cutoff_len 512 \
        --save_step 1000 \
        --adapter_name lora \
        --lora_target_modules '["q_proj", "k_proj", "v_proj", "o_proj"]' \
        --lora_r 8 \
        --lora_alpha 16 \
        $RESUME_ARG \
        2>&1 | tee results/train_lora.log
else
    echo ">>> Step 3: SKIP LoRA training (checkpoint exists)"
fi

# 6. Eval MTL-LoRA
echo ""
echo "========================================="
echo ">>> Step 4: Evaluating MTL-LoRA"
echo "========================================="
for dataset in boolq piqa social_i_qa hellaswag winogrande ARC-Challenge ARC-Easy openbookqa; do
    if [ -f "experiment/TinyLlama-1.1B-mlora-${dataset}.json" ]; then
        echo "--- SKIP MTL-LoRA on $dataset (already evaluated) ---"
        continue
    fi
    echo "--- Evaluating MTL-LoRA on $dataset ---"
    CUDA_VISIBLE_DEVICES=0 python3 mlora_evaluate.py \
        --model TinyLlama-1.1B \
        --adapter mlora \
        --dataset "$dataset" \
        --base_model 'TinyLlama/TinyLlama-1.1B-Chat-v1.0' \
        --lora_target_modules '["q_proj", "k_proj", "v_proj", "o_proj"]' \
        --batch_size 1 \
        --lora_r 8 \
        --lora_alpha 16 \
        --lambda_num 8 \
        --num_B 3 \
        --temperature 0.1 \
        --lora_weights ./output/mlora/checkpoint/final_checkpoint.pt \
        2>&1 | tee results/mlora_${dataset}.txt
done

# 7. Eval LoRA
echo ""
echo "========================================="
echo ">>> Step 5: Evaluating LoRA"
echo "========================================="
for dataset in boolq piqa social_i_qa hellaswag winogrande ARC-Challenge ARC-Easy openbookqa; do
    if [ -f "experiment/TinyLlama-1.1B-LoRA-${dataset}.json" ]; then
        echo "--- SKIP LoRA on $dataset (already evaluated) ---"
        continue
    fi
    echo "--- Evaluating LoRA on $dataset ---"
    CUDA_VISIBLE_DEVICES=0 python3 lora_evaluate.py \
        --model TinyLlama-1.1B \
        --adapter LoRA \
        --dataset "$dataset" \
        --base_model 'TinyLlama/TinyLlama-1.1B-Chat-v1.0' \
        --lora_target_modules '["q_proj", "k_proj", "v_proj", "o_proj"]' \
        --batch_size 1 \
        --lora_r 8 \
        --lora_alpha 16 \
        --lora_weights ./output/lora \
        2>&1 | tee results/lora_${dataset}.txt
done

# 8. Aggregate results
echo ""
echo "========================================="
echo ">>> Step 6: Aggregating results"
echo "========================================="
python3 aggregate_results.py

echo ""
echo "Done! Results saved to results/comparison.md"

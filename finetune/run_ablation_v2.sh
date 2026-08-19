#!/bin/bash
set -e
cd "$(dirname "$0")/.."

echo "=============================================="
echo "COMPLETE ROUND 1: size=10178 epochs=0.75 (crashed run, now fixed)"
echo "=============================================="
python finetune/train_qlora.py --train-size 10178 --epochs 0.75 --out-dir finetune/adapters/qwen3-4b-medqa-10178
python eval/run_local_slm.py \
  --repo-id Qwen/Qwen3-4B-Instruct-2507 \
  --adapter-path finetune/adapters/qwen3-4b-medqa-10178 \
  --model-name "Qwen3-4B-medqa-ft-10178" \
  --out eval/local_qwen3_4b_ft_10178_results.json

declare -a SIZES=(100 1000 5000 10178)

for N in "${SIZES[@]}"; do
  ADAPTER_DIR="finetune/adapters_v2/qwen3-4b-medqa-${N}-e4"
  echo "=============================================="
  echo "V2 TRAIN size=$N epochs=4 -> $ADAPTER_DIR"
  echo "=============================================="
  python finetune/train_qlora.py --train-size "$N" --epochs 4 --out-dir "$ADAPTER_DIR"

  echo "=============================================="
  echo "V2 EVAL adapter for size=$N"
  echo "=============================================="
  python eval/run_local_slm.py \
    --repo-id Qwen/Qwen3-4B-Instruct-2507 \
    --adapter-path "$ADAPTER_DIR" \
    --model-name "Qwen3-4B-medqa-ftv2-${N}-e4" \
    --out "eval/local_qwen3_4b_ftv2_${N}_results.json"
done

echo "V2 ABLATION COMPLETE"

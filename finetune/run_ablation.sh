#!/bin/bash
set -e
cd "$(dirname "$0")/.."

declare -a SIZES=(100 1000 5000 10178)
declare -a EPOCHS=(3 2 1 0.75)

for i in "${!SIZES[@]}"; do
  N="${SIZES[$i]}"
  E="${EPOCHS[$i]}"
  ADAPTER_DIR="finetune/adapters/qwen3-4b-medqa-${N}"
  echo "=============================================="
  echo "TRAIN size=$N epochs=$E -> $ADAPTER_DIR"
  echo "=============================================="
  python finetune/train_qlora.py --train-size "$N" --epochs "$E" --out-dir "$ADAPTER_DIR"

  echo "=============================================="
  echo "EVAL adapter for size=$N"
  echo "=============================================="
  python eval/run_local_slm.py \
    --repo-id Qwen/Qwen3-4B-Instruct-2507 \
    --adapter-path "$ADAPTER_DIR" \
    --model-name "Qwen3-4B-medqa-ft-${N}" \
    --out "eval/local_qwen3_4b_ft_${N}_results.json"
done

echo "ABLATION COMPLETE"

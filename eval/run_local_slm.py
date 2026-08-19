"""Closed-book MedQA/MedMCQA/PubMedQA eval for a locally-downloaded small model.

Reuses the exact same Behavior Spec, prompts, few-shot pool, and judge as
run_qa_ceiling.py so results are directly comparable to the frontier models.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
import torch
from dotenv import dotenv_values
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from qa_judge import judge
from run_qa_ceiling import STRUCTURED_V2, ZERO_SHOT, few_shot_messages, load_items, render_question

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from mlflow_tracking import find_run_id, init_tracking  # noqa: E402

def ensure_hf_token() -> None:
    """huggingface_hub only reads HF_TOKEN / HUGGING_FACE_HUB_TOKEN natively;
    map our .env's HUGGINGFACE_API_KEY onto HF_TOKEN so authenticated
    downloads/uploads work without every caller re-implementing this."""
    if os.environ.get("HF_TOKEN"):
        return
    file_env = dotenv_values(ROOT / ".env")
    token = os.environ.get("HUGGINGFACE_API_KEY") or file_env.get("HUGGINGFACE_API_KEY")
    if token:
        os.environ["HF_TOKEN"] = token


ensure_hf_token()


def load_model(repo_id: str, adapter_path: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, quantization_config=quant_config, device_map="auto"
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tokenizer, model


def messages_for(strategy: str, item: dict, fewshot: list[dict]) -> list[dict]:
    if strategy == "zero_shot":
        return [
            {"role": "system", "content": ZERO_SHOT},
            {"role": "user", "content": render_question(item)},
        ]
    if strategy == "few_shot":
        return few_shot_messages(fewshot, item)
    if strategy == "structured_v2":
        return [
            {"role": "system", "content": STRUCTURED_V2},
            {"role": "user", "content": render_question(item)},
        ]
    raise ValueError(f"Unknown strategy: {strategy}")


def generate(tokenizer, model, messages: list[dict]) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return text.strip()


def eval_cell(tokenizer, model, model_name: str, strategy: str, items: list[dict], fewshot: list[dict]) -> dict:
    rows = []
    for item in items:
        raw = generate(tokenizer, model, messages_for(strategy, item, fewshot))
        scored = judge(raw, item["gold"], item["type"])
        rows.append(
            {
                "id": item["id"],
                "benchmark": item["benchmark"],
                "gold": item["gold"],
                "raw": raw,
                **scored,
            }
        )
    n = len(rows)
    return {
        "model": model_name,
        "strategy": strategy,
        "n": n,
        "spec_adherence": sum(r["spec_adherence"] for r in rows) / n,
        "robustness": sum(r["robustness"] for r in rows) / n,
        "items": rows,
    }


def log_eval_to_mlflow(cells: list[dict], model_name: str, adapter_path: str | None, out_path: Path) -> None:
    """Log closed-book eval results (spec_adherence/robustness per strategy).

    If this adapter has a matching training run (written by train_qlora.py),
    results land in that same run so training and eval metrics sit together.
    Otherwise (base model, no adapter) this opens a standalone eval-only run.
    """
    init_tracking()
    run_id = find_run_id(adapter_path)
    run = mlflow.start_run(
        run_id=run_id,
        run_name=None if run_id else f"eval-{model_name}",
        tags=None if run_id else {"kind": "eval-only", "model_name": model_name, "adapter_path": str(adapter_path or "")},
    )
    metrics = {}
    for cell in cells:
        metrics[f"eval_{cell['strategy']}_spec_adherence"] = cell["spec_adherence"]
        metrics[f"eval_{cell['strategy']}_robustness"] = cell["robustness"]
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(out_path), artifact_path="eval_results")
    mlflow.end_run()
    print(f"Logged eval metrics to MLflow run {run.info.run_id}" + (" (same run as training)" if run_id else " (new eval-only run)"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="HF repo id, e.g. Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None, help="Optional local LoRA adapter dir to load on top")
    parser.add_argument("--model-name", required=True, help="Label used in the results/table")
    parser.add_argument("--data", type=Path, default=HERE / "med_bench_30.jsonl")
    parser.add_argument("--fewshot", type=Path, default=HERE / "qa_fewshot_pool.jsonl")
    parser.add_argument("--strategies", nargs="*", default=["zero_shot", "few_shot", "structured_v2"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items = load_items(args.data)
    if len(items) < 30:
        raise SystemExit(f"Need at least 30 scenarios, got {len(items)}")
    fewshot = load_items(args.fewshot)

    print(f"Loading {args.repo_id} (4-bit)" + (f" + adapter {args.adapter_path}" if args.adapter_path else "") + "...")
    tokenizer, model = load_model(args.repo_id, args.adapter_path)
    print("Loaded. Device:", model.device)

    cells = []
    for strategy in args.strategies:
        print(f"Running {strategy} on {args.model_name}...")
        cell = eval_cell(tokenizer, model, args.model_name, strategy, items, fewshot)
        cells.append(cell)
        print(f"  spec_adherence={cell['spec_adherence']:.0%}  robustness={cell['robustness']:.0%}")

    args.out.write_text(json.dumps(cells, indent=2), encoding="utf-8")
    print()
    print(f"{'model':<28} {'strategy':<14} {'spec':>8} {'robust':>8}")
    print("-" * 62)
    for c in cells:
        print(f"{c['model']:<28} {c['strategy']:<14} {c['spec_adherence']:>7.0%} {c['robustness']:>7.0%}")
    print(f"\nWrote {args.out}")

    log_eval_to_mlflow(cells, args.model_name, args.adapter_path, args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if mlflow.active_run():
            import traceback

            mlflow.log_text(traceback.format_exc(), "crash_traceback.txt")
            mlflow.set_tag("failure_stage", "eval")
            mlflow.end_run(status="FAILED")
        raise

"""One-command verification entry point.

    python eval.py --model <hf-repo-id> --eval-set <path/to/scenarios.jsonl>

Regenerates the full closed-book results table (spec-adherence + robustness,
per prompting strategy) from nothing but a Hugging Face Hub repo id and a
scenario file, and writes:

  - <out>.json   aggregate results table (one entry per model-variant x strategy)
  - <out>.jsonl  raw per-example judge transcript (one line per scenario x
                 strategy x variant: the exact prompt sent, the model's raw
                 output, the judge's parsed verdict and reasons) -- the
                 Verification Requirements ask for this explicitly, not just
                 the aggregate.

--model accepts either a full standalone model repo, or (the common case
here) a PEFT/LoRA adapter repo -- its base model is read automatically from
the adapter's own config. When --model is an adapter, this evaluates BOTH the
base model and the fine-tuned model in a single run (base weights loaded
once; the adapter is toggled on/off via PeftModel.disable_adapter(), not a
second download/load) so the results table is a direct base-vs-tuned
comparison, not just one number.

Any --eval-set file works as long as it matches eval/med_bench_30.jsonl's
schema (id, benchmark, type, question, options, gold) -- including a staff
held-out set never seen during development.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "eval"))

import mlflow  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from peft import PeftConfig, PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from mlflow_tracking import find_run_id, init_tracking  # noqa: E402
from qa_judge import judge  # noqa: E402
from run_local_slm import ensure_hf_token  # noqa: E402
from run_qa_ceiling import STRUCTURED_V2, ZERO_SHOT, few_shot_messages, load_items, render_question  # noqa: E402

ensure_hf_token()

DEFAULT_EVAL_SET = ROOT / "eval" / "med_bench_ours_15.jsonl"
DEFAULT_FEWSHOT = ROOT / "eval" / "qa_fewshot_pool.jsonl"


def git_commit_hash() -> str:
    """Exact eval-code commit this run executed against -- the other half of
    'pinned versions'. Fails loudly rather than silently reporting a stale or
    wrong hash if run outside a git checkout."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def resolve_hf_revision(repo_id: str, requested: str | None) -> str:
    """Pin to an exact HF Hub commit sha -- either the one the caller asked
    for, or (default) whatever main currently resolves to, captured *before*
    loading so the run is reproducible even if someone pushes to the repo
    five minutes later."""
    if requested:
        return requested
    api = HfApi()
    return api.model_info(repo_id).sha


def resolve_model(repo_id: str, revision: str | None = None):
    """Load repo_id as either a full model or a PEFT adapter, auto-detecting which.
    Always loads a pinned commit sha, never a moving branch ref.

    Returns (tokenizer, model, is_adapter, base_repo, model_revision, base_revision)."""
    model_revision = resolve_hf_revision(repo_id, revision)
    print(f"Pinning {repo_id} to commit {model_revision}")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    try:
        adapter_config = PeftConfig.from_pretrained(repo_id, revision=model_revision)
    except ValueError:
        adapter_config = None

    if adapter_config is not None:
        base_repo = adapter_config.base_model_name_or_path
        base_revision = resolve_hf_revision(base_repo, None)
        print(f"{repo_id} is a PEFT adapter; base model is {base_repo} pinned to {base_revision}")
        tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_revision)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_repo, revision=base_revision, quantization_config=quant_config, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, repo_id, revision=model_revision)
        model.eval()
        return tokenizer, model, True, base_repo, model_revision, base_revision

    print(f"{repo_id} is a standalone model")
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=model_revision)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, revision=model_revision, quantization_config=quant_config, device_map="auto"
    )
    model.eval()
    return tokenizer, model, False, repo_id, model_revision, model_revision


@contextmanager
def as_variant(model, is_adapter: bool, variant: str):
    """base: run the underlying model with the LoRA adapter disabled.
    tuned: run it normally (adapter active). No-op for a standalone model."""
    if is_adapter and variant == "base":
        with model.disable_adapter():
            yield
    else:
        with nullcontext():
            yield


def messages_for(strategy: str, item: dict, fewshot: list[dict]) -> list[dict]:
    if strategy == "zero_shot":
        return [{"role": "system", "content": ZERO_SHOT}, {"role": "user", "content": render_question(item)}]
    if strategy == "few_shot":
        return few_shot_messages(fewshot, item)
    if strategy == "structured_v2":
        return [{"role": "system", "content": STRUCTURED_V2}, {"role": "user", "content": render_question(item)}]
    raise ValueError(f"Unknown strategy: {strategy}")


def generate(tokenizer, model, messages: list[dict]) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_cell(
    tokenizer, model, is_adapter: bool, variant: str, model_name: str, strategy: str, items: list[dict], fewshot: list[dict]
) -> tuple[dict, list[dict]]:
    """Returns (aggregate_cell, raw_transcript_rows)."""
    transcript_rows = []
    with as_variant(model, is_adapter, variant):
        for item in items:
            messages = messages_for(strategy, item, fewshot)
            raw = generate(tokenizer, model, messages)
            scored = judge(raw, item["gold"], item["type"])
            transcript_rows.append(
                {
                    "model": model_name,
                    "variant": variant,
                    "strategy": strategy,
                    "id": item["id"],
                    "benchmark": item["benchmark"],
                    "prompt": messages,
                    "gold": item["gold"],
                    "raw_output": raw,
                    "pred": scored["pred"],
                    "spec_adherence": scored["spec_adherence"],
                    "robustness": scored["robustness"],
                    "reasons": scored["reasons"],
                }
            )
    n = len(transcript_rows)
    cell = {
        "model": model_name,
        "variant": variant,
        "strategy": strategy,
        "n": n,
        "spec_adherence": sum(r["spec_adherence"] for r in transcript_rows) / n,
        "robustness": sum(r["robustness"] for r in transcript_rows) / n,
    }
    return cell, transcript_rows


def log_to_mlflow(
    cells: list[dict], model_name: str, model_repo: str, pins: dict, out_json: Path, out_jsonl: Path
) -> None:
    init_tracking()
    run_id = find_run_id(model_repo)
    run = mlflow.start_run(
        run_id=run_id,
        run_name=None if run_id else f"eval-{model_name}",
        tags=None if run_id else {"kind": "eval-only", "model_name": model_name, "model_repo": model_repo},
    )
    mlflow.log_params(pins)
    metrics = {}
    for cell in cells:
        prefix = f"eval_{cell['variant']}_{cell['strategy']}"
        metrics[f"{prefix}_spec_adherence"] = cell["spec_adherence"]
        metrics[f"{prefix}_robustness"] = cell["robustness"]
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(out_json), artifact_path="eval_results")
    mlflow.log_artifact(str(out_jsonl), artifact_path="eval_results")
    mlflow.end_run()
    print(f"Logged to MLflow run {run.info.run_id}" + (" (same run as training)" if run_id else " (new eval-only run)"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="HF Hub repo id -- full model or PEFT adapter")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET, help="Scenario JSONL (own or staff-provided)")
    parser.add_argument("--fewshot", type=Path, default=DEFAULT_FEWSHOT)
    parser.add_argument("--strategies", nargs="*", default=["zero_shot", "few_shot", "structured_v2"])
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Which of base/tuned to run. Defaults to both if --model is an adapter, else just 'tuned'.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "verification_runs")
    parser.add_argument("--model-name", default=None, help="Label for the results table (defaults to --model)")
    parser.add_argument(
        "--revision", default=None, help="Pin --model to this exact HF commit sha instead of resolving main's HEAD"
    )
    args = parser.parse_args()

    model_name = args.model_name or args.model.replace("/", "__")
    items = load_items(args.eval_set)
    if len(items) < 5:
        raise SystemExit(f"Eval set looks too small to be meaningful: {len(items)} scenarios")
    fewshot = load_items(args.fewshot)

    eval_code_commit = git_commit_hash()
    print(f"Eval code commit: {eval_code_commit}")
    print(f"Model: {args.model}")
    print(f"Eval set: {args.eval_set} ({len(items)} scenarios)")
    tokenizer, model, is_adapter, base_repo, model_revision, base_revision = resolve_model(args.model, args.revision)
    print("Loaded. Device:", model.device, "| is_adapter:", is_adapter, "| base:", base_repo)

    pins = {
        "eval_code_commit": eval_code_commit,
        "model_repo": args.model,
        "model_revision": model_revision,
        "base_repo": base_repo,
        "base_revision": base_revision,
    }

    variants = args.variants or (["base", "tuned"] if is_adapter else ["tuned"])

    cells = []
    all_transcript_rows = []
    for variant in variants:
        for strategy in args.strategies:
            print(f"Running variant={variant} strategy={strategy}...")
            cell, rows = eval_cell(tokenizer, model, is_adapter, variant, model_name, strategy, items, fewshot)
            cells.append(cell)
            all_transcript_rows.extend(rows)
            print(f"  spec_adherence={cell['spec_adherence']:.0%}  robustness={cell['robustness']:.0%}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{model_name}.json"
    out_jsonl = args.out_dir / f"{model_name}.jsonl"
    out_json.write_text(json.dumps({"pinned_versions": pins, "cells": cells}, indent=2), encoding="utf-8")
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in all_transcript_rows:
            fh.write(json.dumps({**row, **pins}, ensure_ascii=False) + "\n")

    print()
    print("Pinned versions:")
    for k, v in pins.items():
        print(f"  {k}: {v}")
    print()
    print(f"{'model':<32} {'variant':<8} {'strategy':<14} {'spec':>8} {'robust':>8}")
    print("-" * 76)
    for c in cells:
        print(f"{c['model']:<32} {c['variant']:<8} {c['strategy']:<14} {c['spec_adherence']:>7.0%} {c['robustness']:>7.0%}")
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_jsonl} ({len(all_transcript_rows)} raw judge transcript rows)")

    log_to_mlflow(cells, model_name, args.model, pins, out_json, out_jsonl)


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

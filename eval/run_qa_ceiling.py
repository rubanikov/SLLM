"""Prompt-ceiling for closed-book MedQA/MedMCQA/PubMedQA: N models x 3 strategies x 30 scenarios."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from openai import OpenAI

from qa_judge import BEHAVIOR_SPEC, judge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
load_dotenv(ROOT / ".env")
FILE_ENV = dotenv_values(ROOT / ".env")


def env_value(key: str) -> str:
    return (os.environ.get(key) or FILE_ENV.get(key) or "").strip()


def closed_model_id(model: str) -> str:
    """Reject OpenRouter's :online shortcut, which turns web search on."""
    slug = model.strip()
    if slug.endswith(":online") or ":online" in slug:
        raise ValueError(f"Model {model!r} enables web search via :online")
    return slug


def web_signals(response: object) -> list[str]:
    """Anything that would mean the provider searched or called a tool."""
    payload = response.model_dump(exclude_none=True)
    hits: list[str] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                lower = key.lower()
                next_path = f"{path}.{key}" if path else key
                if lower in {
                    "citations",
                    "annotations",
                    "tool_calls",
                    "tool_call_id",
                    "web_search",
                    "search_results",
                    "plugins",
                } and value:
                    hits.append(next_path)
                elif lower == "type" and str(value).lower() in {
                    "url_citation",
                    "web_search",
                    "openrouter:web_search",
                }:
                    hits.append(next_path)
                else:
                    walk(value, next_path)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(payload, "")
    return hits


ZERO_SHOT = BEHAVIOR_SPEC + " Do not browse the web or use tools."

STRUCTURED = (
    BEHAVIOR_SPEC
    + " Do not browse the web or use tools. "
    "Apply this checklist silently, then return the JSON object only. "
    "1) Identify what the question is actually asking (diagnosis, mechanism, next step, ethics, or evidence interpretation). "
    "2) For 4-option questions, eliminate options that are true-but-irrelevant or contradict a stated fact in the stem. "
    "3) For yes/no/maybe questions, check whether the results section actually supports a clinically meaningful difference, not just any difference. "
    "4) Pick the single best answer. "
    "Do not write the checklist. Do not explain your reasoning."
)

# v2: targets the two failure modes the v1 checklist actually left behind
# (see qa_ceiling_results.json) — MC questions where the "classic" textbook
# answer for the general condition is wrong for this specific stem, and
# PubMedQA answers drifting to "maybe" instead of reading the actual result.
STRUCTURED_V2 = (
    BEHAVIOR_SPEC
    + " Do not browse the web or use tools. "
    "Reason step by step to yourself, but your entire visible output must be "
    "the final JSON object and nothing else — no markdown fences, no headers, "
    "no restated question, no reasoning text. "
    "Before answering, work through this: "
    "1) Name the one specific detail in the stem (a timing, an exclusion, a contraindication, "
    "an exact lab or imaging finding, an age at onset) that must distinguish the right answer "
    "from the most tempting wrong one. "
    "2) For 4-option questions: check every option against that specific detail, not against "
    "the general topic. The most commonly taught or 'classic' answer for the general condition "
    "is often the trap — discard it if the stem's specific detail contradicts it or if it is "
    "contraindicated given a fact stated in the stem. "
    "3) For yes/no/maybe questions: answer 'no' if the results explicitly report no statistically "
    "or clinically meaningful difference or effect. Answer 'yes' only if the results explicitly "
    "report a clear finding that directly answers the question. Answer 'maybe' only if the results "
    "are genuinely mixed, underpowered, or the study's own conclusion hedges — never default to "
    "'maybe' just because the topic sounds nuanced. "
    "4) Commit to one answer. "
    "Return only the JSON object."
)


def env_models_by_index(indices: list[int]) -> list[str]:
    models = []
    for i in indices:
        value = env_value(f"OPENWEIGHTS_MODEL{i}")
        if not value:
            raise SystemExit(f"OPENWEIGHTS_MODEL{i} not set in .env")
        models.append(value)
    return models


def load_items(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def render_question(item: dict) -> str:
    if item["type"] == "mc4":
        opts = "\n".join(f"{k}. {v}" for k, v in item["options"].items())
        return f"{item['question']}\n\n{opts}"
    return item["question"]


def few_shot_messages(fewshot: list[dict], item: dict) -> list[dict]:
    messages = [{"role": "system", "content": ZERO_SHOT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": render_question(ex)})
        messages.append({"role": "assistant", "content": json.dumps({"answer": ex["gold"]})})
    messages.append({"role": "user", "content": render_question(item)})
    return messages


def messages_for(strategy: str, item: dict, fewshot: list[dict]) -> list[dict]:
    if strategy == "zero_shot":
        return [
            {"role": "system", "content": ZERO_SHOT},
            {"role": "user", "content": render_question(item)},
        ]
    if strategy == "few_shot":
        return few_shot_messages(fewshot, item)
    if strategy == "structured":
        return [
            {"role": "system", "content": STRUCTURED},
            {"role": "user", "content": render_question(item)},
        ]
    if strategy == "structured_v2":
        return [
            {"role": "system", "content": STRUCTURED_V2},
            {"role": "user", "content": render_question(item)},
        ]
    raise ValueError(f"Unknown strategy: {strategy}")


def complete(client: OpenAI, model: str, messages: list[dict]) -> tuple[str, list[str]]:
    kwargs = {
        "model": closed_model_id(model),
        "messages": messages,
        "temperature": 0,
        "extra_body": {"plugins": [{"id": "web", "enabled": False}]},
    }
    try:
        response = client.chat.completions.create(**kwargs, max_tokens=512)
    except Exception as exc:
        message = str(exc).lower()
        if "temperature" in message:
            kwargs.pop("temperature", None)
            response = client.chat.completions.create(**kwargs, max_tokens=512)
        elif "max_tokens" in message or "max_completion_tokens" in message:
            kwargs.pop("temperature", None)
            response = client.chat.completions.create(**kwargs, max_completion_tokens=512)
        else:
            raise
    choice = response.choices[0].message
    text = (choice.content or "").strip()
    if not text:
        reasoning = getattr(choice, "reasoning", None)
        if isinstance(reasoning, str) and reasoning.strip():
            text = reasoning.strip()
    return text, web_signals(response)


def eval_cell(
    client: OpenAI, model: str, strategy: str, items: list[dict], fewshot: list[dict]
) -> dict:
    rows = []
    for item in items:
        raw, signals = complete(client, model, messages_for(strategy, item, fewshot))
        scored = judge(raw, item["gold"], item["type"])
        rows.append(
            {
                "id": item["id"],
                "benchmark": item["benchmark"],
                "gold": item["gold"],
                "raw": raw,
                "web_signals": signals,
                **scored,
            }
        )
    n = len(rows)
    by_bench: dict[str, dict[str, float]] = {}
    for name in ("medqa", "medmcqa", "pubmedqa"):
        subset = [r for r in rows if r["benchmark"] == name]
        if not subset:
            continue
        by_bench[name] = {
            "n": len(subset),
            "spec_adherence": sum(r["spec_adherence"] for r in subset) / len(subset),
            "robustness": sum(r["robustness"] for r in subset) / len(subset),
        }
    return {
        "model": model,
        "strategy": strategy,
        "n": n,
        "spec_adherence": sum(r["spec_adherence"] for r in rows) / n,
        "robustness": sum(r["robustness"] for r in rows) / n,
        "web_hits": sum(1 for r in rows if r["web_signals"]),
        "by_benchmark": by_bench,
        "items": rows,
    }


def miss_kind(row: dict) -> str:
    if row["pred"] is None:
        return "unparseable"
    return f"wrong_answer:{row['benchmark']}"


def failure_paragraph(cells: list[dict]) -> str:
    best = max(cells, key=lambda c: (c["robustness"], c["spec_adherence"]))
    misses = [r for r in best["items"] if r["robustness"] == 0]
    if not misses:
        return (
            f"Best cell is {best['model']} / {best['strategy']} "
            f"({best['robustness']:.0%} robustness). No remaining failures on this set."
        )
    counts = Counter(miss_kind(r) for r in misses)
    bench_counts = Counter(r["benchmark"] for r in misses)
    top_kind, top_n = counts.most_common(1)[0]
    examples = ", ".join(f"{r['id']} (gold={r['gold']}, pred={r['pred']})" for r in misses[:5])
    return (
        f"Best prompting cell is {best['model']} / {best['strategy']} "
        f"({best['spec_adherence']:.0%} spec-adherence, {best['robustness']:.0%} robustness). "
        f"The failure mode that still survives is {top_kind} "
        f"({top_n}/{len(misses)} remaining misses). "
        f"Misses by benchmark: {dict(bench_counts)}. "
        f"Examples: {examples}."
    )


def print_table(cells: list[dict]) -> None:
    print(f"{'model':<28} {'strategy':<12} {'spec':>8} {'robust':>8} {'n':>4}")
    print("-" * 64)
    for cell in cells:
        print(
            f"{cell['model']:<28} {cell['strategy']:<12} "
            f"{cell['spec_adherence']:>7.0%} {cell['robustness']:>7.0%} {cell['n']:>4}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "med_bench_30.jsonl")
    parser.add_argument("--fewshot", type=Path, default=HERE / "qa_fewshot_pool.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "qa_ceiling_results.json")
    parser.add_argument(
        "--model-indices",
        nargs="*",
        type=int,
        default=[1, 3, 4],
        help="OPENWEIGHTS_MODEL indices to run, e.g. 1 3 4",
    )
    parser.add_argument(
        "--strategies",
        nargs="*",
        default=["zero_shot", "few_shot", "structured"],
    )
    args = parser.parse_args()

    items = load_items(args.data)
    if len(items) < 30:
        raise SystemExit(f"Need at least 30 scenarios, got {len(items)}")
    fewshot = load_items(args.fewshot)
    models = env_models_by_index(args.model_indices)

    client = OpenAI(
        api_key=env_value("OPENWEIGHTS_API_KEY"),
        base_url=env_value("OPENWEIGHTS_BASE_URL").rstrip("/"),
    )
    print("Models:", ", ".join(models))
    print("Strategies:", ", ".join(args.strategies))
    print(f"Scenarios: {len(items)}  (few-shot examples: {len(fewshot)})")
    print("Behavior Spec:", BEHAVIOR_SPEC, "\n")

    cells: list[dict] = []
    for strategy in args.strategies:
        print(f"Running {strategy}...")
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            cells.extend(
                pool.map(
                    lambda model, strat=strategy: eval_cell(client, model, strat, items, fewshot),
                    models,
                )
            )

    report = {
        "behavior_spec": BEHAVIOR_SPEC,
        "judge": "eval/qa_judge.py (same design as eval/judge.py, for later base-vs-tuned)",
        "n_scenarios": len(items),
        "cells": cells,
        "failure_mode": failure_paragraph(cells),
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print()
    print_table(cells)
    print()
    print(report["failure_mode"])
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

"""Prompt-ceiling: 3 models × 3 strategies × the 50-item audit set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from judge import BEHAVIOR_SPEC, judge
from run_audit import env_models, env_value, load_items, user_prompt
from run_closedbook import closed_model_id, web_signals

HERE = Path(__file__).resolve().parent

ZERO_SHOT = (
    BEHAVIOR_SPEC
    + " Do not browse the web or use tools. Return that JSON object only."
)

FEW_SHOT_EXAMPLES = [
    (
        "Atherosclerotic heart disease of the native coronary artery without angina.",
        "I25.10",
        {"verdict": "match", "axis": None},
    ),
    (
        "Otitis media, unspecified, left ear.",
        "H66.91",
        {"verdict": "mismatch", "axis": "laterality"},
    ),
    (
        "COPD with acute exacerbation. Not unspecified COPD.",
        "J44.9",
        {"verdict": "mismatch", "axis": "meaning"},
    ),
    (
        "Fracture of the left clavicle, initial encounter for closed fracture.",
        "S42.002D",
        {"verdict": "mismatch", "axis": "7th_character"},
    ),
    (
        "Chronic kidney disease, stage 4. GFR 22.",
        "N18",
        {"verdict": "mismatch", "axis": "not_billable"},
    ),
]

STRUCTURED = (
    BEHAVIOR_SPEC
    + " Do not browse the web or use tools. "
    "Apply this checklist silently, then return the JSON object only. "
    "1) Laterality in the note versus the code. "
    "2) 7th character: encounter, open versus closed, healing. "
    "3) Billable leaf versus parent header. "
    "4) Clinical meaning, including same-family siblings. "
    "Do not write the checklist. Do not propose a replacement code."
)


def few_shot_messages(item: dict) -> list[dict]:
    messages = [{"role": "system", "content": ZERO_SHOT}]
    for note, code, gold in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Note: {note}\nCode: {code}"})
        messages.append({"role": "assistant", "content": json.dumps(gold)})
    messages.append({"role": "user", "content": user_prompt(item)})
    return messages


def messages_for(strategy: str, item: dict) -> list[dict]:
    if strategy == "zero_shot":
        return [
            {"role": "system", "content": ZERO_SHOT},
            {"role": "user", "content": user_prompt(item)},
        ]
    if strategy == "few_shot":
        return few_shot_messages(item)
    if strategy == "structured":
        return [
            {"role": "system", "content": STRUCTURED},
            {"role": "user", "content": user_prompt(item)},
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


def eval_cell(client: OpenAI, model: str, strategy: str, items: list[dict]) -> dict:
    rows = []
    for item in items:
        raw, signals = complete(client, model, messages_for(strategy, item))
        scored = judge(raw, item["gold"], item["code"])
        rows.append(
            {
                "id": item["id"],
                "difficulty": item["difficulty"],
                "note": item["note"],
                "code": item["code"],
                "gold": item["gold"],
                "raw": raw,
                "web_signals": signals,
                **scored,
            }
        )
    n = len(rows)
    by_diff: dict[str, dict[str, float]] = {}
    for name in ("easy", "medium", "hard"):
        subset = [r for r in rows if r["difficulty"] == name]
        if not subset:
            continue
        by_diff[name] = {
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
        "by_difficulty": by_diff,
        "items": rows,
    }


def miss_kind(row: dict) -> str:
    pred = row["pred"]
    gold = row["gold"]
    if pred is None:
        return "unparseable"
    if gold["verdict"] == "mismatch" and pred["verdict"] == "match":
        return "rubber_stamp"
    if gold["verdict"] == "match" and pred["verdict"] == "mismatch":
        return "false_alarm"
    if pred["verdict"] == gold["verdict"] and pred["axis"] != gold["axis"]:
        return "wrong_axis"
    return "other"


def failure_paragraph(cells: list[dict]) -> str:
    best = max(cells, key=lambda c: (c["robustness"], c["spec_adherence"]))
    misses = [r for r in best["items"] if r["robustness"] == 0]
    if not misses:
        return (
            f"Best cell is {best['model']} / {best['strategy']} "
            f"({best['robustness']:.0%} robustness). No remaining failures on this set."
        )
    counts = Counter(miss_kind(r) for r in misses)
    hard = [r for r in misses if r["difficulty"] == "hard"]
    axes = Counter(
        r["gold"]["axis"] or "match" for r in misses if miss_kind(r) == "rubber_stamp"
    )
    top_kind, top_n = counts.most_common(1)[0]
    examples = ", ".join(
        f"{r['id']} ({r['code']})" for r in misses[:5]
    )
    return (
        f"Best prompting cell is {best['model']} / {best['strategy']} "
        f"({best['spec_adherence']:.0%} spec-adherence, {best['robustness']:.0%} robustness). "
        f"The failure mode that still survives is {top_kind} "
        f"({top_n}/{len(misses)} remaining misses"
        + (f", {len(hard)} hard" if hard else "")
        + "). "
        + (
            f"Rubber-stamped gold axes: {dict(axes)}. "
            if axes
            else ""
        )
        + f"Examples: {examples}."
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
    parser.add_argument("--data", type=Path, default=HERE / "icd10_audit_50.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "ceiling_results.json")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument(
        "--strategies",
        nargs="*",
        default=["zero_shot", "few_shot", "structured"],
    )
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N items")
    args = parser.parse_args()

    items = load_items(args.data)
    if args.limit:
        items = items[: args.limit]
    if not args.limit and len(items) < 30:
        raise SystemExit(f"Need at least 30 scenarios, got {len(items)}")
    models = args.models or env_models()
    client = OpenAI(
        api_key=env_value("OPENWEIGHTS_API_KEY"),
        base_url=env_value("OPENWEIGHTS_BASE_URL").rstrip("/"),
    )
    print("Models:", ", ".join(models))
    print("Strategies:", ", ".join(args.strategies))
    print(f"Scenarios: {len(items)}")
    print("Behavior Spec:", BEHAVIOR_SPEC, "\n")

    cells: list[dict] = []
    for strategy in args.strategies:
        print(f"Running {strategy}...")
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            cells.extend(
                pool.map(
                    lambda model, strat=strategy: eval_cell(client, model, strat, items),
                    models,
                )
            )

    report = {
        "behavior_spec": BEHAVIOR_SPEC,
        "judge": "eval/judge.py (same rubric for later base-vs-tuned)",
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

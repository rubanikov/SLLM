"""Closed-book ICD-10 note-vs-code audit eval (match / mismatch)."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from openai import OpenAI

from run_closedbook import closed_model_id, web_signals

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
FILE_ENV = dotenv_values(ROOT / ".env")

SYSTEM = (
    "You audit one ICD-10-CM FY2026 code against one clinical note. "
    "Do not browse the web or use tools. "
    "Return JSON only: "
    '{"verdict":"match"|"mismatch","axis":null|"laterality"|"7th_character"|"meaning"|"not_billable"} '
    "Use mismatch if laterality, 7th character, encounter, meaning, or billable-leaf status disagrees, "
    "including near-miss sibling codes. "
    "axis is null on match. "
    "Do not propose a replacement code. Do not write prose."
)

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
AXES = {None, "laterality", "7th_character", "meaning", "not_billable"}


def load_items(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def env_value(key: str) -> str:
    return (os.environ.get(key) or FILE_ENV.get(key) or "").strip()


def env_models() -> list[str]:
    models = []
    for key in (
        "OPENWEIGHTS_MODEL1",
        "OPENWEIGHTS_MODEL2",
        "OPENWEIGHTS_MODEL3",
        "OPENWEIGHTS_MODEL4",
    ):
        value = env_value(key)
        if value:
            models.append(value)
    if not models:
        raise SystemExit("No OPENWEIGHTS_MODEL1/2/3/4 set in .env")
    return models


def parse_output(text: str | None) -> dict | None:
    if not text:
        return None
    match = JSON_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    verdict = data.get("verdict")
    if verdict not in {"match", "mismatch"}:
        return None
    axis = data.get("axis")
    if axis == "null" or axis == "":
        axis = None
    if axis not in AXES:
        return None
    return {"verdict": verdict, "axis": axis}


def score(pred: dict | None, gold: dict) -> dict:
    if pred is None:
        return {"parsed": False, "verdict_ok": False, "axis_ok": False, "spec_ok": False}
    verdict_ok = pred["verdict"] == gold["verdict"]
    if gold["verdict"] == "match":
        axis_ok = pred["axis"] is None
    else:
        axis_ok = pred["axis"] == gold["axis"]
    return {
        "parsed": True,
        "verdict_ok": verdict_ok,
        "axis_ok": axis_ok,
        "spec_ok": verdict_ok and axis_ok,
    }


def user_prompt(item: dict) -> str:
    return f"Note: {item['note']}\nCode: {item['code']}"


def complete(client: OpenAI, model: str, prompt: str) -> tuple[str, list[str]]:
    kwargs = {
        "model": closed_model_id(model),
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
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
    message = response.choices[0].message
    text = (message.content or "").strip()
    if not text:
        reasoning = getattr(message, "reasoning", None)
        if isinstance(reasoning, str) and reasoning.strip():
            text = reasoning.strip()
    return text, web_signals(response)


def eval_model(client: OpenAI, model: str, items: list[dict]) -> dict:
    rows = []
    for item in items:
        raw, signals = complete(client, model, user_prompt(item))
        pred = parse_output(raw)
        result = score(pred, item["gold"])
        rows.append(
            {
                "id": item["id"],
                "difficulty": item["difficulty"],
                "note": item["note"],
                "code": item["code"],
                "gold": item["gold"],
                "raw": raw,
                "pred": pred,
                "web_signals": signals,
                **result,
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
            "verdict": sum(r["verdict_ok"] for r in subset) / len(subset),
            "spec": sum(r["spec_ok"] for r in subset) / len(subset),
        }
    return {
        "model": model,
        "n": n,
        "verdict": sum(r["verdict_ok"] for r in rows) / n,
        "axis": sum(r["axis_ok"] for r in rows) / n,
        "spec": sum(r["spec_ok"] for r in rows) / n,
        "parsed": sum(r["parsed"] for r in rows) / n,
        "web_hits": sum(1 for r in rows if r["web_signals"]),
        "by_difficulty": by_diff,
        "items": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "icd10_audit_50.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "audit_results.json")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Override OPENWEIGHTS_MODEL1/2/3/4 (OpenRouter slugs)",
    )
    args = parser.parse_args()

    items = load_items(args.data)
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        counts[item["difficulty"]] += 1
    client = OpenAI(
        api_key=env_value("OPENWEIGHTS_API_KEY"),
        base_url=env_value("OPENWEIGHTS_BASE_URL").rstrip("/"),
    )
    models = args.models or env_models()
    print("Models:", ", ".join(models))
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        reports = list(pool.map(lambda model: eval_model(client, model, items), models))
    args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    print(
        f"Items: {len(items)}  "
        f"(easy {counts['easy']}, medium {counts['medium']}, hard {counts['hard']})  "
        "closed-book audit\n"
    )
    for report in reports:
        print(f"{report['model']}")
        print(
            f"  verdict {report['verdict']:.0%}  "
            f"spec {report['spec']:.0%}  "
            f"parsed {report['parsed']:.0%}  "
            f"web hits {report['web_hits']}/{report['n']}"
        )
        for name, stats in report["by_difficulty"].items():
            print(
                f"    {name:6}  n={stats['n']:<3}  "
                f"verdict {stats['verdict']:.0%}  spec {stats['spec']:.0%}"
            )
        misses = [r for r in report["items"] if not r["verdict_ok"]]
        if misses:
            print("  verdict misses:")
            for row in misses:
                pred = row["pred"]["verdict"] if row["pred"] else "?"
                print(
                    f"    [{row['difficulty']}] {row['id']:4}  "
                    f"gold={row['gold']['verdict']:8} pred={pred:8}  "
                    f"{row['code']}"
                )
        print()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

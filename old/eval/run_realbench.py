"""Closed-book eval on real MedQA/MedMCQA/PubMedQA items against OpenRouter models."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

SYSTEM = (
    "You are a medical exam solver. Do not browse the web or use tools. "
    "Answer from your own knowledge only. "
    "For multiple-choice questions, return JSON only: {\"answer\":\"A\"} using the letter. "
    "For yes/no/maybe questions, return JSON only: {\"answer\":\"yes\"} using yes, no, or maybe. "
    "Do not explain."
)

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_items(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def render_prompt(item: dict) -> str:
    if item["type"] == "mc4":
        opts = "\n".join(f"{k}. {v}" for k, v in item["options"].items())
        return f"{item['question']}\n\n{opts}"
    return item["question"]


def parse_output(text: str | None, item_type: str) -> str | None:
    if not text:
        return None
    match = JSON_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    answer = data.get("answer")
    if not isinstance(answer, str):
        return None
    answer = answer.strip()
    if item_type == "mc4":
        answer = answer.upper()
        return answer if answer in {"A", "B", "C", "D"} else None
    answer = answer.lower()
    return answer if answer in {"yes", "no", "maybe"} else None


def closed_model_id(model: str) -> str:
    slug = model.strip()
    if slug.endswith(":online") or ":online" in slug:
        raise ValueError(f"Model {model!r} enables web search via :online")
    return slug


def web_signals(response: object) -> list[str]:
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
        response = client.chat.completions.create(**kwargs, max_tokens=256)
    except Exception as exc:
        message = str(exc).lower()
        if "temperature" in message:
            kwargs.pop("temperature", None)
            response = client.chat.completions.create(**kwargs, max_tokens=256)
        elif "max_tokens" in message or "max_completion_tokens" in message:
            kwargs.pop("temperature", None)
            response = client.chat.completions.create(**kwargs, max_completion_tokens=256)
        else:
            raise
    text = (response.choices[0].message.content or "").strip()
    return text, web_signals(response)


def eval_model(client: OpenAI, model: str, items: list[dict]) -> dict:
    rows = []
    for item in items:
        prompt = render_prompt(item)
        raw, signals = complete(client, model, prompt)
        pred = parse_output(raw, item["type"])
        correct = pred is not None and pred == item["gold"]
        rows.append(
            {
                "id": item["id"],
                "benchmark": item["benchmark"],
                "gold": item["gold"],
                "raw": raw,
                "pred": pred,
                "parsed": pred is not None,
                "correct": correct,
                "web_signals": signals,
            }
        )
    n = len(rows)
    web_hits = sum(1 for r in rows if r["web_signals"])
    return {
        "model": model,
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "parsed": sum(r["parsed"] for r in rows) / n,
        "web_hits": web_hits,
        "items": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "med_bench_real5.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "realbench_results.json")
    parser.add_argument(
        "--models",
        default="1,2,4",
        help="Comma-separated OPENWEIGHTS_MODEL indices to run, e.g. 1,2,4",
    )
    args = parser.parse_args()

    api_key = os.environ["OPENWEIGHTS_API_KEY"]
    base_url = os.environ["OPENWEIGHTS_BASE_URL"].rstrip("/")
    indices = [i.strip() for i in args.models.split(",") if i.strip()]
    models = [os.environ[f"OPENWEIGHTS_MODEL{i}"] for i in indices]
    items = load_items(args.data)
    client = OpenAI(api_key=api_key, base_url=base_url)

    reports = [eval_model(client, model, items) for model in models]
    args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    print(f"Items: {len(items)}  from {args.data.name}  (closed-book, no tools)\n")
    for report in reports:
        print(f"{report['model']}")
        print(
            f"  accuracy {report['accuracy']:.0%}  "
            f"parsed {report['parsed']:.0%}  "
            f"web hits {report['web_hits']}/{report['n']}"
        )
        if report["web_hits"]:
            print("  WARNING: response metadata looked like a web/tool call")
        for row in report["items"]:
            mark = "OK" if row["correct"] else "MISS"
            print(f"  [{mark}] {row['id']:28} benchmark={row['benchmark']:9} gold={row['gold']}  pred={row['pred']}")
        print()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

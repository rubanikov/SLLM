"""Closed-book ICD-10-CM eval against two OpenRouter models."""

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
    "You are an ICD-10-CM FY2026 coder. Do not browse the web or use tools. "
    "Assign only billable diagnosis codes for the stated conditions. "
    "Return JSON only with this shape: "
    '{"codes":["X00.00"],"principal":"X00.00"} '
    "Use official dotted codes. Do not explain."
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
    codes = data.get("codes")
    principal = data.get("principal")
    if not isinstance(codes, list) or not isinstance(principal, str):
        return None
    normalized = [str(c).strip().upper() for c in codes]
    return {"codes": normalized, "principal": principal.strip().upper()}


def score(pred: dict | None, gold: dict) -> dict:
    gold_codes = [c.strip().upper() for c in gold["codes"]]
    gold_principal = gold["principal"].strip().upper()
    if pred is None:
        return {
            "parsed": False,
            "codes_exact": False,
            "principal_exact": False,
            "set_match": False,
        }
    return {
        "parsed": True,
        "codes_exact": pred["codes"] == gold_codes,
        "principal_exact": pred["principal"] == gold_principal,
        "set_match": set(pred["codes"]) == set(gold_codes),
    }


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


def complete(client: OpenAI, model: str, vignette: str) -> tuple[str, list[str]]:
    kwargs = {
        "model": closed_model_id(model),
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": vignette},
        ],
        "temperature": 0,
        # OpenRouter: do not pass tools. Disable web even if the account
        # has it as a default plugin. https://openrouter.ai/docs/guides/features/plugins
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
        raw, signals = complete(client, model, item["input"])
        pred = parse_output(raw)
        result = score(pred, item["gold"])
        rows.append(
            {
                "id": item["id"],
                "task": item["task"],
                "trap": item.get("trap"),
                "gold": item["gold"],
                "raw": raw,
                "pred": pred,
                "web_signals": signals,
                **result,
            }
        )
    n = len(rows)
    web_hits = sum(1 for r in rows if r["web_signals"])
    return {
        "model": model,
        "n": n,
        "codes_exact": sum(r["codes_exact"] for r in rows) / n,
        "principal_exact": sum(r["principal_exact"] for r in rows) / n,
        "set_match": sum(r["set_match"] for r in rows) / n,
        "parsed": sum(r["parsed"] for r in rows) / n,
        "web_hits": web_hits,
        "items": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=HERE / "icd10_traps.jsonl",
        help="JSONL gold file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "trap_results.json",
        help="Where to write the score report",
    )
    parser.add_argument(
        "--models",
        default="1,2",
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
            f"  codes exact {report['codes_exact']:.0%}  "
            f"principal {report['principal_exact']:.0%}  "
            f"set match {report['set_match']:.0%}  "
            f"parsed {report['parsed']:.0%}  "
            f"web hits {report['web_hits']}/{report['n']}"
        )
        if report["web_hits"]:
            print("  WARNING: response metadata looked like a web/tool call")
        for row in report["items"]:
            mark = "OK" if row["codes_exact"] else "MISS"
            pred = row["pred"]["codes"] if row["pred"] else row["raw"][:80]
            print(f"  [{mark}] {row['id']:20} gold={row['gold']['codes']}  pred={pred}")
        print()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

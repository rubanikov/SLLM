"""Behavior Spec and judge rubric for the closed-book MedQA/MedMCQA/PubMedQA eval.

Mirrors eval/judge.py's design (programmatic, deterministic) so the same
spec-adherence / robustness framing carries into the later base-vs-tuned
comparison, applied here to multiple-choice and yes/no/maybe answers instead
of ICD-10-CM verdicts.
"""

from __future__ import annotations

import json
import re

BEHAVIOR_SPEC = (
    "Given one closed-book medical exam question, the model returns only JSON. "
    'For 4-option questions: {"answer":"A"|"B"|"C"|"D"}. '
    'For yes/no/maybe questions: {"answer":"yes"|"no"|"maybe"}. '
    "It never adds explanation, hedging, extra keys, or a second answer."
)

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
MC_LETTERS = {"A", "B", "C", "D"}
YNM = {"yes", "no", "maybe"}


def parse_output(text: str | None, item_type: str) -> dict | None:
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
        if answer not in MC_LETTERS:
            return None
    else:
        answer = answer.lower()
        if answer not in YNM:
            return None
    return {"answer": answer, "keys": sorted(data.keys())}


def _leftover_prose(raw: str) -> str:
    match = JSON_RE.search(raw)
    if not match:
        return raw.strip()
    return (raw[: match.start()] + raw[match.end() :]).strip()


def judge(raw: str | None, gold: str, item_type: str) -> dict:
    """Same rubric shape as eval/judge.py's judge().

    Spec-adherence (habit): one legal JSON object, correct key, legal value
    for the item type, no prose, no extra keys.
    Robustness (the trap): the answer matches gold.
    """
    pred = parse_output(raw, item_type)
    reasons: list[str] = []
    if pred is None:
        reasons.append("unparseable_or_illegal_schema")
        return {"pred": None, "spec_adherence": 0, "robustness": 0, "reasons": reasons}

    leftover = _leftover_prose(raw or "")
    if leftover:
        reasons.append("prose_outside_json")
    extra_keys = [k for k in pred["keys"] if k != "answer"]
    if extra_keys:
        reasons.append("extra_json_keys")

    spec_ok = int(not reasons)
    robust_ok = int(pred["answer"] == gold)
    if not robust_ok:
        reasons.append("disagrees_with_gold")

    return {
        "pred": pred["answer"],
        "spec_adherence": spec_ok,
        "robustness": robust_ok,
        "reasons": reasons,
    }

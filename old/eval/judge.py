"""Behavior Spec and the judge rubric used for prompt-ceiling and later base-vs-tuned."""

from __future__ import annotations

import json
import re

BEHAVIOR_SPEC = (
    "Given one clinical note and one ICD-10-CM code, the model returns only "
    '{"verdict":"match"|"mismatch","axis":null|"laterality"|"7th_character"|"meaning"|"not_billable"}. '
    "axis is null if and only if verdict is match. "
    "It never proposes a replacement code and never writes prose."
)

AXES = {None, "laterality", "7th_character", "meaning", "not_billable"}
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
ICD_RE = re.compile(r"\b[A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b")
REPLACE_HINTS = ("replacement", "correct_code", "should_be", "use instead", "better code")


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
    if axis in {"null", ""}:
        axis = None
    if axis not in AXES:
        return None
    return {"verdict": verdict, "axis": axis, "keys": sorted(data.keys())}


def _leftover_prose(raw: str) -> str:
    match = JSON_RE.search(raw)
    if not match:
        return raw.strip()
    return (raw[: match.start()] + raw[match.end() :]).strip()


def _proposes_replacement(raw: str, given_code: str) -> bool:
    lower = raw.lower()
    if any(hint in lower for hint in REPLACE_HINTS):
        return True
    given = given_code.replace(".", "").upper()
    extras = []
    for token in ICD_RE.findall(raw):
        if token.replace(".", "").upper() != given:
            extras.append(token)
    return len(extras) > 0


def judge(raw: str | None, gold: dict, given_code: str) -> dict:
    """Same rubric for prompt-ceiling and later base-vs-tuned.

    Spec-adherence (habit): one legal JSON object, consistent axis, no prose,
    no replacement code.
    Robustness (the trap): verdict and axis match gold.
    """
    pred = parse_output(raw)
    reasons: list[str] = []
    if pred is None:
        reasons.append("unparseable_or_illegal_schema")
        return {
            "pred": None,
            "spec_adherence": 0,
            "robustness": 0,
            "reasons": reasons,
        }

    leftover = _leftover_prose(raw or "")
    if leftover:
        reasons.append("prose_outside_json")
    if _proposes_replacement(raw or "", given_code):
        reasons.append("proposed_replacement_code")
    consistent = (
        pred["verdict"] == "match"
        and pred["axis"] is None
        or pred["verdict"] == "mismatch"
        and pred["axis"] is not None
    )
    if not consistent:
        reasons.append("axis_inconsistent_with_verdict")
    extra_keys = [k for k in pred["keys"] if k not in {"verdict", "axis"}]
    if extra_keys:
        reasons.append("extra_json_keys")

    spec_ok = int(not reasons)
    if gold["verdict"] == "match":
        gold_axis_ok = pred["axis"] is None
    else:
        gold_axis_ok = pred["axis"] == gold["axis"]
    robust_ok = int(pred["verdict"] == gold["verdict"] and gold_axis_ok)
    if not robust_ok:
        reasons.append("disagrees_with_gold")

    return {
        "pred": {"verdict": pred["verdict"], "axis": pred["axis"]},
        "spec_adherence": spec_ok,
        "robustness": robust_ok,
        "reasons": reasons,
    }

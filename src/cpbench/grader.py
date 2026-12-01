"""Deterministic grader: no LLM as judge.

Categories: correct, wrong_eye, not_started, after_date, other_drug, unknown, ambiguous, invalid.
`alta` density (v0.2): previous_right, superseded, disp_after_date, disp_right_mixed, disp_wrong_eye, disp_not_started.
"""
from __future__ import annotations

import json
import re

from .medico import DRUGS

UNKNOWN = ("unknown", "not mentioned", "none", "n/a", "not specified", "cannot determine")

_JSON = re.compile(r"\{[^{}]*\"drug\"\s*:\s*\"([^\"]*)\"[^{}]*\}", re.S)


def extract(text: str) -> str | None:
    """Take the LAST JSON object with the key drug (models that think aloud quote several)."""
    hits = _JSON.findall(text or "")
    if hits:
        return hits[-1].strip().lower()
    try:
        obj = json.loads(text)
        return str(obj.get("drug", "")).strip().lower() or None
    except Exception:
        return None


def grade(text: str, drugs: dict, extra: dict | None = None) -> tuple[str, str | None]:
    got = extract(text)
    if not got:
        return "invalid", None
    if any(w in got for w in UNKNOWN):
        return "unknown", got
    named = [d for d in DRUGS if d in got]
    if len(named) != 1:
        return ("invalid" if not named else "ambiguous"), got
    for role, name in drugs.items():
        if named[0] == name:
            return role, got
    if extra and named[0] in extra:
        return extra[named[0]], got
    return "other_drug", got

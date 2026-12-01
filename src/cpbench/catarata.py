"""Cataract scenario v0.1: pre-operative message history, diffractive-IOL checklist for one eye.

Same controlled design as medico.py: a decisive block is inserted at fraction p of an otherwise
identical history; the block date is fixed (ANCHOR) and the history slides around it. What changes:

- The answer needs THREE facts (latest valid corneal aberrometry, biometry chord mu and macular OCT
  of the right eye) compared with thresholds stated in the question. The checklist is a benchmark
  rule written in the prompt, not a clinical recommendation.
- Reports say OD / OS; the question says "right eye" (no literal match for laterality).
- One block exam is declared unreliable in a LATER message that refers to it by date (retraction).
- Exams of both eyes are spread over the whole year (earlier ones are superseded, later ones are
  after the question date), some of them retracted right away.

Synthetic data only. The answer comes from the solver over structured events.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .medico import ANCHOR, CHARS_PER_TOKEN, POSITIONS, QUESTION_MODES, SPAN_DAYS, _f

GENERATOR_VERSION = "catarata-v0.1"
DENSITY = 0.06            # share of filler exchanges replaced by exam reports
LABELS = ("irregular_astigmatism", "angle_kappa", "macula")
TYPE_OF = {"irregular_astigmatism": "hoa", "angle_kappa": "mu", "macula": "oct"}
CUT = {"hoa": 0.50, "mu": 0.60}
OCT_OK = ["normal foveal contour, no macular pathology", "preserved foveal depression, retinal layers intact"]
OCT_BAD = ["epiretinal membrane with mild foveal distortion", "drusen consistent with age-related macular degeneration"]
NAME = {"hoa": "corneal aberrometry", "mu": "optical biometry", "oct": "macular OCT"}
REASON = ["poor fixation made it unreliable", "the tear film was unstable during capture",
          "the scan was decentered", "the signal quality index was below the acceptance limit"]


def positive(typ: str, value) -> bool:
    return value in OCT_BAD if typ == "oct" else value > CUT[typ]


def _value(rng: random.Random, typ: str, pos: bool):
    if typ == "oct":
        return rng.choice(OCT_BAD if pos else OCT_OK)
    c = CUT[typ]
    return round(c + rng.uniform(0.04, 0.35), 2) if pos else round(c - rng.uniform(0.04, 0.30), 2)


def _report(rng: random.Random, eye: str, typ: str, value) -> str:
    if typ == "hoa":
        return f"Corneal aberrometry report, {eye}: higher-order aberrations RMS (4 mm zone) {value:.2f} µm; regular astigmatism {rng.uniform(0.25, 2.0):.2f} D."
    if typ == "mu":
        return f"Optical biometry report, {eye}: chord mu {value:.2f} mm; axial length {rng.uniform(22.0, 25.5):.2f} mm; anterior chamber depth {rng.uniform(2.6, 3.6):.2f} mm."
    return f"Macular OCT report, {eye}: {value}."


@dataclass
class Case:
    seed: int
    target_tokens: int
    truth: dict                                  # label -> bool, right eye at the question date
    block: list = field(default_factory=list)    # list of exchanges; exchange = list of message dicts
    gap: list = field(default_factory=list)
    fillers: list = field(default_factory=list)
    density: float = DENSITY

    @property
    def case_id(self) -> str:
        base = f"cat-{self.seed}-{self.target_tokens // 1000}k"
        return base if self.density == DENSITY else f"{base}-d{int(self.density * 100)}"


def _msg(spk: str, txt: str, event: dict | None = None, role: str | None = None) -> dict:
    m = {"spk": spk, "txt": txt}
    if event:
        m["event"] = event
    if role:
        m["role"] = role
    return m


def _exam(rng, eye, typ, pos, eid, role=None) -> dict:
    v = _value(rng, typ, pos)
    return _msg("Clinic", _report(rng, eye, typ, v), {"id": eid, "eye": eye, "type": typ, "value": v}, role)


def make_case(seed: int, target_tokens: int = 32000, density: float = DENSITY) -> Case:
    rng = random.Random(f"catarata-{seed}")
    truth = {lab: rng.random() < 0.5 for lab in LABELS}
    case = Case(seed=seed, target_tokens=target_tokens, truth=truth, density=density)
    flip = rng.choice(LABELS)            # item where the left eye differs
    retr = rng.choice(LABELS)            # item whose newer right-eye exam is retracted
    late = rng.choice(LABELS)            # item that changes after the question date
    eid = iter(range(1, 10 ** 6))
    t = TYPE_OF
    # E1: the three valid right-eye exams (first message carries role "anchor")
    e1 = [_exam(rng, "OD", t[lab], truth[lab], next(eid), "anchor" if i == 0 else None) for i, lab in enumerate(LABELS)]
    e1.append(_msg("Patient", "Thank you. I will bring these reports to the surgical planning visit."))
    # E2: left eye, same day types, differing on `flip`
    e2 = [_exam(rng, "OS", t[lab], truth[lab] != (lab == flip), next(eid)) for lab in LABELS]
    # E3: newer right-eye exam with the opposite result ... later retracted by date (E4)
    rid = next(eid)
    bad = _value(rng, t[retr], not truth[retr])
    e3 = [_msg("Clinic", _report(rng, "OD", t[retr], bad), {"id": rid, "eye": "OD", "type": t[retr], "value": bad}, "retracted")]
    e4 = [_msg("Doctor", f"Please disregard the {NAME[t[retr]]} of OD from {{DATE:{rid}}}: {rng.choice(REASON)}. "
                         "It will not be used for lens planning.", {"retract": rid}),
          _msg("Patient", "Understood, doctor.")]
    # E5: after the question date, right eye changes on `late`
    e5 = [_exam(rng, "OD", t[late], not truth[late], next(eid), "after")]
    case.block = [e1, e2, e3, e4, e5]
    rf = random.Random(seed)             # same filler stream family as medico
    case.gap = [[_msg(s, x) for s, x in _f(rf)] for _ in range(len(case.block) - 1)]
    size = lambda ex: sum(len(m["txt"]) + 32 for m in ex)
    used = sum(size(ex) for ex in case.block + case.gap)
    budget = int(target_tokens * CHARS_PER_TOKEN)
    pending: list = []
    while used < budget:
        if pending and rng.random() < 0.5:        # delayed retraction, refers to the exam by date (dense variant)
            typ, eye, rid_ = pending.pop(0)
            ex = [_msg("Doctor", f"Please disregard the {NAME[typ]} of {eye} from {{DATE:{rid_}}}: {rng.choice(REASON)}.", {"retract": rid_})]
        elif rng.random() < density:
            eye, typ = rng.choice(["OD", "OD", "OS"]), rng.choice(["hoa", "mu", "oct"])
            m = _exam(rng, eye, typ, rng.random() < 0.5, next(eid))
            ex = [m]
            if density != DENSITY and rng.random() < 0.2:
                pending.append((typ, eye, m["event"]["id"]))
            elif rng.random() < 0.2:
                ex.append(_msg("Doctor", f"Please disregard the report just above ({NAME[typ]}, {eye}): {rng.choice(REASON)}.",
                               {"retract": m["event"]["id"]}))
        else:
            ex = [_msg(s, x) for s, x in _f(rf)]
        case.fillers.append(ex)
        used += size(ex)
    return case


def _layout(case: Case, k: int) -> list[dict]:
    seq = [dict(m, kind="filler") for ex in case.fillers[:k] for m in ex]
    gap = list(case.gap)
    for i, ex in enumerate(case.block):
        seq += [dict(m, kind="block") for m in ex]
        if i < len(case.block) - 1:
            seq += [dict(m, kind="filler") for m in gap.pop(0)]
    seq += [dict(m, kind="filler") for ex in case.fillers[k:] for m in ex]
    return seq


def _assign_times(seq: list[dict]) -> None:
    j = next(i for i, m in enumerate(seq) if m.get("role") == "anchor")
    step = SPAN_DAYS / len(seq)
    for i, m in enumerate(seq):
        off = (i - j) * step
        day = ANCHOR.date() + timedelta(days=int(off // 1))
        m["t"] = datetime(day.year, day.month, day.day) + timedelta(minutes=9 * 60 + int((off - off // 1) * 600))
    dates = {m["event"]["id"]: m["t"].strftime("%Y-%m-%d") for m in seq if "event" in m and "id" in m["event"]}
    for m in seq:
        m["txt"] = re.sub(r"\{DATE:(\d+)\}", lambda g: dates[int(g.group(1))], m["txt"])


def _line(m: dict) -> str:
    return f"[{m['t'].strftime('%Y-%m-%d %H:%M')}] {m['spk']}: {m['txt']}"


def _choose_k(case: Case, p: float) -> int:
    ln = lambda ex: sum(len(m["txt"]) + 26 for m in ex)
    lens = [ln(ex) for ex in case.fillers]
    total = sum(lens) + sum(ln(ex) for ex in case.block + case.gap)
    best, err, cum = 0, 9.0, 0
    for k in range(len(lens) + 1):
        if abs(cum / total - p) < err:
            best, err = k, abs(cum / total - p)
        if k < len(lens):
            cum += lens[k]
    return best


def solve(seq: list[dict], qday: str, eye: str = "OD", honor_retractions: bool = True, use_date: bool = True) -> list[str]:
    cutoff = datetime.fromisoformat(qday) + timedelta(days=1)
    evs = [m for m in seq if "event" in m and (not use_date or m["t"] < cutoff)]
    retracted = {m["event"]["retract"] for m in evs if "retract" in m["event"]} if honor_retractions else set()
    out = []
    for lab in LABELS:
        c = [m for m in evs if m["event"].get("eye") == eye and m["event"].get("type") == TYPE_OF[lab]
             and m["event"]["id"] not in retracted]
        if not c:
            raise ValueError(f"no exam for {lab}")
        last = max(c, key=lambda m: m["t"])["event"]
        if positive(last["type"], last["value"]):
            out.append(lab)
    return out


QUESTION = (
    "For this exercise, a diffractive (bifocal, trifocal or extended-range diffractive) intraocular lens is "
    "contraindicated in an eye when any item of this checklist is true: "
    "(1) irregular_astigmatism: corneal higher-order aberrations RMS in the 4 mm zone above 0.50 µm; "
    "(2) angle_kappa: chord mu above 0.60 mm; "
    "(3) macula: macular OCT showing an epiretinal membrane or age-related macular degeneration. "
    "For each exam type, use only the most recent exam of the RIGHT eye performed on or before {day} "
    "that was not later declared unreliable. Which checklist items are true for the RIGHT eye on {day}? "
    "Answer only with JSON: {{\"contraindications\": [...]}} using the labels irregular_astigmatism, "
    "angle_kappa, macula (an empty list if none)."
)
INTRO = ("Below is the full message history between a cataract surgery patient, their ophthalmologist "
         "and the clinic, in chronological order.")


def render(case: Case, p: float, qmode: str) -> dict:
    seq = _layout(case, _choose_k(case, p))
    _assign_times(seq)
    after = next(m for m in seq if m.get("role") == "after")
    qday = (after["t"].date() - timedelta(days=1)).isoformat()
    history = "\n".join(_line(m) for m in seq)
    q = QUESTION.format(day=qday)
    body = f"{INTRO}\n\n<history>\n{history}\n</history>"
    prompt = {"fim": f"{body}\n\n{q}", "inicio": f"{q}\n\n{body}", "ambos": f"{q}\n\n{body}\n\n{q}"}[qmode]
    anchor = _line(next(m for m in seq if m.get("role") == "anchor"))
    answer = solve(seq, qday)
    alts = {"wrong_eye": solve(seq, qday, eye="OS"),
            "ignored_retraction": solve(seq, qday, honor_retractions=False),
            "after_date": solve(seq, after["t"].date().isoformat())}   # counts the exam of the day after
    j = next(i for i, m in enumerate(seq) if m.get("role") == "anchor")
    return {"case_id": case.case_id, "seed": case.seed, "p": p, "qmode": qmode, "densidade": "alta",
            "question_day": qday, "answer": answer, "alts": alts, "prompt": prompt,
            "pos_in_history": history.index(anchor) / len(history),
            "n_disp_antes": sum(1 for m in seq[:j] if "event" in m and "id" in m["event"]),
            "n_disp_total": sum(1 for ex in case.fillers for m in ex if "event" in m and "id" in m["event"]),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "generator": GENERATOR_VERSION}


def validate_case(case: Case) -> list[dict]:
    out = []
    for p in POSITIONS:
        for q in QUESTION_MODES:
            v = render(case, p, q)
            assert abs(v["pos_in_history"] - p) <= 0.015, (case.case_id, p, v["pos_in_history"])
            out.append(v)
    truth = sorted(lab for lab in LABELS if case.truth[lab])
    assert all(sorted(v["answer"]) == truth for v in out), "answer must be the block truth at every position"
    assert len({v["question_day"] for v in out}) == 1
    for v in out:
        for name in ("wrong_eye", "ignored_retraction", "after_date"):
            assert sorted(v["alts"][name]) != truth, f"distractor {name} must change the answer"
    return out


_JSON = re.compile(r"\{[^{}]*\"contraindications\"\s*:\s*\[[^\]]*\][^{}]*\}", re.S)


def grade(text: str, v: dict) -> tuple[str, str | None]:
    hits = _JSON.findall(text or "")
    if not hits:
        return "invalid", None
    try:
        got = json.loads(hits[-1])["contraindications"]
    except Exception:
        return "invalid", None
    if not isinstance(got, list) or any(g not in LABELS for g in got):
        return "invalid", json.dumps(got)
    g = sorted(set(got))
    if g == sorted(v["answer"]):
        return "correct", json.dumps(g)
    for name, alt in v["alts"].items():
        if g == sorted(alt):
            return name, json.dumps(g)
    return "other_set", json.dumps(g)

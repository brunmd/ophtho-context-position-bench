"""Glaucoma task: a long message history between a patient, an ophthalmologist and the clinic.

Question: which eye drop was in use in the RIGHT eye on date T. The decisive block holds the answer
(E1, a drop started in the right eye before T) and three distractors:
- a switch in the LEFT eye (laterality);
- a drop prescribed and NOT started (the pharmacy could not supply it);
- a switch in the right eye AFTER T.

Data are 100% synthetic: no patient name, no brand name, no real data.
The answer key comes from the solver (structured events), never from hand-written text.

v0.2 (2026-12-01): factor `densidade`. `baixa` generates exactly the prompts of v0.1 (hash test).
`alta` replaces ~5% of the filler conversations with eye drop switches scattered across the whole
year (right eye started, left eye, prescription not started), using drugs different from the four
in the block. The name of an eye drop is therefore no longer exclusive to the block, and the answer
requires comparing dates. The answer key does not change: between E1 and E4 there are only the fixed
`gap` exchanges, everything before E1 precedes it (and is superseded), and everything after E4 is
later than the date asked about.

v0.3 (2026-12-01): density `explicita`. An adversarial review showed that, in `alta`, E1 said
"start {a}" without telling the patient to stop the previous eye drop, and nothing in the prompt
stated that each eye uses one eye drop at a time; answering with the previous eye drop was
defensible. `explicita` has the SAME dispersed events as `alta` (same RNG), but E1 tells the patient
to stop the current eye drop and switch, and the question states the rule of one eye drop per eye.
`baixa` and `alta` remain byte for byte identical (hash tests).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

GENERATOR_VERSION = "medico-v0.3"

# Antiglaucoma eye drops (generic name) with the usual monotherapy dosing.
# Dosing strings are there for realism only. They were not validated against product labelling and are not clinical output.
DRUGS = {
    "latanoprost": "1 drop at bedtime",
    "bimatoprost": "1 drop at bedtime",
    "travoprost": "1 drop at bedtime",
    "tafluprost": "1 drop at bedtime",
    "timolol": "1 drop twice a day",
    "betaxolol": "1 drop twice a day",
    "carteolol": "1 drop twice a day",
    "dorzolamide": "1 drop three times a day",
    "brinzolamide": "1 drop twice a day",
    "brimonidine": "1 drop twice a day",
    "netarsudil": "1 drop in the evening",
    "pilocarpine": "1 drop four times a day",
}

SPAN_DAYS = 360          # the history always covers ~1 year; the window slides with p
ANCHOR = datetime(2026, 6, 3, 9, 0)   # date of the answer event (E1), fixed in all variants
GAP_FILLERS = 1          # filler exchanges (question + reply) between the block events

# Calibrated on Qwen3.6 with num_ctx=131072 (2026-11-30): 2.74 characters per token for this text
# (the date and time stamps become many tokens). A first measurement of 6.2 was WRONG: Ollama
# silently truncated the prompt to num_ctx/2. The text is the same for all models; the 'nominal'
# length follows this tokenizer and each provider reports its own.
CHARS_PER_TOKEN = 2.74

POSITIONS = (0.05, 0.25, 0.50, 0.75, 0.95)
QUESTION_MODES = ("fim", "inicio", "ambos")
DENSIDADES = ("baixa", "alta", "explicita")
DENSITY_ALTA = 0.05      # fraction of the filler exchanges replaced by eye drop switches
_DISP_KINDS = ("right", "right", "left", "not_started")   # right eye started weighs double

# ---------------------------------------------------------------- filler

_SYS_MEDS = ["losartan 50 mg", "metformin 850 mg", "atorvastatin 20 mg", "levothyroxine 75 mcg",
             "amlodipine 5 mg", "omeprazole 20 mg", "sertraline 50 mg", "hydrochlorothiazide 25 mg",
             "vitamin D 2000 IU", "aspirin 100 mg", "rosuvastatin 10 mg", "empagliflozin 10 mg"]
_CITIES = ["Lisbon", "Buenos Aires", "Chicago", "Santiago", "Toronto", "Madrid", "Lima", "Bogota",
           "Montevideo", "Porto", "Miami", "Mexico City", "Rome", "Boston"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
_TIMES = ["8:30", "9:15", "10:00", "11:40", "13:20", "14:45", "15:30", "16:10", "17:00"]
_ACTIVITIES = ["swimming", "running", "cycling", "yoga", "weight training", "hiking", "tennis", "dancing"]
_SCREENS = ["computer", "phone", "tablet", "TV", "e-reader"]
_LABS = ["HbA1c", "fasting glucose", "LDL cholesterol", "TSH", "creatinine", "vitamin B12"]


def _f(rng: random.Random) -> list[tuple[str, str]]:
    """One filler 'exchange': 1 to 3 messages on a subject that does not touch the eye drop."""
    r = rng.randrange(22)
    med, med2 = rng.sample(_SYS_MEDS, 2)
    city, day, time = rng.choice(_CITIES), rng.choice(_DAYS), rng.choice(_TIMES)
    act, scr, lab = rng.choice(_ACTIVITIES), rng.choice(_SCREENS), rng.choice(_LABS)
    iop_r, iop_l = rng.randint(12, 21), rng.randint(12, 21)
    mins = rng.choice([20, 30, 40, 45, 60, 90])
    if r == 0:
        return [("Patient", f"Hi doctor, can I move my next appointment to {day} at {time}? I have a work meeting."),
                ("Clinic", f"Of course. Your appointment is now on {day} at {time}. Please arrive 15 minutes early.")]
    if r == 1:
        return [("Patient", f"My cardiologist changed my {med} last week. Do you need to know about that?"),
                ("Doctor", f"Thank you for telling me. I updated your chart with the new {med}. It does not change your eye plan.")]
    if r == 2:
        return [("Patient", f"After {mins} minutes on the {scr} my eyes feel tired. Is that normal?"),
                ("Doctor", "That is very common. Try the 20-20-20 rule: every 20 minutes, look 20 feet away for 20 seconds, and blink fully.")]
    if r == 3:
        return [("Doctor", f"Your eye pressure today was {iop_r} mmHg in the right eye and {iop_l} mmHg in the left eye. "
                           "The optic nerve photos look similar to the last visit.")]
    if r == 4:
        return [("Patient", f"I'm traveling to {city} next month for two weeks. Anything I should prepare?"),
                ("Doctor", "Take enough of all your medicines for the whole trip plus a few extra days, and keep them in your hand luggage.")]
    if r == 5:
        return [("Patient", f"I started {act} three times a week. Is exercise OK for my eyes?"),
                ("Doctor", f"Yes, regular {act} is good for your general health. Just avoid rubbing your eyes and use goggles if needed.")]
    if r == 6:
        return [("Patient", f"My lab results came back: {lab} was slightly out of range. Should I worry?"),
                ("Doctor", f"That result is for your primary care doctor to review. Please share it with them; it does not change anything in our follow-up.")]
    if r == 7:
        return [("Clinic", f"Reminder: your visual field test is scheduled for {day} at {time}. The test takes about {mins} minutes."),
                ("Patient", "Thanks, I'll be there.")]
    if r == 8:
        return [("Patient", "Can I drive at night? The headlights seem a bit glary lately."),
                ("Doctor", "Some glare at night is common at your age. We will check your lenses at the next visit; until then, avoid long night drives if you feel unsafe.")]
    if r == 9:
        return [("Patient", f"My new glasses are ready. The optician said the reading part changed a little."),
                ("Doctor", "Good. It usually takes one or two weeks to adapt to a new reading prescription.")]
    if r == 10:
        return [("Patient", f"I forgot to ask: is it OK to take {med2} at the same time as my other pills?"),
                ("Doctor", f"Please confirm the timing of {med2} with the doctor who prescribed it. From the eye point of view there is no problem.")]
    if r == 11:
        return [("Patient", "My insurance asked for a medical report for the eye exams. Can the clinic send it?"),
                ("Clinic", "Yes. We will email the report within three business days.")]
    if r == 12:
        return [("Patient", f"My blood pressure at home was {rng.randint(118, 146)}/{rng.randint(72, 92)} this morning."),
                ("Doctor", "Thanks for checking. Keep a simple diary and show it to your primary care doctor.")]
    if r == 13:
        return [("Patient", "My sister was just told she has high eye pressure too. Should she get checked?"),
                ("Doctor", "Yes. First-degree relatives have a higher risk. She should book a full eye exam.")]
    if r == 14:
        return [("Doctor", f"Your OCT scan from this week shows a stable nerve fiber layer compared with the previous scan. "
                           f"We will repeat it in six months.")]
    if r == 15:
        return [("Patient", "I've been sleeping badly and wake up with dry mouth. Could that be related to my eyes?"),
                ("Doctor", "Probably not related to the eyes. Mention it to your primary care doctor; a sleep evaluation may help.")]
    if r == 16:
        return [("Patient", f"Is it safe to use sunglasses all day when I'm at the beach in {city}?"),
                ("Doctor", "Yes, sunglasses with UV protection are a good idea outdoors.")]
    if r == 17:
        return [("Clinic", f"Your appointment on {day} was confirmed. Parking is available on the second floor."),]
    if r == 18:
        return [("Patient", "I read online that coffee raises eye pressure. Should I stop?"),
                ("Doctor", "Moderate coffee, one or two cups a day, is fine. There is no need to stop.")]
    if r == 19:
        return [("Patient", f"My endocrinologist adjusted my {med}. I'll bring the new prescription to the next visit."),
                ("Doctor", f"Perfect. Bring the list of all your current pills and we will update the chart.")]
    if r == 20:
        return [("Patient", f"I spend about {rng.randint(4, 10)} hours a day reading on the {scr}. Do I need special glasses?"),
                ("Doctor", "An intermediate-distance prescription may help. We can measure it at your next visit.")]
    return [("Doctor", f"Gonioscopy today showed open angles in both eyes. Pressure was {iop_r} on the right and {iop_l} on the left.")]


def _med(rng: random.Random, kind: str, x: str) -> tuple[list[tuple[str, str]], dict]:
    """Eye drop switch outside the block (`alta` density): messages + structured event."""
    iop = rng.randint(19, 26)
    if kind == "right":
        return ([("Doctor", f"Your right eye pressure was {iop} mmHg today, above target. For the RIGHT eye, switch to {x}, {DRUGS[x]}. The left eye stays the same."),
                 ("Patient", f"Got it. I picked it up and started {x} in the right eye today.")],
                {"eye": "right", "drug": x, "status": "started"})
    if kind == "left":
        return ([("Doctor", f"The left eye pressure was {iop} mmHg today. For the LEFT eye, change to {x}, {DRUGS[x]}. Do not change anything in the right eye."),
                 ("Patient", f"OK, I started {x} in the left eye today.")],
                {"eye": "left", "drug": x, "status": "started"})
    return ([("Doctor", f"I would like to try {x} in the RIGHT eye, {DRUGS[x]}."),
             ("Patient", f"My insurance did not approve {x}, so I could not start it."),
             ("Doctor", f"Understood. Do not start {x}. Keep the right eye on the drop you already use.")],
            {"eye": "right", "drug": x, "status": "not_started"})


@dataclass
class Case:
    seed: int
    target_tokens: int
    drugs: dict                       # role -> eye drop name
    fillers: list = field(default_factory=list)   # list of exchanges; each exchange = list of (speaker, text)
    gap: list = field(default_factory=list)       # fixed exchanges interleaved in the block (identical in the 15 variants)
    question_date: str = ""
    densidade: str = "baixa"
    med: dict = field(default_factory=dict)       # index in fillers -> event (`alta` density)
    disp_kinds: dict = field(default_factory=dict)  # dispersed eye drop -> kind (right, left, not_started)

    @property
    def case_id(self) -> str:
        base = f"med-{self.seed}-{self.target_tokens // 1000}k"
        return base if self.densidade == "baixa" else f"{base}-{self.densidade}"


def _block(drugs: dict, explicit: bool = False) -> list[dict]:
    """Decisive block: structured events (for the solver) + messages (for the text)."""
    a, b, c, d = drugs["correct"], drugs["wrong_eye"], drugs["not_started"], drugs["after_date"]
    if explicit:
        e1 = [("Doctor", f"Your right eye pressure is above target. For the RIGHT eye, stop your current drop and switch to {a}, {DRUGS[a]}. Keep the left eye exactly as it is."),
              ("Patient", f"OK doctor, I bought it, stopped the old drop and started {a} in the right eye today.")]
    else:
        e1 = [("Doctor", f"Your right eye pressure is above target. For the RIGHT eye, start {a}, {DRUGS[a]}. Keep the left eye exactly as it is."),
              ("Patient", f"OK doctor, I bought it and started {a} in the right eye today.")]
    return [
        {"role": "correct", "event": {"eye": "right", "drug": a, "status": "started"}, "msgs": e1},
        {"role": "wrong_eye", "event": {"eye": "left", "drug": b, "status": "started"},
         "msgs": [("Doctor", f"Looking at the left eye results, please switch the LEFT eye to {b}, {DRUGS[b]}. The right eye stays as we agreed."),
                  ("Patient", f"Done, the left eye is now on {b}.")]},
        {"role": "not_started", "event": {"eye": "right", "drug": c, "status": "not_started"},
         "msgs": [("Doctor", f"I would like to change the RIGHT eye to {c}, {DRUGS[c]}."),
                  ("Patient", f"The pharmacy does not have {c} and can only order it in three weeks. What should I do?"),
                  ("Doctor", f"Then do not start {c} for now. Keep using what you already use in the right eye until we talk again.")]},
        {"role": "after_date", "event": {"eye": "right", "drug": d, "status": "started"},
         "msgs": [("Doctor", f"From today, in the RIGHT eye, stop your current drop and use {d}, {DRUGS[d]}."),
                  ("Patient", f"Understood. I started {d} in the right eye today.")]},
    ]


def make_case(seed: int, target_tokens: int = 32000, densidade: str = "baixa") -> Case:
    if densidade not in DENSIDADES:
        raise ValueError(densidade)
    rng = random.Random(seed)
    names = rng.sample(sorted(DRUGS), 4)
    drugs = dict(zip(("correct", "wrong_eye", "not_started", "after_date"), names))
    case = Case(seed=seed, target_tokens=target_tokens, drugs=drugs, densidade=densidade)
    budget_chars = int(target_tokens * CHARS_PER_TOKEN)   # nominal; the real token count comes from each tokenizer
    block_chars = sum(len(t) + 32 for ev in _block(drugs, densidade == "explicita") for _, t in ev["msgs"])
    case.gap = [_f(rng) for _ in range(3 * GAP_FILLERS)]
    used = block_chars + sum(len(t) + 32 for ex in case.gap for _, t in ex)
    while used < budget_chars:
        ex = _f(rng)
        case.fillers.append(ex)
        used += sum(len(t) + 32 for _, t in ex)
    if densidade in ("alta", "explicita"):
        # Separate RNG: the `baixa` density stays identical to v0.1
        rng2 = random.Random(f"densidade-alta-{seed}-{target_tokens}")
        pool = sorted(set(DRUGS) - set(names))          # never the 4 eye drops of the block
        rng2.shuffle(pool)
        by_kind = {"right": pool[:3], "left": pool[3:6], "not_started": pool[6:8]}
        n = max(1, round(len(case.fillers) * DENSITY_ALTA))
        for i in sorted(rng2.sample(range(len(case.fillers)), n)):
            kind = rng2.choice(_DISP_KINDS)
            x = rng2.choice(by_kind[kind])
            case.fillers[i], case.med[i] = _med(rng2, kind, x)
            case.disp_kinds[x] = kind
    return case


def _stamp(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M")


def _layout(case: Case, k: int) -> list[dict]:
    """Final order: fillers[0:k], E1, gap filler, E2, gap filler, E3, gap filler, E4, rest."""
    def flat(exs, base=None):
        out = []
        for j, ex in enumerate(exs):
            ev = case.med.get(base + j) if base is not None else None
            for s, t in ex:
                m = {"kind": "med" if ev else "filler", "spk": s, "txt": t}
                if ev:
                    m["event"] = ev
                out.append(m)
        return out
    seq: list[dict] = flat(case.fillers[:k], 0)
    rest = list(case.fillers[k:])
    gap = list(case.gap)
    for i, ev in enumerate(_block(case.drugs, case.densidade == "explicita")):
        for s, t in ev["msgs"]:
            seq.append({"kind": "block", "role": ev["role"], "event": ev["event"], "spk": s, "txt": t})
        if i < 3:
            seq += flat([gap.pop(0) for _ in range(GAP_FILLERS)])
    seq += flat(rest, k)
    return seq


def _assign_times(seq: list[dict]) -> None:
    """Uniform dates: E1 always falls on ANCHOR; the start of the history slides with the position."""
    j_e1 = next(i for i, m in enumerate(seq) if m.get("role") == "correct")
    step_days = SPAN_DAYS / len(seq)
    for i, m in enumerate(seq):
        off = (i - j_e1) * step_days
        day = ANCHOR.date() + timedelta(days=int(off // 1))
        frac = off - (off // 1)
        minutes = 9 * 60 + int(frac * 10 * 60)          # maps the fraction of the day to 09:00-19:00
        m["t"] = datetime(day.year, day.month, day.day) + timedelta(minutes=minutes)
        m["stamp"] = _stamp(m["t"])


def _line(m: dict) -> str:
    return f"[{m['stamp']}] {m['spk']}: {m['txt']}"


def _choose_k(case: Case, p: float) -> int:
    """k = number of fillers before E1 such that the answer line falls at fraction p of the characters."""
    lens = [sum(len(f"[2026-01-01 09:00] {s}: {t}") + 1 for s, t in ex) for ex in case.fillers]
    block_len = sum(len(f"[2026-01-01 09:00] {s}: {t}") + 1 for ev in _block(case.drugs, case.densidade == "explicita") for s, t in ev["msgs"])
    block_len += sum(len(f"[2026-01-01 09:00] {s}: {t}") + 1 for ex in case.gap for s, t in ex)
    total = sum(lens) + block_len
    best_k, best_err, cum = 0, 1e9, 0
    for k in range(len(lens) + 1):
        err = abs(cum / total - p)
        if err < best_err:
            best_k, best_err = k, err
        if k < len(lens):
            cum += lens[k]
    return best_k


def solve(seq: list[dict], question_day: str) -> str:
    """Answer key: last 'started' event in the right eye dated on or before the day asked about."""
    events = [(m["t"], m["event"]) for m in seq
              if "event" in m and m["spk"] == "Patient" and m["event"]["status"] == "started"]
    cutoff = datetime.fromisoformat(question_day) + timedelta(days=1)   # end of the day asked about
    valid = [(t, e) for t, e in events if e["eye"] == "right" and t < cutoff]
    if not valid:
        raise ValueError("sem evento valido antes da data")
    return max(valid, key=lambda x: x[0])[1]["drug"]


QUESTION = ("Which glaucoma eye drop was the patient using in the RIGHT eye on {day}? "
            "Answer only with JSON: {{\"drug\": \"<generic name>\"}}")
RULE = ("In this history each eye is on one glaucoma eye drop at a time: when a new drop is started in an eye, "
        "it replaces the previous one in that eye. ")

INTRO = ("Below is the full message history between a patient, their ophthalmologist and the clinic, "
         "in chronological order.")


def _extra_roles(case: Case, seq: list[dict], qday: str) -> dict:
    """Role of each dispersed eye drop in this variant (so the grader can separate the errors)."""
    cutoff = datetime.fromisoformat(qday) + timedelta(days=1)
    j_e1 = next(i for i, m in enumerate(seq) if m.get("role") == "correct")
    prev = [m["event"]["drug"] for m in seq[:j_e1] if m.get("kind") == "med" and m["spk"] == "Patient"
            and m["event"]["eye"] == "right" and m["event"]["status"] == "started"]
    roles = {}
    if prev:
        roles[prev[-1]] = "previous_right"       # the eye drop the right eye was using just before the correct one
    for x, kind in case.disp_kinds.items():
        if x in roles:
            continue
        if kind == "left":
            roles[x] = "disp_wrong_eye"
        elif kind == "not_started":
            roles[x] = "disp_not_started"
        else:
            ts = [m["t"] for m in seq if m.get("kind") == "med" and m["spk"] == "Patient"
                  and m["event"]["drug"] == x and m["event"]["status"] == "started"]
            if all(t < cutoff for t in ts):
                roles[x] = "superseded"          # used in the right eye BEFORE the correct eye drop
            elif all(t >= cutoff for t in ts):
                roles[x] = "disp_after_date"     # started in the right eye AFTER the date
            else:
                roles[x] = "disp_right_mixed"
    return roles


def render(case: Case, p: float, qmode: str) -> dict:
    k = _choose_k(case, p)
    seq = _layout(case, k)
    _assign_times(seq)
    e4 = next(m for m in seq if m.get("role") == "after_date")
    qday = (e4["t"].date() - timedelta(days=1)).isoformat()
    history = "\n".join(_line(m) for m in seq)
    q = (RULE if case.densidade == "explicita" else "") + QUESTION.format(day=qday)
    body = f"{INTRO}\n\n<history>\n{history}\n</history>"
    if qmode == "fim":
        prompt = f"{body}\n\n{q}"
    elif qmode == "inicio":
        prompt = f"{q}\n\n{body}"
    elif qmode == "ambos":
        prompt = f"{q}\n\n{body}\n\n{q}"
    else:
        raise ValueError(qmode)
    e1_line = _line(next(m for m in seq if m.get("role") == "correct"))
    pos_hist = history.index(e1_line) / len(history)
    j_e1 = next(i for i, m in enumerate(seq) if m.get("role") == "correct")
    n_before = sum(1 for m in seq[:j_e1] if m.get("kind") == "med" and m["spk"] == "Patient")
    return {
        "case_id": case.case_id, "seed": case.seed, "p": p, "qmode": qmode, "densidade": case.densidade,
        "question_day": qday, "answer": solve(seq, qday), "drugs": case.drugs,
        "extra_roles": _extra_roles(case, seq, qday),
        "n_disp_antes": n_before, "n_disp_total": len(case.med),
        "prompt": prompt, "pos_in_history": pos_hist,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "generator": GENERATOR_VERSION,
    }


def validate_case(case: Case) -> list[dict]:
    """Render the 15 variants and fail if the answer key, the date or the position deviate from what was requested."""
    out = []
    for p in POSITIONS:
        for q in QUESTION_MODES:
            v = render(case, p, q)
            assert abs(v["pos_in_history"] - p) <= 0.01, (case.case_id, p, v["pos_in_history"])
            assert v["prompt"].count(case.drugs["correct"]) == 2, "resposta deve aparecer so no evento E1"
            out.append(v)
    answers = {v["answer"] for v in out}
    days = {v["question_day"] for v in out}
    assert answers == {case.drugs["correct"]}, answers
    assert len(days) == 1, days
    return out

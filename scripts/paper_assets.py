"""Generates every table, figure and data-derived number of the paper from the raw JSONL files.

  .venv/bin/python scripts/paper_assets.py

Outputs go to paper/generated/ (LaTeX fragments and numbers.tex) and paper/figures/ (PDF).
main.tex only \\input{}s these files, so counts in the text cannot drift from the data.
"""
from __future__ import annotations

import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analise import load, wilson  # noqa: E402

GEN = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"
RES = ROOT / "resultados"
POSITIONS = (0.05, 0.25, 0.50, 0.75, 0.95)
Q36, Q38 = "qwen3.6:35b-a3b-q4_K_M", "qwen3.8:27b"

MODEL = {
    "claude-fable-5-2": "Claude Fable 5.2", "claude-opus-5-5": "Claude Opus 5.5", "claude-sonnet-5": "Claude Sonnet 5",
    "claude-haiku-5-5": "Claude Haiku 5.5", "gpt-6.2-astra": "GPT-6.2 Astra", "gpt-6.2-sol": "GPT-6.2 Sol",
    Q36: "Qwen3.6-35B-A3B", Q38: "Qwen3.8-27B",
}
API_ORDER = list(MODEL)[:6]
COND = {("colirio", "baixa"): "G-isolated", ("colirio", "alta"): "G-dispersed", ("colirio", "explicita"): "G-explicit",
        ("catarata", "alta"): "C-standard", ("catarata", "d50"): "C-dense"}
QM = {"fim": "end", "inicio": "start", "ambos": "both"}
ERR = {
    "wrong_eye": "Wrong eye", "not_started": "Prescribed, never started", "after_date": "Started after the date",
    "previous_right": "Previous right-eye drop", "superseded": "Older right-eye drop",
    "disp_after_date": "Later right-eye drop", "disp_right_mixed": "Right-eye drop used earlier and later",
    "disp_wrong_eye": "Wrong eye (elsewhere in history)", "disp_not_started": "Never started (elsewhere)",
    "other_drug": "Drug absent from history", "unknown": "Answered unknown", "ambiguous": "Several drugs",
    "invalid": "Unparseable", "ignored_retraction": "Used a retracted exam", "other_set": "Other wrong set",
}
# API runs that stopped before the planned number of calls: (model, cell) -> planned calls
PLANNED = {
    ("gpt-6.2-sol", ("colirio", "alta", 32000, "fim")): 40, ("gpt-6.2-sol", ("catarata", "d50", 32000, "fim")): 40,
    ("claude-opus-5-5", ("colirio", "alta", 128000, "fim")): 15, ("claude-haiku-5-5", ("colirio", "alta", 128000, "fim")): 40,
    ("claude-haiku-5-5", ("catarata", "d50", 32000, "inicio")): 40,
}
API_COLS = [("colirio", "alta", 32000, "fim"), ("colirio", "alta", 32000, "inicio"), ("colirio", "alta", 128000, "fim"),
            ("catarata", "alta", 32000, "fim"), ("catarata", "d50", 32000, "fim"), ("catarata", "d50", 32000, "inicio")]


def ok(r) -> bool:
    return r["category"] == "correct"


def ok_lenient(r) -> bool:
    """Also accepts the drop the right eye was on just before the correct one (defensible under G-dispersed wording)."""
    return ok(r) or (r["category"] == "previous_right" and r["densidade"] == "alta")


def cp_upper(k_err: int, n: int, alpha: float = 0.05) -> float:
    """One-sided exact (Clopper-Pearson) upper bound for an error rate."""
    if k_err == 0:
        return 1 - alpha ** (1 / n)
    lo, hi = k_err / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        tail = sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k_err + 1))
        lo, hi = (mid, hi) if tail > alpha else (lo, mid)
    return hi


def binom_two_sided(b: int, c: int) -> float:
    """Exact McNemar / sign test."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def cochran_q(matrix: list[list[int]], perms: int = 20000, seed: int = 0) -> float:
    """Permutation p value of Cochran's Q over positions, permuting positions within each base case."""
    def q(m):
        k = len(m[0])
        col = [sum(r[j] for r in m) for j in range(k)]
        row = [sum(r) for r in m]
        t = sum(row)
        den = k * t - sum(x * x for x in row)
        return 0.0 if den == 0 else (k - 1) * (k * sum(x * x for x in col) - t * t) / den
    obs, rng = q(matrix), random.Random(seed)
    return (sum(q([rng.sample(r, len(r)) for r in matrix]) >= obs - 1e-12 for _ in range(perms)) + 1) / (perms + 1)


def cell_key(r) -> tuple:
    return (r["cenario"], r["densidade"], r["tokens_target"], r["qmode"])


def complete(rs: list[dict]) -> bool:
    c = Counter(r["p"] for r in rs)
    return len(c) == 5 and len(set(c.values())) == 1 and min(c.values()) >= 8


def tex(name: str, lines: list[str]) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / name).write_text("\n".join(lines) + "\n")


def kn(rs, f=ok) -> str:
    return f"{sum(map(f, rs))}/{len(rs)}" if rs else "--"


def ci(rs) -> str:
    a, b = wilson(sum(map(ok, rs)), len(rs))
    return f"{100 * a:.1f}--{100 * b:.1f}\\%"


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def matrix(rs, f=ok):
    seeds = sorted({r["seed"] for r in rs})
    return seeds, [[int(f(next(r for r in rs if r["seed"] == s and r["p"] == p))) for p in POSITIONS] for s in seeds]


def main() -> None:
    rows = load(RES / "piloto_local.jsonl")
    api = [r for r in rows if r["engine"] == "api"]
    loc_all = [r for r in rows if r["engine"] == "ollama"]
    num: dict[str, str] = {}

    # Second local model, pre-specified in PREREG_qwen38.md (amendment 1: positions 5% and 95% only).
    # Read only when the primary comparison is complete (20 cases, question at the start).
    qpath = RES / "qwen38_explicita.jsonl"
    qraw = [json.loads(x) for x in qpath.read_text().splitlines() if x.strip()] if qpath.exists() else []
    for r in qraw:
        assert r["model"] == Q38 and r["densidade"] == "explicita" and r["params"].get("truncate") is False
    q_flag = [r for r in qraw if r["truncation_suspect"]]
    q_ok = [r for r in qraw if not r["truncation_suspect"]]

    def edge_pairs(qmode):
        """Cases with both edge positions for one question placement: {seed: {0.05: row, 0.95: row}}."""
        d = defaultdict(dict)
        for r in q_ok:
            if r["qmode"] == qmode and r["p"] in (0.05, 0.95):
                d[r["seed"]][r["p"]] = r
        return {s_: v for s_, v in d.items() if len(v) == 2}
    q_start, q_end = edge_pairs("inicio"), edge_pairs("fim")
    q_ready = len(q_start) == 20
    num["qeCallsDone"] = str(len(qraw))
    if not q_ready:
        print(f"second-model run: primary comparison has {len(q_start)} of 20 cases; not read")

    # ================= commercial models =================
    assert {cell_key(r) for r in api} <= set(API_COLS)
    by = defaultdict(list)
    for r in api:
        by[(r["model"], cell_key(r))].append(r)
    for k, planned in PLANNED.items():
        assert 0 < len(by[k]) < planned, (k, len(by[k]))
    seeds_of = lambda rs: {(r["cenario"], r["seed"]) for r in rs}
    L = [r"\begin{tabular}{@{}l" + "c" * len(API_COLS) + r"ccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Glaucoma drops, dispersed} & \multicolumn{3}{c}{Cataract checklist} & & & Output \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & 32K, end & 32K, start & 128K, end & standard, end & dense, end & dense, start & Total & Seeds & tokens \\",
         r"\midrule"]
    for m in API_ORDER:
        rs = [r for r in api if r["model"] == m]
        cells = [kn(by.get((m, c), [])) + (r"$^\dagger$" if (m, c) in PLANNED else "") for c in API_COLS]
        L.append(f"{MODEL[m]} & " + " & ".join(cells) + f" & {kn(rs)} & {len(seeds_of(rs))} & "
                 f"{round(statistics.median(r['output_tokens'] for r in rs))} \\\\")
    L += [r"\midrule", "All models & " + " & ".join(kn([r for r in api if cell_key(r) == c]) for c in API_COLS)
          + f" & {kn(api)} & & \\\\", r"\bottomrule", r"\end{tabular}"]
    tex("tab_api.tex", L)

    n_api, e_api = len(api), sum(not ok(r) for r in api)
    units = defaultdict(list)
    for r in api:
        units[(r["model"], r["cenario"], r["seed"])].append(r)
    bad_units = sum(any(not ok(r) for r in v) for v in units.values())
    per_model = [cp_upper(sum(not ok(r) for r in api if r["model"] == m), sum(r["model"] == m for r in api)) for m in API_ORDER]
    spread = defaultdict(list)
    for r in api:
        spread[(r["model"], r["cenario"], r["case_id"])].append(r["prompt_tokens"])
    pos = Counter(r["p"] for r in api)
    long_api = [r for r in api if r["tokens_target"] == 128000]
    cat_api = [r for r in api if r["cenario"] == "catarata"]
    gpt = [r for r in api if r["model"].startswith("gpt")]
    son = [r for r in api if r["model"] == "claude-sonnet-5" and r["cenario"] == "colirio"]
    son_nr = [r for r in son if r["output_tokens"] <= 30]
    fab = [r for r in api if r["model"] == "claude-fable-5-2" and r["cenario"] == "colirio"]
    # remarks that E1 says "start", not "switch", so the previous drop may have continued (pattern checked by reading every hit)
    amb = re.compile(r"(not (explicitly )?[\"'“]?switch|rather than (a )?[\"'“]?(switch|replac)|\(added\)|\badded\b|\baddition\b"
                     r"|arguabl|alongside|not explicitly stop|in addition|on top of|did not say to stop|without (explicitly )?stopping)", re.I)
    num.update(
        apiCalls=str(n_api), apiErrors=str(e_api), apiCorrect=str(n_api - e_api), apiPct=f"{100 * (n_api - e_api) / n_api:.1f}",
        apiLenient=str(sum(map(ok_lenient, api))),
        apiUpper=f"{100 * cp_upper(e_api, n_api):.1f}", apiUpperMin=f"{100 * min(per_model):.1f}", apiUpperMax=f"{100 * max(per_model):.1f}",
        apiUnits=str(len(units)), apiBadUnits=str(bad_units), apiUnitUpper=f"{100 * cp_upper(bad_units, len(units)):.1f}",
        apiCost=f"{sum(r['cost_usd'] for r in api):.2f}", apiPosMin=str(min(pos.values())), apiPosMax=str(max(pos.values())),
        apiEndCalls=str(sum(r["qmode"] == "fim" for r in api)), apiStartCalls=str(sum(r["qmode"] == "inicio" for r in api)),
        apiLongCalls=str(len(long_api)), apiLongCorrect=str(sum(map(ok, long_api))),
        apiLongTokMin=f"{min(r['prompt_tokens'] for r in long_api):,}", apiLongTokMax=f"{max(r['prompt_tokens'] for r in long_api):,}",
        apiCatCalls=str(len(cat_api)), apiCatErrors=str(sum(not ok(r) for r in cat_api)),
        apiTokSpread=str(max(max(v) - min(v) for v in spread.values())),
        gptOutMin=str(min(r["output_tokens"] for r in gpt)), gptOutMax=str(max(r["output_tokens"] for r in gpt)), gptCalls=str(len(gpt)),
        sonnetCalls=str(len(son)), sonnetNoReason=str(len(son_nr)), sonnetNoReasonErr=str(sum(not ok(r) for r in son_nr)),
        sonnetReasonErr=str(sum(not ok(r) for r in son if r["output_tokens"] > 30)),
        claudeOutMin=str(min(round(statistics.median(r["output_tokens"] for r in api if r["model"] == m)) for m in API_ORDER if m.startswith("claude"))),
        claudeOutMax=str(max(round(statistics.median(r["output_tokens"] for r in api if r["model"] == m)) for m in API_ORDER if m.startswith("claude"))),
        fableCalls=str(len(fab)), fableAmbig=str(sum(bool(amb.search(r["text"])) for r in fab)),
        fableExtraText=str(sum(not r["text"].strip().startswith("{") for r in fab)),
    )
    L = [r"\begin{tabular}{@{}lllllll@{}}", r"\toprule",
         r"Model & Condition & Seed & Position & Correct & Answered & Classified as \\", r"\midrule"]
    for r in api:
        if not ok(r):
            L.append(f"{MODEL[r['model']]} & {COND[(r['cenario'], r['densidade'])]}, {r['tokens_target'] // 1000}K, {QM[r['qmode']]} & "
                     f"{r['seed']} & {int(r['p'] * 100)}\\% & {r['answer']} & {r['got']} & {ERR.get(r['category'], r['category'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_api_errors.tex", L)

    L = [r"\begin{tabular}{@{}llrrrrrl@{}}", r"\toprule",
         r"Model & Condition & Calls & Planned & Prompt tokens & Output tokens & Cost (USD) & Model id returned \\", r"\midrule"]
    for m in API_ORDER:
        for c in API_COLS:
            rs = by.get((m, c))
            if not rs:
                continue
            L.append(f"{MODEL[m]} & {COND[c[:2]]}, {c[2] // 1000}K, {QM[c[3]]} & {len(rs)} & {PLANNED.get((m, c), len(rs))} & "
                     f"{round(sum(r['prompt_tokens'] for r in rs) / len(rs)):,} & {round(statistics.median(r['output_tokens'] for r in rs))} & "
                     f"{sum(r['cost_usd'] for r in rs):.2f} & \\texttt{{{', '.join(sorted({r['model_returned'] for r in rs}))}}} \\\\")
    L += [r"\midrule", f"Total & & {len(api)} & & & & {sum(r['cost_usd'] for r in api):.2f} & \\\\",
          r"\bottomrule", r"\end{tabular}"]
    tex("tab_cost.tex", L)
    hk = [r for r in api if r["model"] == "claude-haiku-5-5"]
    num.update(haikuShortRate=f"{1e6 * sum(r['cost_usd'] for r in hk if r['tokens_target'] == 32000) / sum(r['prompt_tokens'] for r in hk if r['tokens_target'] == 32000):.2f}",
               haikuLongRate=f"{1e6 * sum(r['cost_usd'] for r in hk if r['tokens_target'] == 128000) / sum(r['prompt_tokens'] for r in hk if r['tokens_target'] == 128000):.2f}")

    def mean_tok(pred):
        v = [r["prompt_tokens"] for r in rows if pred(r)]
        return f"{round(sum(v) / len(v), -2):,.0f}" if v else "n/a"
    g32 = lambda r: r["cenario"] == "colirio" and r["tokens_target"] == 32000
    g128 = lambda r: r["cenario"] == "colirio" and r["tokens_target"] == 128000
    num.update(tokClaudeA=mean_tok(lambda r: g32(r) and r["model"].startswith("claude")),
               tokGptA=mean_tok(lambda r: g32(r) and r["model"].startswith("gpt")),
               tokClaudeC=mean_tok(lambda r: g128(r) and r["model"].startswith("claude")),
               tokMin=f"{min(r['prompt_tokens'] for r in rows) / 1000:.0f}", tokMax=f"{max(r['prompt_tokens'] for r in rows) / 1000:.0f}")

    # ================= local models =================
    lb_all = defaultdict(list)
    for r in loc_all:
        lb_all[(r["model"],) + cell_key(r)].append(r)
    lb = {k: v for k, v in lb_all.items() if complete(v)}
    stopped = {k: v for k, v in lb_all.items() if not complete(v)}
    order = sorted(lb, key=lambda k: (list(MODEL).index(k[0]), list(COND).index(k[1:3]), k[3], k[4]))
    q_tok = lambda tok: [r["prompt_tokens"] for k, v in lb.items() if k[1:3] == ("colirio", "baixa") and k[3] == tok for r in v]
    num.update(tokQwenA=f"{round(sum(q_tok(32000)) / len(q_tok(32000)), -2):,.0f}", tokQwenC=f"{round(sum(q_tok(128000)) / len(q_tok(128000)), -2):,.0f}")
    cat_cells = defaultdict(set)
    for r in api:
        if r["cenario"] == "catarata":
            cat_cells[(r["model"], r["densidade"], r["qmode"])].add(r["seed"])
    num["catTwoSeedModels"] = str(sum(max(len(v) for k, v in cat_cells.items() if k[0] == m) == 2 for m in API_ORDER))
    num.update(apiCatStdCalls=str(sum(r["cenario"] == "catarata" and r["densidade"] == "alta" for r in api)),
               apiCatDenseCalls=str(sum(r["cenario"] == "catarata" and r["densidade"] == "d50" for r in api)))
    L = [r"\begin{tabular}{@{}lllccccclll@{}}", r"\toprule",
         r" & & & \multicolumn{5}{c}{Position of the decisive block} & & & \\", r"\cmidrule(lr){4-8}",
         r"Model & Condition & Length, question & 5\% & 25\% & 50\% & 75\% & 95\% & Total (95\% CI) & Lenient & $p_Q$ \\", r"\midrule"]
    qp = {}
    for k in order:
        rs = lb[k]
        _, mat = matrix(rs)
        errs = sum(not ok(r) for r in rs)
        qp[k] = cochran_q(mat) if errs >= 2 else None
        L.append(f"{MODEL[k[0]]} & {COND[k[1:3]]} & {k[3] // 1000}K, {QM[k[4]]} & "
                 + " & ".join(kn([r for r in rs if r["p"] == p]) for p in POSITIONS)
                 + f" & {kn(rs)} ({ci(rs)}) & {kn(rs, ok_lenient) if k[1:3] == ('colirio', 'alta') else '--'} & "
                 + ("--" if qp[k] is None else "$<$0.001" if qp[k] < 0.001 else f"{qp[k]:.2f}") + r" \\")
    if q_ready:
        for q, pairs in (("inicio", q_start), ("fim", q_end)):
            if not pairs:
                continue
            n = len(pairs)
            rs2 = [r for v in pairs.values() for r in v.values()]
            L.append(f"{MODEL[Q38]} & G-explicit & 32K, {QM[q]} & {sum(ok(v[0.05]) for v in pairs.values())}/{n} & -- & -- & -- & "
                     f"{sum(ok(v[0.95]) for v in pairs.values())}/{n} & {kn(rs2)} ({ci(rs2)}) & -- & -- \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_local.tex", L)

    get = lambda model, scen, dens, tok, q: lb.get((model, scen, dens, tok, q), [])

    def paired(a_rows, b_rows, f=ok):
        """a correct & b wrong, a wrong & b correct, exact McNemar p; and the same at case level (sign test)."""
        bm = {(r["seed"], r["p"]): f(r) for r in b_rows}
        pairs = [(ok(r), bm[(r["seed"], r["p"])]) for r in a_rows if (r["seed"], r["p"]) in bm]
        b, c = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
        ca, cb = Counter(), Counter()
        for r in a_rows:
            ca[r["seed"]] += ok(r)
        for r in b_rows:
            cb[r["seed"]] += f(r)
        worse, better = sum(cb[s] < ca[s] for s in ca), sum(cb[s] > ca[s] for s in ca)
        return b, c, binom_two_sided(b, c), worse, better, binom_two_sided(worse, better), len(ca)

    iso = [r for k, v in lb.items() if k[1:3] == ("colirio", "baixa") for r in v]
    iso36 = [r for r in iso if r["model"] == Q36]
    iso38 = [r for r in iso if r["model"] == Q38]
    num.update(isoCalls=str(len(iso)), isoCorrect=str(sum(map(ok, iso))), isoTokMax=f"{max(r['prompt_tokens'] for r in iso):,}",
               isoACalls=str(len(iso36)), isoACorrect=str(sum(map(ok, iso36))), isoBCalls=str(len(iso38)), isoBCorrect=str(sum(map(ok, iso38))))
    for tag, a_rows, b_rows, f in (
        ("DensEnd", get(Q36, "colirio", "baixa", 32000, "fim"), get(Q36, "colirio", "alta", 32000, "fim"), ok),
        ("DensStart", get(Q36, "colirio", "baixa", 32000, "inicio"), get(Q36, "colirio", "alta", 32000, "inicio"), ok),
        ("DensEndLen", get(Q36, "colirio", "baixa", 32000, "fim"), get(Q36, "colirio", "alta", 32000, "fim"), ok_lenient),
        ("DensStartLen", get(Q36, "colirio", "baixa", 32000, "inicio"), get(Q36, "colirio", "alta", 32000, "inicio"), ok_lenient),
        ("ExplEnd", get(Q36, "colirio", "baixa", 32000, "fim"), get(Q36, "colirio", "explicita", 32000, "fim"), ok),
        ("ExplStart", get(Q36, "colirio", "baixa", 32000, "inicio"), get(Q36, "colirio", "explicita", 32000, "inicio"), ok),
        ("EndStart", get(Q36, "colirio", "alta", 32000, "inicio"), get(Q36, "colirio", "alta", 32000, "fim"), ok),
    ):
        if not a_rows or not b_rows:
            for x in ("b", "c", "p", "worse", "better", "ps", "cases"):
                num[f"{x}{tag}"] = "n/a"
            continue
        b, c, p, worse, better, ps, n = paired(a_rows, b_rows, f)
        num.update({f"b{tag}": str(b), f"c{tag}": str(c), f"p{tag}": fmt_p(p), f"worse{tag}": str(worse),
                    f"better{tag}": str(better), f"ps{tag}": fmt_p(ps), f"cases{tag}": str(n)})
    for tag, k in {"DispEnd": (Q36, "colirio", "alta", 32000, "fim"), "DispStart": (Q36, "colirio", "alta", 32000, "inicio"),
                   "ExplEnd": (Q36, "colirio", "explicita", 32000, "fim"), "ExplStart": (Q36, "colirio", "explicita", 32000, "inicio"),
                   "CatStd": (Q36, "catarata", "alta", 32000, "fim")}.items():
        rs = lb.get(k, [])
        num[f"k{tag}"], num[f"n{tag}"] = str(sum(map(ok, rs))), str(len(rs))
        num[f"pct{tag}"] = f"{100 * sum(map(ok, rs)) / len(rs):.0f}" if rs else "n/a"
        num[f"len{tag}"] = str(sum(map(ok_lenient, rs)))
        num[f"pq{tag}"] = "n/a" if qp.get(k) is None else "<0.001" if qp[k] < 0.001 else f"={qp[k]:.2f}"
        num[f"pos{tag}"] = ", ".join(str(sum(ok(r) for r in rs if r["p"] == p)) for p in POSITIONS[:4]) + f" and {sum(ok(r) for r in rs if r['p'] == 0.95)}" if rs else "n/a"

    pcts = [int(num[f"pct{t}"]) for t in ("DispEnd", "DispStart", "ExplEnd", "ExplStart") if num[f"pct{t}"] != "n/a"]
    num.update(pctLocalMin=str(min(pcts)), pctLocalMax=str(max(pcts)))

    if q_ready:
        def edge_stats(pairs):
            better = sum(ok(v[0.95]) and not ok(v[0.05]) for v in pairs.values())
            worse = sum(ok(v[0.05]) and not ok(v[0.95]) for v in pairs.values())
            return better, worse, binom_two_sided(better, worse)
        b1, w1, p1 = edge_stats(q_start)
        srows = [r for v in q_start.values() for r in v.values()]
        ec_s = Counter(r["category"] for r in srows if not ok(r))
        later = lambda ec: ec["after_date"] + ec["disp_after_date"]
        num.update(qePrimBetter=str(b1), qePrimWorse=str(w1), qePrimP=fmt_p(p1), qePrimCases=str(len(q_start)),
                   qeLow=str(sum(ok(v[0.05]) for v in q_start.values())), qeHigh=str(sum(ok(v[0.95]) for v in q_start.values())),
                   qeStartErr=str(sum(ec_s.values())), qeStartLater=str(later(ec_s)), qeStartPrev=str(ec_s["previous_right"]),
                   qeStartLowErr=str(sum(not ok(v[0.05]) for v in q_start.values())),
                   qeStartLowLater=str(sum(v[0.05]["category"] in ("after_date", "disp_after_date") for v in q_start.values())),
                   qeFlagged=str(len(q_flag)),
                   qeNotAnalysed=str(sum(1 for r in qraw if r["p"] not in (0.05, 0.95))),
                   qeEndCases=str(len(q_end)), qeEndCalls=str(2 * len(q_end)))
        if q_end:
            b2, w2, p2 = edge_stats(q_end)
            erows = [r for v in q_end.values() for r in v.values()]
            ec_e = Counter(r["category"] for r in erows if not ok(r))
            num.update(qeEndBetter=str(b2), qeEndWorse=str(w2), qeEndP=fmt_p(p2),
                       qeEndLow=str(sum(ok(v[0.05]) for v in q_end.values())), qeEndHigh=str(sum(ok(v[0.95]) for v in q_end.values())),
                       qeEndErr=str(sum(ec_e.values())), qeEndLater=str(later(ec_e)), qeEndPrev=str(ec_e["previous_right"]))
        if not q_end:
            num.update({k: "n/a" for k in ("qeEndBetter", "qeEndWorse", "qeEndP", "qeEndLow", "qeEndHigh", "qeEndErr", "qeEndLater", "qeEndPrev")})
        num["qeLatErr"] = str(sum(r["category"] in ("wrong_eye", "disp_wrong_eye") for v in list(q_start.values()) + list(q_end.values()) for r in v.values()))

    # ---- error types (glaucoma), and the look-alike pair
    L = [r"\begin{tabular}{@{}lllr@{}}", r"\toprule", r"Model & Condition & Wrong answer classified as & Errors / calls \\", r"\midrule"]
    for k in order:
        if k[1] != "colirio":
            continue
        for cat, n in Counter(r["category"] for r in lb[k] if not ok(r)).most_common():
            L.append(f"{MODEL[k[0]]} & {COND[k[1:3]]}, {k[3] // 1000}K, {QM[k[4]]} & {ERR.get(cat, cat)} & {n}/{len(lb[k])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_local_errors.tex", L)

    disp = get(Q36, "colirio", "alta", 32000, "fim") + get(Q36, "colirio", "alta", 32000, "inicio")
    derr = [r for r in disp if not ok(r)]
    from cpbench.medico import make_case, render
    pair_seeds = {s for s in {r["seed"] for r in disp}
                  if {make_case(s, 32000).drugs["correct"], make_case(s, 32000).drugs["after_date"]} == {"brinzolamide", "brimonidine"}}
    in_pair = [r for r in disp if r["seed"] in pair_seeds]
    out_pair = [r for r in disp if r["seed"] not in pair_seeds]
    num.update(
        dispErrors=str(len(derr)), dispCalls=str(len(disp)),
        dispLatErrors=str(sum(r["category"] in {"wrong_eye", "disp_wrong_eye"} for r in derr)),
        dispNotStarted=str(sum(r["category"] in {"not_started", "disp_not_started"} for r in derr)),
        dispAfter=str(sum(r["category"] == "after_date" for r in derr)),
        dispPrevious=str(sum(r["category"] == "previous_right" for r in derr)),
        dispOtherRight=str(sum(r["category"] in {"superseded", "disp_after_date", "disp_right_mixed"} for r in derr)),
        pairSeeds=str(len(pair_seeds)), pairCalls=str(len(in_pair)), pairAfter=str(sum(r["category"] == "after_date" for r in in_pair)),
        restCalls=str(len(out_pair)), restAfter=str(sum(r["category"] == "after_date" for r in out_pair)),
        restCorrect=str(sum(map(ok, out_pair))),
        isoPairErrors=str(sum(not ok(r) and r["seed"] in pair_seeds for r in iso)), isoErrors=str(sum(not ok(r) for r in iso)),
    )

    expl = get(Q36, "colirio", "explicita", 32000, "fim") + get(Q36, "colirio", "explicita", 32000, "inicio")
    if expl:
        dm = {(r["seed"], r["p"], r["qmode"]): ok(r) for r in disp}
        ee = Counter(r["category"] for r in expl if not ok(r))
        num.update(explCalls=str(len(expl)), explErrors=str(sum(ee.values())), explPrev=str(ee["previous_right"]), explAfter=str(ee["after_date"]),
                   explOtherRight=str(ee["superseded"] + ee["disp_after_date"] + ee["disp_right_mixed"]),
                   explRest=str(sum(ee.values()) - ee["previous_right"] - ee["after_date"] - ee["superseded"] - ee["disp_after_date"] - ee["disp_right_mixed"]),
                   explFlips=str(sum(ok(r) != dm[(r["seed"], r["p"], r["qmode"])] for r in expl)),
                   explFixed=str(sum(ok(r) and not dm[(r["seed"], r["p"], r["qmode"])] for r in expl)),
                   explBroken=str(sum((not ok(r)) and dm[(r["seed"], r["p"], r["qmode"])] for r in expl)))

    rpath = RES / "replicacao_explicita.jsonl"
    rrows = [json.loads(x) for x in rpath.read_text().splitlines()] if rpath.exists() else []
    def edge_cell(pairs) -> str:
        """Cases right at 95% and wrong at 5%, cases with the reverse, exact sign-test p."""
        better = sum(a95 and not a05 for a05, a95 in pairs)
        worse = sum(a05 and not a95 for a05, a95 in pairs)
        pv = binom_two_sided(better, worse)
        return f"{better} / {worse} ({'$<$0.001' if pv < 0.001 else f'{pv:.3f}'})"

    L = [r"\begin{tabular}{@{}lllccccclll@{}}", r"\toprule",
         r" & & & \multicolumn{5}{c}{Position of the decisive block} & & & 95\% against 5\% \\", r"\cmidrule(lr){4-8}",
         r"Model & Seeds & Question & 5\% & 25\% & 50\% & 75\% & 95\% & Total & $p_Q$ & within case ($p$) \\", r"\midrule"]
    for q in ("inicio", "fim"):
        first = get(Q36, "colirio", "explicita", 32000, q)
        new = [r for r in rrows if r["qmode"] == q]
        tag = "Start" if q == "inicio" else "End"
        for label, rs, key in (("1--10 (first run)", first, "First"), ("11--20 (replication)", new, "Repl"), ("1--20", first + new, "All")):
            if not rs or not complete(rs) or (key != "First" and not complete(new)):
                num[f"k{key}{tag}"] = num[f"n{key}{tag}"] = num[f"pq{key}{tag}"] = num[f"pos{key}{tag}"] = "n/a"
                continue
            _, mat = matrix(rs)
            pq = cochran_q(mat)
            pqs = "<0.001" if pq < 0.001 else f"={pq:.2f}"
            bc = defaultdict(dict)
            for r in rs:
                bc[r["seed"]][r["p"]] = ok(r)
            L.append(f"{MODEL[Q36]} & {label} & {QM[q]} & " + " & ".join(kn([r for r in rs if r["p"] == p]) for p in POSITIONS)
                     + f" & {kn(rs)} & {'$<$0.001' if pq < 0.001 else f'{pq:.2f}'} & {edge_cell([(d[0.05], d[0.95]) for d in bc.values()])} \\\\")
            num[f"k{key}{tag}"], num[f"n{key}{tag}"], num[f"pq{key}{tag}"] = str(sum(map(ok, rs))), str(len(rs)), pqs
            num[f"pos{key}{tag}"] = ", ".join(str(sum(ok(r) for r in rs if r["p"] == p)) for p in POSITIONS[:4]) + f" and {sum(ok(r) for r in rs if r['p'] == 0.95)}"
    if q_ready:
        L.append(r"\midrule")
        for q, pairs in (("inicio", q_start), ("fim", q_end)):
            if not pairs:
                continue
            n = len(pairs)
            lo, hi = sum(ok(v[0.05]) for v in pairs.values()), sum(ok(v[0.95]) for v in pairs.values())
            seeds = sorted(pairs)
            label = f"{seeds[0]}--{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1)) else f"{n} cases"
            L.append(f"{MODEL[Q38]} & {label} & {QM[q]} & {lo}/{n} & -- & -- & -- & {hi}/{n} & {lo + hi}/{2 * n} & -- & "
                     + edge_cell([(ok(v[0.05]), ok(v[0.95])) for v in pairs.values()]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_repl.tex", L)
    num["replCalls"] = str(len(rrows))
    if rrows and complete([r for r in rrows if r["qmode"] == "inicio"]) and complete([r for r in rrows if r["qmode"] == "fim"]):
        first_all = get(Q36, "colirio", "explicita", 32000, "inicio") + get(Q36, "colirio", "explicita", 32000, "fim")
        for key, rs in (("Repl", rrows), ("All", rrows + first_all)):
            bycase = defaultdict(dict)
            for r in rs:
                if r["qmode"] == "inicio":
                    bycase[r["seed"]][r["p"]] = ok(r)
            better = sum(d[0.95] and not d[0.05] for d in bycase.values())
            worse = sum(d[0.05] and not d[0.95] for d in bycase.values())
            num.update({f"edge{key}Better": str(better), f"edge{key}Worse": str(worse), f"edge{key}P": fmt_p(binom_two_sided(better, worse)),
                        f"edge{key}Cases": str(len(bycase))})
        for tag, q in (("Start", "inicio"), ("End", "fim")):
            ec = Counter(r["category"] for r in rrows + first_all if r["qmode"] == q and not ok(r))
            later = ec["after_date"] + ec["disp_after_date"]
            num.update({f"all{tag}Err": str(sum(ec.values())), f"all{tag}Later": str(later), f"all{tag}Prev": str(ec["previous_right"]),
                        f"all{tag}Rest": str(sum(ec.values()) - later - ec["previous_right"])})
        num["replFlagged"] = str(sum(r["truncation_suspect"] for r in rrows))
        # wrong answers by kind, twenty seeds; "later" = a drop started only after the question date
        from cpbench.medico import _assign_times, _choose_k, _layout
        from datetime import datetime, timedelta

        def started_again_later(r) -> bool:
            case = make_case(r["seed"], 32000, "explicita")
            seq = _layout(case, _choose_k(case, r["p"]))
            _assign_times(seq)
            e4 = next(m for m in seq if m.get("role") == "after_date")
            cutoff = datetime(e4["t"].year, e4["t"].month, e4["t"].day)
            return any(m.get("kind") == "med" and m["spk"] == "Patient" and m["event"]["eye"] == "right"
                       and m["event"]["status"] == "started" and m["event"]["drug"] in (r["got"] or "") and m["t"] >= cutoff for m in seq)
        ws = [r for r in rrows + first_all if r["qmode"] == "inicio" and not ok(r)]
        we = [r for r in rrows + first_all if r["qmode"] == "fim" and not ok(r)]
        ws5 = [r for r in ws if r["p"] == 0.05]
        later = lambda r: r["category"] in ("after_date", "disp_after_date")
        num.update(startBlockLater=str(sum(r["category"] == "after_date" for r in ws)), startDispLater=str(sum(r["category"] == "disp_after_date" for r in ws)),
                   startFiveErr=str(len(ws5)), startFiveLater=str(sum(map(later, ws5))),
                   prevAgainLater=str(sum(started_again_later(r) for r in we if r["category"] == "previous_right")))
        st = [r for r in rrows + first_all if r["qmode"] == "inicio"]
        num.update(edgeFirstLow=str(sum(ok(r) for r in st if r["p"] == 0.05)), edgeFirstHigh=str(sum(ok(r) for r in st if r["p"] == 0.95)))

    # ---- repeated failures of the same case-and-position cell under both question placements
    e_end = {(r["seed"], r["p"]) for r in get(Q36, "colirio", "alta", 32000, "fim") if not ok(r)}
    e_start = {(r["seed"], r["p"]) for r in get(Q36, "colirio", "alta", 32000, "inicio") if not ok(r)}
    both = len(e_end & e_start)
    rng, sims = random.Random(0), []
    seeds = sorted({r["seed"] for r in disp})
    for _ in range(20000):
        perm = {s: dict(zip(POSITIONS, rng.sample(POSITIONS, 5))) for s in seeds}
        sims.append(len({(s, perm[s][p]) for s, p in e_end} & e_start))
    num.update(repBoth=str(both), repExpected=f"{sum(sims) / len(sims):.1f}", repP=fmt_p((sum(x >= both for x in sims) + 1) / (len(sims) + 1)),
               errEnd=str(len(e_end)), errStart=str(len(e_start)))
    mid = [r for r in disp if r["p"] == 0.50]
    edge = [r for r in disp if r["p"] in (0.05, 0.95)]
    num.update(midK=str(sum(map(ok, mid))), midN=str(len(mid)), edgeK=str(sum(map(ok, edge))), edgeN=str(len(edge)))

    # ---- earlier events versus accuracy
    L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{Share of the dispersed medication events placed before the block} \\", r"\cmidrule(l){3-6}",
         r"Model, condition & Question & 0\% & 1--33\% & 34--66\% & 67--100\% \\", r"\midrule"]
    for k in order:
        if k[1:3] not in (("colirio", "alta"), ("colirio", "explicita")):
            continue
        b = defaultdict(list)
        for r in lb[k]:
            f = r["n_disp_antes"] / max(1, r["n_disp_total"])
            b[0 if f == 0 else 1 if f <= 1 / 3 else 2 if f <= 2 / 3 else 3].append(r)
        L.append(f"{MODEL[k[0]]}, {COND[k[1:3]]} & {QM[k[4]]} & " + " & ".join(kn(b[i]) for i in range(4)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_prior_events.tex", L)
    d32 = get(Q36, "colirio", "alta", 32000, "fim")
    num.update(dispTotMin=str(min(r["n_disp_total"] for r in d32)), dispTotMax=str(max(r["n_disp_total"] for r in d32)),
               dispFirstMin=str(min(r["n_disp_antes"] for r in d32 if r["p"] == 0.05)), dispFirstMax=str(max(r["n_disp_antes"] for r in d32 if r["p"] == 0.05)),
               dispLastMin=str(min(r["n_disp_antes"] for r in d32 if r["p"] == 0.95)), dispLastMax=str(max(r["n_disp_antes"] for r in d32 if r["p"] == 0.95)))

    # ---- cataract, local: per checklist item
    labels = ("irregular_astigmatism", "angle_kappa", "macula")

    def member(r, lab):
        try:
            got = json.loads(r["got"]) if r["got"] else None
        except Exception:
            got = None
        return got is not None and ((lab in got) == (lab in r["answer"]))
    L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Model & Condition & Corneal aberrations & Chord mu & Macula & All three \\", r"\midrule"]
    for k in order:
        if k[1] == "catarata":
            L.append(f"{MODEL[k[0]]} & {COND[k[1:3]]}, {k[3] // 1000}K, {QM[k[4]]} & "
                     + " & ".join(f"{sum(member(r, lab) for r in lb[k])}/{len(lb[k])}" for lab in labels) + f" & {kn(lb[k])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_cat_items.tex", L)
    cs = get(Q36, "catarata", "alta", 32000, "fim")
    if cs:
        ce = [r for r in cs if not ok(r)]
        said = lambda lab: sum(lab in (json.loads(r["got"]) if r["got"] else []) for r in cs)
        true = lambda lab: sum(lab in r["answer"] for r in cs)
        num.update(catSaidHoa=str(said(labels[0])), catTrueHoa=str(true(labels[0])), catSaidMu=str(said(labels[1])), catTrueMu=str(true(labels[1])),
                   catSaidMac=str(said(labels[2])), catTrueMac=str(true(labels[2])),
                   catOkHoa=str(sum(member(r, labels[0]) for r in cs)), catOkMu=str(sum(member(r, labels[1]) for r in cs)),
                   catOkMac=str(sum(member(r, labels[2]) for r in cs)))
        num.update(catErr=str(len(ce)), catOtherSet=str(sum(r["category"] == "other_set" for r in ce)),
                   catDesigned=str(sum(r["category"] in {"wrong_eye", "ignored_retraction", "after_date"} for r in ce)),
                   catItemMin=str(min(sum(member(r, lab) for r in cs) for lab in labels)), catItemMax=str(max(sum(member(r, lab) for r in cs) for lab in labels)))

    # ---- short-context control
    cpath = RES / "controle_curto.jsonl"
    ctl = [json.loads(x) for x in cpath.read_text().splitlines()] if cpath.exists() else []
    ctl = [r for r in ctl if not r.get("truncation_suspect")]
    for r in ctl:
        r.setdefault("densidade", "alta")
    cg = defaultdict(list)
    for r in ctl:
        cg[(r["model"], r["cenario"], r["densidade"])].append(r)
    L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Model & Condition & 4K history, block in the middle & 32K history, five positions & Prompt tokens (4K) \\", r"\midrule"]
    for (m, scen, dens), rs in sorted(cg.items(), key=lambda kv: (list(MODEL).index(kv[0][0]), list(COND).index((kv[0][1], kv[0][2])))):
        long_rs = get(m, scen, dens, 32000, "fim")
        if m == Q38:
            if not q_ready:
                continue
            long_rs = [r for v in q_end.values() for r in v.values()]
        L.append(f"{MODEL[m]} & {COND[(scen, dens)]}, question at end & {kn(rs)} & {kn(long_rs)} & "
                 f"{min(r['prompt_tokens'] for r in rs):,}--{max(r['prompt_tokens'] for r in rs):,} \\\\")
        tag = {"colirio": "Glauc", "catarata": "Cat"}[scen] + {"alta": "", "explicita": "Expl"}[dens] + ("B" if m == Q38 else "")
        num[f"ctlK{tag}"], num[f"ctlN{tag}"] = str(sum(map(ok, rs))), str(len(rs))
        num[f"ctlLen{tag}"] = str(sum(ok(r) or r["category"] == "previous_right" for r in rs))
        if scen == "colirio":
            ec = Counter(r["category"] for r in rs if not ok(r))
            num[f"ctlErr{tag}"] = str(sum(ec.values()))
            num[f"ctlPrev{tag}"], num[f"ctlNotStarted{tag}"] = str(ec["previous_right"]), str(ec["not_started"] + ec["disp_not_started"])
            num[f"ctlAfter{tag}"] = str(ec["after_date"])
            num[f"ctlOther{tag}"] = str(sum(ec.values()) - ec["previous_right"] - ec["not_started"] - ec["disp_not_started"] - ec["after_date"])
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_control.tex", L)

    # ---- local runs that were stopped (not analysed)
    parts = []
    for k, rs in sorted(stopped.items(), key=lambda kv: (list(MODEL).index(kv[0][0]), list(COND).index(kv[0][1:3]), kv[0][3])):
        cut = sum(r.get("done_reason") == "length" for r in rs)
        parts.append(f"{MODEL[k[0]]} on {COND[k[1:3]]} at {k[3] // 1000}K with the question at the {QM[k[4]]} "
                     f"({len(rs)} of 50 calls, {sum(map(ok, rs))} correct" + (f", {cut} cut by the output limit" if cut else "") + ")")
    for tag, k in {"stopLong": (Q36, "colirio", "alta", 128000, "fim"), "stopDense": (Q36, "catarata", "d50", 32000, "fim"),
                   "stopQe": (Q38, "colirio", "explicita", 32000, "fim")}.items():
        rs = stopped.get(k)
        num[f"{tag}N"] = str(len(rs)) if rs else "n/a"
        num[f"{tag}K"] = str(sum(map(ok, rs))) if rs else "n/a"
        num[f"{tag}Cut"] = str(sum(r.get("done_reason") == "length" for r in rs)) if rs else "n/a"
    print("stopped or running local cells:", "; ".join(parts) or "none")

    # ---- throughput (local)
    L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"Model & Nominal length & Calls & Prompt tokens & \texttt{num\_ctx} & Prompt processing (tokens/s) \\", r"\midrule"]
    g = defaultdict(list)
    for k, v in lb.items():
        if k[1] == "colirio":
            g[(k[0], k[3])] += v
    g[(Q36, 32000)] += rrows          # the replication (seeds 11 to 20) is kept in its own file
    if q_ready:                       # analysed calls of the pre-specified second-model run
        g[(Q38, 32000)] += [r for pairs in (q_start, q_end) for v in pairs.values() for r in v.values()]
    for (m, t), rs in sorted(g.items(), key=lambda x: (list(MODEL).index(x[0][0]), x[0][1])):
        L.append(f"{MODEL[m]} & {t // 1000}K & {len(rs)} & {round(sum(r['prompt_tokens'] for r in rs) / len(rs)):,} & "
                 f"{rs[0]['params']['num_ctx']:,} & {round(sum(r['prefill_tok_s'] for r in rs) / len(rs)):,} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_throughput.tex", L)
    num["localFlagged"] = str(sum(r["truncation_suspect"] for r in loc_all))

    # ================= truncation =================
    tr = [json.loads(x) for x in (RES / "truncamento.jsonl").read_text().splitlines()]
    L = [r"\begin{tabular}{@{}lrlrrlc@{}}", r"\toprule",
         r"Model & \texttt{num\_ctx} & Position & Tokens expected & Tokens processed & Runtime response & Correct \\", r"\midrule"]
    tg = defaultdict(list)
    for r in tr:
        tg[(list(MODEL).index(r["model"]), r["num_ctx"], r["p"])].append(r)
    for (mi, ctx, p), rs in sorted(tg.items()):
        m = MODEL[list(MODEL)[mi]]
        if rs[0]["http_error"]:
            L.append(f"{m} & {ctx:,} & {int(p * 100)}\\% & -- & -- & HTTP {rs[0]['http_error']}, explicit error & no answer \\\\")
        else:
            proc = sorted({r["prompt_tokens"] for r in rs})
            L.append(f"{m} & {ctx:,} & {int(p * 100)}\\% & {round(sum(r['expected_tokens'] for r in rs) / len(rs)):,} & "
                     + (f"{proc[0]:,}" if len(proc) == 1 else f"{proc[0]:,}--{proc[-1]:,}") + f" & HTTP 200, no warning & {kn(rs)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex("tab_trunc.tex", L)
    small = [r for r in tr if r["model"] == Q36 and r["num_ctx"] < 30000]
    num.update(truncTokMax=f"{max(r['prompt_tokens'] for r in small):,}", truncCtx=f"{small[0]['num_ctx']:,}",
               truncExpected=f"{round(sum(r['expected_tokens'] for r in small) / len(small), -2):,.0f}",
               truncEarly=kn([r for r in small if r["p"] == 0.05]), truncMid=kn([r for r in small if r["p"] == 0.50]),
               truncLate=kn([r for r in small if r["p"] == 0.95]))
    opts = {r["setting"]: r for r in map(json.loads, (RES / "truncamento_opcoes.jsonl").read_text().splitlines())}
    raw = int(re.search(r"request \((\d+) tokens\)", opts["truncate=false"]["error"]).group(1))
    assert opts["default"]["http"] == 200 and opts["truncate=false"]["http"] == 400
    num.update(optTokens=f"{raw:,}", optTokensRaw=str(raw), optCtx=f"{opts['default']['num_ctx']:,}",
               optProcessed=f"{opts['default']['prompt_eval_count']:,}")

    # ================= properties of the generated text =================
    from cpbench.medico import ANCHOR

    def span(tok, dens, n=10):
        d = [(date.fromisoformat(render(make_case(s, tok, dens), 0.5, "fim")["question_day"]) - ANCHOR.date()).days for s in range(1, n + 1)]
        return str(min(d)) if min(d) == max(d) else f"{min(d)} to {max(d)}"
    num.update(spanA=span(32000, "alta"), spanB=span(64000, "baixa"), spanC=span(128000, "alta"), spanS=span(4000, "alta", 20))
    from cpbench import catarata
    std = [catarata.render(catarata.make_case(s, 32000), 0.5, "fim")["n_disp_total"] for s in range(1, 11)]
    dense = [catarata.render(catarata.make_case(s, 32000, 0.5), 0.5, "fim")["n_disp_total"] for s in range(3, 11)]
    starts = [2 + sum(e["eye"] == "right" and e["status"] == "started" for e in make_case(s, 32000, "alta").med.values()) for s in range(1, 11)]
    num.update(catRepMin=str(min(std)), catRepMax=str(max(std)), catDenseMin=str(min(dense)), catDenseMax=str(max(dense)),
               rightStartsMin=str(min(starts)), rightStartsMax=str(max(starts)))
    msgs = [ln[19:] for ln in render(make_case(1, 32000), 0.5, "fim")["prompt"].splitlines() if ln.startswith("[")]
    num.update(fillMsgs=str(len(msgs)), fillDistinct=str(len(set(msgs))), fillTop=str(Counter(msgs).most_common(1)[0][1]))
    num["dispTotLong"] = str(len(make_case(1, 128000, "alta").med))

    num.update(examples())
    macro = lambda k: "".join(c for c in k if c.isalpha())
    names = [macro(k) for k in num]
    assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1]
    tex("numbers.tex", [f"\\newcommand{{\\{macro(k)}}}{{{v}}}" for k, v in sorted(num.items())])
    figures(lb)
    if q_ready:
        two = {MODEL[Q36]: {q: get(Q36, "colirio", "explicita", 32000, q) + [r for r in rrows if r["qmode"] == q] for q in ("inicio", "fim")},
               MODEL[Q38]: {"inicio": [r for v in q_start.values() for r in v.values()], "fim": [r for v in q_end.values() for r in v.values()]}}
        figure_two_models(two)
    print(f"{len(num)} macros; tables and figures written")


def examples() -> dict:
    """Verbatim excerpts of the decisive blocks and the full question texts (appendix)."""
    import textwrap
    from cpbench import catarata, medico

    def wrap(lines):
        out = []
        for ln in lines:
            out += textwrap.wrap(ln, 96, subsequent_indent="    ") or [""]
        return [r"\begin{verbatim}"] + out + [r"\end{verbatim}"]

    v = medico.render(medico.make_case(1, 32000, "alta"), 0.5, "fim")
    L = v["prompt"].splitlines()
    i = next(i for i, ln in enumerate(L) if v["answer"] in ln)
    j = max(k for k, ln in enumerate(L) if v["drugs"]["after_date"] in ln)
    tex("ex_glaucoma.tex", wrap(L[i - 2:j + 2]))
    tex("ex_glaucoma_q.tex", wrap([medico.QUESTION.format(day=v["question_day"])]))
    x = medico.render(medico.make_case(1, 32000, "explicita"), 0.5, "fim")
    Lx = x["prompt"].splitlines()
    i = next(i for i, ln in enumerate(Lx) if x["answer"] in ln)
    tex("ex_glaucoma_explicit.tex", wrap(Lx[i:i + 2] + ["", "Question: " + medico.RULE + medico.QUESTION.format(day=x["question_day"])]))
    w = catarata.render(catarata.make_case(3, 32000), 0.5, "fim")
    L = w["prompt"].splitlines()
    i = next(i for i, ln in enumerate(L) if "report, OD" in ln and "2026-06-03" in ln)
    j = next(k for k, ln in enumerate(L) if "Please disregard the" in ln and " from 2026-" in ln)
    tex("ex_cataract.tex", wrap([ln.replace("µ", "u") for ln in L[i - 1:j + 5]]))
    tex("ex_cataract_q.tex", wrap([catarata.QUESTION.format(day=w["question_day"]).replace("µ", "u")]))
    shown = "\n".join(L[i - 1:j + 5])
    od = re.search(r"Optical biometry report, OD: chord mu [\d.]+ mm; axial length ([\d.]+) mm", shown).group(1)
    os_ = re.search(r"Optical biometry report, OS: chord mu [\d.]+ mm; axial length ([\d.]+) mm", shown).group(1)
    return {"exAxialOD": od, "exAxialOS": os_}


def figure_two_models(two: dict) -> None:
    """Both local models on G-explicit at 32K: accuracy by position, question at the start and at the end."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    for ax, (name, arms) in zip(axes, two.items()):
        for i, (q, ls, col, mk, lab) in enumerate((("inicio", "-", "#111111", "o", "question at the start"),
                                                   ("fim", "--", "#8a8a8a", "s", "question at the end"))):
            rs = arms[q]
            xs, ys, lo, hi = [], [], [], []
            for p in POSITIONS:
                v = [r for r in rs if r["p"] == p]
                if not v:
                    continue
                k = sum(map(ok, v)); a, b = wilson(k, len(v))
                xs.append(100 * p + 1.2 * (i - 0.5)); ys.append(100 * k / len(v))
                lo.append(max(0, 100 * (k / len(v) - a))); hi.append(max(0, 100 * (b - k / len(v))))
            # a line is drawn only when all five positions were run
            ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, ms=3.5, lw=1.1, capsize=2, color=col, ls=ls if len(xs) == 5 else "none", label=lab)
        ax.set_title(f"{name}", fontsize=8.5)
        ax.set_xticks([5, 25, 50, 75, 95]); ax.set_ylim(0, 104); ax.set_xlabel("Position of the decisive block (% of the history)")
    axes[0].set_ylabel("Correct answers (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(FIG / "fig_two_models.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def figures(lb: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})

    # Figure 1: design schematic
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.set_xlim(-16, 106); ax.set_ylim(-3.3, 6.6); ax.axis("off")
    for i, p in enumerate(POSITIONS):
        y = 5 - i
        ax.add_patch(Rectangle((0, y), 100, 0.55, fc="#e6e6e6", ec="#888888", lw=0.4))
        ax.add_patch(Rectangle((100 * p - 1.6, y), 3.2, 0.55, fc="#111111", ec="#111111"))
        ax.text(-1.5, y + 0.27, f"{int(p * 100)}%", ha="right", va="center")
        ax.add_patch(Rectangle((101.2, y), 3.0, 0.55, fc="white", ec="#111111", lw=0.7))
        ax.text(102.7, y + 0.27, "Q", ha="center", va="center", fontsize=7)
    ax.text(-13.5, 3.3, "Position of the\ndecisive block", ha="center", va="center", rotation=90, fontsize=8)
    ax.text(50, 6.05, "One base case: the same year-long message history (32K to 128K nominal tokens) in all five variants",
            ha="center", va="center", fontsize=8)
    ax.annotate("", xy=(0, 0.55), xytext=(100, 0.55), arrowprops=dict(arrowstyle="<->", lw=0.6, color="#555555"))
    ax.text(50, 0.2, "chronological order; the block is always dated 3 June 2026, so the history slides around it\n"
            "Q = question, placed at the end (shown) or at the start",
            ha="center", va="top", fontsize=7.5, color="#333333", linespacing=1.4)
    y0 = -3.2
    parts = [("E1 answer\nright eye, started", "#111111", "white"), ("filler", "#e6e6e6", "#333333"),
             ("E2 other eye", "#777777", "white"), ("filler", "#e6e6e6", "#333333"),
             ("E3 prescribed,\nnever started", "#777777", "white"), ("filler", "#e6e6e6", "#333333"),
             ("E4 change after\nthe question date", "#777777", "white")]
    x = 0
    for (lab, fc, tc), w in zip(parts, [22, 7, 16, 7, 19, 7, 22]):
        ax.add_patch(Rectangle((x, y0), w, 1.25, fc=fc, ec="white", lw=0.8))
        ax.text(x + w / 2, y0 + 0.62, lab, ha="center", va="center", color=tc, fontsize=7)
        x += w
    ax.text(50, y0 + 1.55, "Decisive block (glaucoma task): the answer and three distractors, always contiguous",
            ha="center", va="bottom", fontsize=8)
    fig.savefig(FIG / "fig_design.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # Figure 2: local model, accuracy by position
    styles = (("baixa", "--", "#9a9a9a", "o", "isolated evidence"), ("alta", "-", "#111111", "o", "dispersed history"),
              ("explicita", ":", "#444444", "s", "dispersed, explicit wording"))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    for ax, (q, title) in zip(axes, (("fim", "Question at the end"), ("inicio", "Question at the start"))):
        for i, (dens, ls, col, mk, lab) in enumerate(styles):
            rs = lb.get((Q36, "colirio", dens, 32000, q), [])
            if not rs:
                continue
            xs, ys, lo, hi = [], [], [], []
            for p in POSITIONS:
                v = [r for r in rs if r["p"] == p]
                k = sum(map(ok, v)); a, b = wilson(k, len(v))
                xs.append(100 * p + 1.2 * (i - 1)); ys.append(100 * k / len(v))
                lo.append(max(0, 100 * (k / len(v) - a))); hi.append(max(0, 100 * (b - k / len(v))))
            ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, ms=3.5, lw=1.1, capsize=2, color=col, ls=ls, label=lab)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([5, 25, 50, 75, 95]); ax.set_ylim(0, 104); ax.set_xlabel("Position of the decisive block (% of the history)")
    axes[0].set_ylabel("Correct answers (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(FIG / "fig_local_position.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # Figure 3: case-by-position grid, local model, dispersed (strict scoring; grey = previous right-eye drop)
    cells = [(k, v) for k, v in lb.items() if k[0] == Q36 and k[1:3] == ("colirio", "alta") and k[3] == 32000]
    cells.sort(key=lambda kv: kv[0][4])
    if cells:
        fig, axes = plt.subplots(1, len(cells), figsize=(2.15 * len(cells) + 0.4, 2.7), sharey=True, squeeze=False)
        for ax, (k, rs) in zip(axes[0], cells):
            seeds = sorted({r["seed"] for r in rs})
            for i, s in enumerate(seeds):
                for j, p in enumerate(POSITIONS):
                    r = next(r for r in rs if r["seed"] == s and r["p"] == p)
                    fc = "white" if ok(r) else "#9c9c9c" if r["category"] == "previous_right" else "#111111"
                    ax.add_patch(Rectangle((j, len(seeds) - 1 - i), 0.92, 0.92, fc=fc, ec="#777777", lw=0.5))
            ax.set_xlim(0, 5); ax.set_ylim(0, len(seeds)); ax.set_aspect("equal")
            ax.set_xticks([x + 0.46 for x in range(5)]); ax.set_xticklabels(["5", "25", "50", "75", "95"])
            ax.set_yticks([len(seeds) - 1 - i + 0.46 for i in range(len(seeds))]); ax.set_yticklabels([str(s) for s in seeds])
            ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
            ax.set_title(f"Question at the {QM[k[4]]}", fontsize=8)
            ax.set_xlabel("Position (%)")
        axes[0][0].set_ylabel("Seed (base case)")
        fig.tight_layout()
        fig.savefig(FIG / "fig_case_grid.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    main()

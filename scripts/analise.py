"""Builds the paper tables (Markdown + CSV) and figures (PNG + PDF) from the raw JSONL.

Every number in the paper must come from this script, never typed by hand.

  .venv/bin/python scripts/analise.py                      # tables + figures
  python3 -I scripts/analise.py --no-figures               # tables only (stdlib)

Unit of analysis: the base case (seed). Position variants of one case are paired, so the
intervals below (Wilson, per cell) are descriptive; inferential tests use the case as the block.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = (0.05, 0.25, 0.50, 0.75, 0.95)
QMODE = {"fim": "end", "inicio": "start", "ambos": "both"}
DENS = {"baixa": "low", "alta": "high", "d50": "very high"}
SCEN = {"colirio": "Glaucoma drops", "catarata": "Cataract checklist"}
# Error categories, grouped for the paper (grader category -> label)
ERR = {
    "wrong_eye": "Wrong eye (block)", "not_started": "Prescribed, never started (block)",
    "after_date": "Started after the date (block)", "previous_right": "Previous right-eye drop",
    "superseded": "Older right-eye drop", "disp_after_date": "Later right-eye drop",
    "disp_right_mixed": "Right-eye drop, earlier and later", "disp_wrong_eye": "Wrong eye (history)",
    "disp_not_started": "Never started (history)", "other_drug": "Drug absent from history",
    "unknown": "Answered unknown", "ambiguous": "Several drugs", "invalid": "Unparseable",
}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(path: Path) -> list[dict]:
    rows = []
    files = sorted(path.parent.glob("piloto_*.jsonl")) if path.name == "piloto_local.jsonl" else [path]
    for ln in (ln for f in files for ln in f.read_text().splitlines()):
        if not ln.strip():
            continue
        r = json.loads(ln)
        r.setdefault("densidade", "baixa")
        r.setdefault("cenario", "colirio")
        r.setdefault("engine", "ollama")
        if r["case_id"].endswith("-d50"):
            r["densidade"] = "d50"
        # reasoning setting: local = on/off, API = effort level (cannot be turned off)
        r["think"] = r["params"].get("effort") or ("on" if r["params"].get("think") else "off")
        rows.append(r)
    bad = [r for r in rows if r["truncation_suspect"]]
    if bad:
        print(f"WARNING: {len(bad)} rows flagged as truncated are EXCLUDED")
    return [r for r in rows if not r["truncation_suspect"]]


def cond(r: dict) -> tuple:
    return (r["cenario"], r["model"], r["densidade"], r["tokens_target"], r["qmode"], r["think"])


def write(name: str, header: list[str], body: list[list]) -> None:
    out = ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([header] + body)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"paper/tables/{name}.md  ({len(body)} rows)")


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%; {100 * lo:.0f}-{100 * hi:.0f})"


def tables(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[cond(r)].append(r)

    # T1: accuracy per condition and position
    body = []
    for c in sorted(by):
        scen, model, dens, tok, q, think = c
        rs = by[c]
        cells = []
        for p in POSITIONS:
            v = [r for r in rs if r["p"] == p]
            cells.append(f"{sum(r['category'] == 'correct' for r in v)}/{len(v)}" if v else "-")
        k = sum(r["category"] == "correct" for r in rs)
        body.append([SCEN[scen], model, DENS[dens], f"{tok // 1000}K", QMODE[q], think,
                     len({r['seed'] for r in rs}), *cells, pct(k, len(rs))])
    write("T1_accuracy_by_position",
          ["Scenario", "Model", "Distractor density", "Nominal length", "Question", "Reasoning", "Cases",
           *[f"p={int(p * 100)}%" for p in POSITIONS], "Overall (95% Wilson CI)"], body)

    # T2: error taxonomy per condition
    body = []
    for c in sorted(by):
        scen, model, dens, tok, q, think = c
        errs = Counter(r["category"] for r in by[c] if r["category"] != "correct")
        for cat, n in errs.most_common():
            body.append([model, DENS[dens], f"{tok // 1000}K", QMODE[q], ERR.get(cat, cat), n, len(by[c])])
    write("T2_error_taxonomy", ["Model", "Distractor density", "Nominal length", "Question", "Error type", "Errors", "Calls"], body)

    # T3: every error, one per line (for the appendix and for name-similarity analysis)
    body = [[r["model"], r["case_id"], DENS[r["densidade"]], f"{r['tokens_target'] // 1000}K", QMODE[r["qmode"]],
             f"{int(r['p'] * 100)}%", r["answer"], r["got"], ERR.get(r["category"], r["category"]),
             r.get("n_disp_antes", 0), r.get("n_disp_total", 0)]
            for r in sorted(rows, key=lambda r: (r["model"], r["densidade"], r["tokens_target"], r["seed"], r["p"]))
            if r["category"] != "correct"]
    write("T3_all_errors", ["Model", "Case", "Density", "Length", "Question", "Position", "Correct", "Answered",
                            "Error type", "Medication events before block", "Medication events total"], body)

    # T4: throughput and real token counts (reproducibility and cost)
    body = []
    grp = defaultdict(list)
    for r in rows:
        if r["engine"] == "ollama":
            grp[(r["model"], r["tokens_target"])].append(r)
    for (model, tok), rs in sorted(grp.items()):
        n = len(rs)
        body.append([model, f"{tok // 1000}K", n, round(sum(r["prompt_tokens"] for r in rs) / n),
                     rs[0]["params"]["num_ctx"], round(sum(r["prefill_tok_s"] for r in rs) / n),
                     round(sum(r["wall_s"] for r in rs) / n, 1)])
    write("T4_throughput", ["Model", "Nominal length", "Calls", "Mean prompt tokens (reported)", "num_ctx",
                            "Mean prefill (tokens/s)", "Mean wall time per call (s)"], body)

    # T5: accuracy vs number of medication events before the block (high density only)
    hd = [r for r in rows if r["densidade"] == "alta" and r["engine"] == "ollama"]
    body = []
    if hd:
        g = defaultdict(list)
        for r in hd:
            frac = r["n_disp_antes"] / max(1, r["n_disp_total"])
            b = "0%" if frac == 0 else "1-33%" if frac <= 1 / 3 else "34-66%" if frac <= 2 / 3 else "67-100%"
            g[(r["model"], r["tokens_target"], QMODE[r["qmode"]], b)].append(r)
        for (model, tok, q, b), rs in sorted(g.items()):
            body.append([model, f"{tok // 1000}K", q, b, pct(sum(r["category"] == "correct" for r in rs), len(rs))])
    write("T5_accuracy_by_prior_events", ["Model", "Nominal length", "Question",
                                          "Share of medication events before the block", "Accuracy (95% Wilson CI)"], body)
    api = defaultdict(list)
    for r in rows:
        if r["engine"] == "api":
            api[(r["model"], SCEN[r["cenario"]], r["tokens_target"])].append(r)
    write("T6_api_tokens_and_cost", ["Model", "Scenario", "Nominal length", "Calls", "Mean prompt tokens (reported)",
                                     "Mean output tokens", "Cost (USD)", "Model id returned"],
          [[m, sc, f"{t // 1000}K", len(rs), round(sum(r["prompt_tokens"] for r in rs) / len(rs)),
            round(sum(r["output_tokens"] for r in rs) / len(rs)), f"{sum(r['cost_usd'] for r in rs):.2f}",
            ", ".join(sorted({r["model_returned"] for r in rs}))] for (m, sc, t), rs in sorted(api.items())])
    return {k[1:]: v for k, v in by.items() if k[0] == "colirio" and v[0]["engine"] == "ollama"}


def figures(by: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "figure.dpi": 150})
    grey = {"low": "#9a9a9a", "high": "#111111"}

    # F2: accuracy by position, low vs high density, one panel per (model, length, question)
    panels = sorted({(m, t, q, th) for (m, d, t, q, th) in by})
    panels = [pn for pn in panels if any((pn[0], d, pn[1], pn[2], pn[3]) in by for d in ("alta",))] or panels
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.9), sharey=True, squeeze=False)
    for ax, (m, t, q, th) in zip(axes[0], panels):
        for d in ("baixa", "alta"):
            rs = by.get((m, d, t, q, th))
            if not rs:
                continue
            xs, ys, lo, hi = [], [], [], []
            for p in POSITIONS:
                v = [r for r in rs if r["p"] == p]
                if not v:
                    continue
                k = sum(r["category"] == "correct" for r in v)
                a, b = wilson(k, len(v))
                xs.append(100 * p); ys.append(100 * k / len(v)); lo.append(max(0.0, 100 * (k / len(v) - a))); hi.append(max(0.0, 100 * (b - k / len(v))))
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, lw=1.2, capsize=2, color=grey[DENS[d]],
                        ls="-" if d == "alta" else "--", label=f"{DENS[d]} density (n={len(rs)})")
        ax.set_title(f"{m.split(':')[0]} · {t // 1000}K · question at {QMODE[q]}", fontsize=8)
        ax.set_xlabel("Position of the decisive block (% of history)")
        ax.set_xticks([5, 25, 50, 75, 95]); ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    axes[0][0].set_ylabel("Correct answers (%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"F2_accuracy_by_position.{ext}")
    plt.close(fig)
    print("paper/figures/F2_accuracy_by_position.png")

    # F3: error types by position (high density), stacked counts
    hd = defaultdict(list)
    for (m, d, t, q, th), rs in by.items():
        if d == "alta":
            hd[(m, t, q)] += rs
    if hd:
        cats = [c for c, _ in Counter(r["category"] for rs in hd.values() for r in rs if r["category"] != "correct").most_common()]
        shades = ["#111111", "#555555", "#8c8c8c", "#b8b8b8", "#dcdcdc", "#f0f0f0"]
        fig, axes = plt.subplots(1, len(hd), figsize=(3.1 * len(hd), 2.9), sharey=True, squeeze=False)
        for ax, ((m, t, q), rs) in zip(axes[0], sorted(hd.items())):
            bottom = [0] * len(POSITIONS)
            for i, c in enumerate(cats):
                h = [sum(r["category"] == c and r["p"] == p for r in rs) for p in POSITIONS]
                ax.bar(range(len(POSITIONS)), h, bottom=bottom, color=shades[i % len(shades)], edgecolor="black",
                       linewidth=0.4, label=ERR.get(c, c))
                bottom = [a + b for a, b in zip(bottom, h)]
            ax.set_xticks(range(len(POSITIONS))); ax.set_xticklabels([f"{int(p * 100)}%" for p in POSITIONS])
            ax.set_title(f"{m.split(':')[0]} · {t // 1000}K · question at {QMODE[q]}", fontsize=8)
            ax.set_xlabel("Position of the decisive block")
        axes[0][0].set_ylabel("Errors (count)")
        axes[0][-1].legend(frameon=False, fontsize=6.5, loc="upper left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"F3_error_types_by_position.{ext}")
        plt.close(fig)
        print("paper/figures/F3_error_types_by_position.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(ROOT / "resultados" / "piloto_local.jsonl"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    by = tables(load(Path(a.jsonl)))
    if not a.no_figures:
        figures(by)

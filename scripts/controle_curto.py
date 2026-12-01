"""Short-context control: the same decisive blocks inside a history of about 4K tokens.

Separates "the task is hard for this model" from "the task is hard in a long context".
One prompt per base case (block in the middle, question after the history). The position
tolerance of the validators does not apply at this length; answer invariants are checked here.

  python3 -I scripts/controle_curto.py --model qwen3.6:35b-a3b-q4_K_M --num-ctx 51200
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpbench import catarata, medico, ollama_adapter  # noqa: E402
from cpbench.grader import grade  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=4000)
    ap.add_argument("--num-ctx", type=int, default=51200)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--densidade", default="alta", choices=["alta", "explicita"])
    ap.add_argument("--so-colirio", action="store_true")
    ap.add_argument("--truncate-false", action="store_true")
    a = ap.parse_args()
    out = ROOT / "resultados" / "controle_curto.jsonl"
    done = {(r["model"], r["cenario"], r["case_id"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = []
    for seed in range(1, a.seeds + 1):
        c = medico.make_case(seed, a.tokens, a.densidade)
        v = medico.render(c, 0.5, "fim")
        assert v["answer"] == c.drugs["correct"] and v["prompt"].count(v["answer"]) == 2
        jobs.append(("colirio", v, lambda text, v=v: grade(text, v["drugs"], v["extra_roles"])))
        if a.so_colirio:
            continue
        k = catarata.make_case(seed, a.tokens)
        w = catarata.render(k, 0.5, "fim")
        truth = sorted(lab for lab in catarata.LABELS if k.truth[lab])
        if sorted(w["answer"]) != truth or any(sorted(alt) == truth for alt in w["alts"].values()):
            print(f"cataract case {seed} skipped (a distractor answer equals the truth)", flush=True)
            continue
        jobs.append(("catarata", w, lambda text, w=w: catarata.grade(text, w)))
    for scen, v, g in jobs:
        if (a.model, scen, v["case_id"]) in done:
            continue
        r = ollama_adapter.send(a.model, v["prompt"], num_ctx=a.num_ctx, truncate=False if a.truncate_false else None)
        cat, got = g(r["text"])
        row = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": a.model, "cenario": scen,
               "case_id": v["case_id"], "seed": v["seed"], "densidade": v["densidade"], "tokens_target": a.tokens, "p": 0.5, "qmode": "fim",
               "num_ctx": a.num_ctx, "truncate": False if a.truncate_false else None,
               "truncation_suspect": r["truncation_suspect"], "n_disp_total": v["n_disp_total"], "prompt_sha256": v["prompt_sha256"],
               "answer": v["answer"], "got": got, "category": cat, "text": r["text"], "prompt_tokens": r["prompt_tokens"],
               "done_reason": r["done_reason"]}
        with out.open("a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(scen, v["case_id"], cat, r["prompt_tokens"], flush=True)

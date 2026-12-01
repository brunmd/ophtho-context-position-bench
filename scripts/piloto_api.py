"""API pilot with a hard spend cap. Keys come from the environment only (never from files or the repo).

  ANTHROPIC_API_KEY=... .venv/bin/python scripts/piloto_api.py --model claude-opus-5-5 --cap 9 --seeds 1-8
  OPENAI_API_KEY=...    .venv/bin/python scripts/piloto_api.py --model gpt-6.2-astra  --cap 13 --seeds 1-8

Idempotent queue (same key rule as the local pilot). One JSONL per model; the cap is checked against
the sum of `cost_usd` already in that file plus a worst-case estimate of the next call.
No temperature (rejected by these models), reasoning effort is a recorded parameter, no model fallback:
the model id returned by the API is stored and a mismatch stops the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpbench import catarata  # noqa: E402
from cpbench.grader import grade  # noqa: E402
from cpbench.medico import make_case, validate_case  # noqa: E402

# USD per million tokens (input, output), checked 2026-11-30. Astra doubles input above 272K tokens (not used here).
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-fable-5-2": (8.0, 40.0), "gpt-6.2-astra": (8.0, 40.0),
          "claude-sonnet-5": (2.0, 10.0), "gpt-6.2-sol": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}   # Haiku 5.5: 0.50 / 2.50 above 100K prompt tokens
MAX_OUT = 4096


def call(model: str, prompt: str, effort: str) -> dict:
    t0 = time.time()
    if model.startswith("claude"):
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model=model, max_tokens=MAX_OUT, output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if b.type == "text")
        u = r.usage
        tin = u.input_tokens + (getattr(u, "cache_creation_input_tokens", 0) or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0)
        return {"text": text, "prompt_tokens": tin, "output_tokens": u.output_tokens, "model_returned": r.model,
                "stop": r.stop_reason, "wall_s": time.time() - t0}
    from openai import OpenAI
    r = OpenAI().responses.create(model=model, input=prompt, reasoning={"effort": effort},
                                  truncation="disabled", max_output_tokens=MAX_OUT)
    return {"text": r.output_text, "prompt_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
            "model_returned": r.model, "stop": r.status, "wall_s": time.time() - t0}


def cost(model: str, tin: int, tout: int) -> float:
    pi, po = PRICES[model]
    if model == "claude-haiku-5-5" and tin > 100_000:
        pi, po = 0.50, 2.50
    return (tin * pi + tout * po) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(PRICES))
    ap.add_argument("--cap", type=float, required=True, help="USD, hard cap for this model's file")
    ap.add_argument("--seeds", default="1-8")
    ap.add_argument("--tokens", type=int, default=32000)
    ap.add_argument("--densidade", default="alta", choices=["baixa", "alta"])
    ap.add_argument("--qmodes", nargs="+", default=["fim"])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--cat-density", type=float, default=catarata.DENSITY)
    ap.add_argument("--cenario", default="colirio", choices=["colirio", "catarata"])
    ap.add_argument("--limit", type=int, default=0, help="stop after N calls (smoke test)")
    a = ap.parse_args()

    out = ROOT / "resultados" / (f"piloto_api_{a.model}.jsonl" if a.cenario == "colirio" else f"piloto_api_catarata_{a.model}.jsonl")
    rows = [json.loads(x) for x in out.read_text().splitlines() if x.strip()] if out.exists() else []
    done = {r["key"] for r in rows}
    spent = sum(r["cost_usd"] for r in rows)
    lo, _, hi = a.seeds.partition("-")
    jobs = []
    for seed in range(int(lo), int(hi or lo) + 1):          # case by case: a cap stop leaves whole cases
        try:
            variants = (validate_case(make_case(seed, a.tokens, a.densidade)) if a.cenario == "colirio"
                        else catarata.validate_case(catarata.make_case(seed, a.tokens, a.cat_density)))
        except (AssertionError, ValueError) as e:
            print(f"case {seed} blocked by validation: {e}", flush=True)
            continue
        for v in variants:
            if v["qmode"] in a.qmodes:
                params = {"effort": a.effort, "max_output_tokens": MAX_OUT}
                key = hashlib.sha256(f"{a.model}|{v['prompt_sha256']}|{json.dumps(params, sort_keys=True)}".encode()).hexdigest()
                if key not in done:
                    jobs.append((key, v, params))
    print(f"{len(jobs)} calls pending on {a.model}; spent so far ${spent:.2f} of ${a.cap:.2f}", flush=True)
    n = 0
    for key, v, params in jobs:
        worst = cost(a.model, int(len(v["prompt"]) / 2.2), MAX_OUT)   # pessimistic tokens per char + full output
        if spent + worst > a.cap:
            print(f"CAP: next call could reach ${spent + worst:.2f} > ${a.cap:.2f}; stopping", flush=True)
            break
        for attempt in range(4):
            try:
                r = call(a.model, v["prompt"], a.effort)
                break
            except Exception as e:  # rate limit or transient error: wait and retry, then give up
                print(f"  error ({type(e).__name__}): {str(e)[:160]}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(20 * (attempt + 1))
        if not r["model_returned"].startswith(a.model):
            raise SystemExit(f"model mismatch: asked {a.model}, got {r['model_returned']}")
        c = cost(a.model, r["prompt_tokens"], r["output_tokens"])
        spent += c
        cat, got = grade(r["text"], v["drugs"], v["extra_roles"]) if a.cenario == "colirio" else catarata.grade(r["text"], v)
        row = {"key": key, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": a.model,
               "engine": "api", "cenario": a.cenario, "params": params, "generator": v["generator"], "densidade": v["densidade"],
               "n_disp_antes": v["n_disp_antes"], "n_disp_total": v["n_disp_total"], "case_id": v["case_id"],
               "seed": v["seed"], "tokens_target": a.tokens, "p": v["p"], "qmode": v["qmode"],
               "prompt_sha256": v["prompt_sha256"], "answer": v["answer"], "got": got, "category": cat,
               "cost_usd": round(c, 5), "truncation_suspect": r["prompt_tokens"] < len(v["prompt"]) / 6, **r}
        with out.open("a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
        print(f"[{n}/{len(jobs)}] {v['case_id']} p={v['p']:.2f} -> {cat:<15} in={r['prompt_tokens']} out={r['output_tokens']} "
              f"${c:.3f} total=${spent:.2f} {r['wall_s']:.0f}s", flush=True)
        if a.limit and n >= a.limit:
            break
    print(f"done: {n} calls, total spent in this file ${spent:.2f}", flush=True)


if __name__ == "__main__":
    main()

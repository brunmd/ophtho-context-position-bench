"""Reproduces the silent-truncation finding: same prompts, context window too small versus adequate.

  python3 -I scripts/repro_truncamento.py --model qwen3.6:35b-a3b-q4_K_M --num-ctx 24576 51200

Prompts are the v0.1 glaucoma cases at 32K nominal tokens (about 31K real tokens), so 24,576 is too
small and 51,200 is adequate. Every response is stored raw, including HTTP errors.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpbench import ollama_adapter  # noqa: E402
from cpbench.grader import grade  # noqa: E402
from cpbench.medico import make_case, render  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-ctx", nargs="+", type=int, default=[24576, 51200])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--positions", nargs="+", type=float, default=[0.05, 0.50, 0.95])
    a = ap.parse_args()
    out = ROOT / "resultados" / "truncamento.jsonl"
    done = {(r["model"], r["num_ctx"], r["seed"], r["p"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    for num_ctx in a.num_ctx:
        for seed in a.seeds:
            for p in a.positions:
                if (a.model, num_ctx, seed, p) in done:
                    continue
                v = render(make_case(seed, 32000), p, "fim")
                row = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": a.model,
                       "num_ctx": num_ctx, "seed": seed, "p": p, "case_id": v["case_id"], "answer": v["answer"],
                       "prompt_sha256": v["prompt_sha256"]}
                try:
                    r = ollama_adapter.send(a.model, v["prompt"], num_ctx=num_ctx)
                    cat, got = grade(r["text"], v["drugs"])
                    row.update(http_error=None, category=cat, got=got, text=r["text"], prompt_tokens=r["prompt_tokens"],
                               expected_tokens=r["expected_tokens"], done_reason=r["done_reason"],
                               truncation_suspect=r["truncation_suspect"])
                except urllib.error.HTTPError as e:
                    row.update(http_error=e.code, error_body=e.read().decode(errors="replace")[:300], category="http_error")
                with out.open("a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(a.model, num_ctx, seed, p, row["category"], row.get("prompt_tokens"), row.get("error_body", "")[:80], flush=True)

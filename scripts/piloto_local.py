"""Local pilot on Ollama: idempotent queue, shuffled order, raw response in JSONL.

Usage:
  python3 -I scripts/piloto_local.py --model qwen3.6:35b-a3b-q4_K_M --seeds 1-6 --tokens 32000 --qmodes fim
  python3 -I scripts/piloto_local.py --resumo resultados/piloto_local.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpbench import catarata, ollama_adapter  # noqa: E402
from cpbench.grader import grade  # noqa: E402
from cpbench.medico import POSITIONS, make_case, validate_case  # noqa: E402


def _seeds(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(ln)["key"] for ln in path.read_text().splitlines() if ln.strip()}


def run(args) -> None:
    out = Path(args.out)
    if args.cenario == "catarata" and out.name == "piloto_local.jsonl":
        out = out.with_name("piloto_local_catarata.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done(out)
    num_ctx = args.num_ctx or int(args.tokens * 1.6) // 1024 * 1024   # headroom: tokenizers differ
    jobs = []
    for seed in _seeds(args.seeds):
        try:
            variants = (validate_case(make_case(seed, args.tokens, args.densidade)) if args.cenario == "colirio"
                        else catarata.validate_case(catarata.make_case(seed, args.tokens, args.cat_density)))
        except (AssertionError, ValueError) as e:      # failure = case rejected, recorded in the log
            print(f"caso {seed} bloqueado pela validacao: {e}", flush=True)
            continue
        for v in variants:
            if v["qmode"] in args.qmodes and v["p"] in args.positions:
                params = {"num_ctx": num_ctx, "think": args.think, "temperature": 0}
                if args.truncate_false:
                    params["truncate"] = False
                key = hashlib.sha256(f"{args.model}|{v['prompt_sha256']}|{json.dumps(params, sort_keys=True)}".encode()).hexdigest()
                if key not in done:
                    jobs.append((key, v, params))
    random.Random(args.shuffle_seed).shuffle(jobs)
    print(f"{len(jobs)} chamadas pendentes em {args.model} (num_ctx={num_ctx})", flush=True)
    for i, (key, v, params) in enumerate(jobs, 1):
        r = ollama_adapter.send(args.model, v["prompt"], num_ctx=num_ctx, think=args.think,
                                truncate=False if args.truncate_false else None)
        cat, got = grade(r["text"], v["drugs"], v["extra_roles"]) if args.cenario == "colirio" else catarata.grade(r["text"], v)
        row = {
            "key": key, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model, "engine": "ollama", "cenario": args.cenario, "params": params, "generator": v["generator"],
            "densidade": v["densidade"], "n_disp_antes": v["n_disp_antes"], "n_disp_total": v["n_disp_total"],
            "case_id": v["case_id"], "seed": v["seed"], "tokens_target": args.tokens, "p": v["p"], "qmode": v["qmode"],
            "prompt_sha256": v["prompt_sha256"], "answer": v["answer"], "got": got, "category": cat,
            **{k: r[k] for k in ("text", "prompt_tokens", "output_tokens", "prefill_tok_s", "decode_tok_s",
                                  "wall_s", "expected_tokens", "truncation_suspect", "done_reason")},
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(jobs)}] {v['case_id']} p={v['p']:.2f} q={v['qmode']} -> {cat:<11} "
              f"tok={r['prompt_tokens']} prefill={r['prefill_tok_s']:.0f} tok/s wall={r['wall_s']:.1f}s"
              + ("  TRUNCADO?" if r["truncation_suspect"] else ""), flush=True)
    if args.unload:
        ollama_adapter.send(args.model, "ok", num_ctx=2048, num_predict=1)  # make sure the model is loaded, then ask the server to unload it
        import urllib.request
        urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": args.model, "keep_alive": 0}).encode(),
            headers={"Content-Type": "application/json"}), timeout=60).read()


def resumo(path: str) -> None:
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["model"], r.get("densidade", "baixa"), r["tokens_target"], r["qmode"], str(r["params"].get("think")))][r["p"]].append(r)
    for (model, dens, tok, q, think), d in sorted(by.items()):
        n = sum(len(v) for v in d.values())
        speed = sum(r["prefill_tok_s"] for v in d.values() for r in v) / n
        tr = sum(r["truncation_suspect"] for v in d.values() for r in v)
        print(f"\n{model} | densidade={dens} | {tok // 1000}K | pergunta={q} | think={think} | n={n} | prefill medio {speed:.0f} tok/s | truncados {tr}")
        for p in POSITIONS:
            v = d.get(p, [])
            if not v:
                continue
            ok = sum(r["category"] == "correct" for r in v)
            errs = defaultdict(int)
            for r in v:
                if r["category"] != "correct":
                    errs[r["category"]] += 1
            print(f"  p={p:.2f}: {ok}/{len(v)} certos  " + " ".join(f"{k}={c}" for k, c in sorted(errs.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--seeds", default="1-3")
    ap.add_argument("--tokens", type=int, default=32000)
    ap.add_argument("--qmodes", nargs="+", default=["fim"])
    ap.add_argument("--positions", nargs="+", type=float, default=list(POSITIONS))
    ap.add_argument("--think", type=lambda s: {"false": False, "true": True}.get(s, s), default=False)
    ap.add_argument("--num-ctx", type=int, default=0)
    ap.add_argument("--densidade", default="baixa", choices=["baixa", "alta", "explicita"])
    ap.add_argument("--cenario", default="colirio", choices=["colirio", "catarata"])
    ap.add_argument("--truncate-false", action="store_true", help="send truncate=false: an over-long prompt returns HTTP 400")
    ap.add_argument("--cat-density", type=float, default=catarata.DENSITY)
    ap.add_argument("--shuffle-seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "resultados" / "piloto_local.jsonl"))
    ap.add_argument("--unload", action="store_true")
    ap.add_argument("--resumo")
    a = ap.parse_args()
    if a.resumo:
        resumo(a.resumo)
    else:
        t0 = time.time()
        run(a)
        print(f"tempo total {time.time() - t0:.0f}s")

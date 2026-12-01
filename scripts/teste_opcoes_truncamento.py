"""Tests the `truncate` and `shift` request options of Ollama on one over-long prompt.

  python3 -I scripts/teste_opcoes_truncamento.py --model qwen3.6:35b-a3b-q4_K_M --num-ctx 51200

The prompt is the G-isolated case 1 at 64K nominal tokens (about 62K real tokens), block at 5%.
Writes resultados/truncamento_opcoes.jsonl (one row per setting, raw response or HTTP error).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpbench.medico import make_case, render  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-ctx", type=int, default=51200)
    ap.add_argument("--ollama-version", default="")
    a = ap.parse_args()
    v = render(make_case(1, 64000), 0.05, "fim")
    out = []
    for label, extra in (("default", {}), ("truncate=false", {"truncate": False}), ("shift=false", {"shift": False}),
                         ("truncate=false, shift=false", {"truncate": False, "shift": False})):
        body = {"model": a.model, "messages": [{"role": "user", "content": v["prompt"]}], "stream": False, "think": False,
                "keep_alive": "30m", "options": {"num_ctx": a.num_ctx, "temperature": 0, "seed": 0, "num_predict": 64}, **extra}
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                raw = json.loads(r.read())
            row = {"setting": label, "http": 200, "prompt_eval_count": raw.get("prompt_eval_count"),
                   "text": raw.get("message", {}).get("content", "")[:80], "done_reason": raw.get("done_reason")}
        except urllib.error.HTTPError as e:
            row = {"setting": label, "http": e.code, "error": e.read().decode(errors="replace")[:200]}
        row.update(num_ctx=a.num_ctx, model=a.model, case_id=v["case_id"], p=0.05, answer=v["answer"],
                   wall_s=round(time.time() - t0, 1), ollama=a.ollama_version)
        out.append(row)
        print(row, flush=True)
    (ROOT / "resultados" / "truncamento_opcoes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))

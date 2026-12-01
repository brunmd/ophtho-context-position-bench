"""Ollama adapter using the NATIVE /api/chat endpoint with an explicit num_ctx.

The OpenAI-compatible endpoint (/v1) ignores num_ctx, and Ollama truncates the start of the prompt
without an error when it exceeds the limit. For that reason we check prompt_eval_count in every response.
"""
from __future__ import annotations

import json
import time
import urllib.request

URL = "http://127.0.0.1:11434/api/chat"


# Characters per token measured per model on this text (calibrate when adding a new model).
CHARS_PER_TOKEN = {"qwen3.6:35b-a3b-q4_K_M": 2.74}


def expected_tokens(model: str, prompt: str) -> int:
    return int(len(prompt) / CHARS_PER_TOKEN.get(model, 2.74))


def send(model: str, prompt: str, num_ctx: int, think=False, num_predict: int = 256,
         timeout: int = 3600, truncate: bool | None = None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": think,
        "keep_alive": "30m",
        "options": {"num_ctx": num_ctx, "temperature": 0, "seed": 0, "num_predict": num_predict},
    }
    if truncate is not None:
        # truncate=False makes the runtime return HTTP 400 instead of silently dropping part of an over-long prompt
        body["truncate"] = truncate
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = json.loads(r.read())
    wall = time.time() - t0
    msg = raw.get("message", {})
    pe, pd = raw.get("prompt_eval_count", 0), raw.get("prompt_eval_duration", 0) or 1
    ec, ed = raw.get("eval_count", 0), raw.get("eval_duration", 0) or 1
    return {
        "text": msg.get("content", ""),
        "thinking": msg.get("thinking", ""),
        "prompt_tokens": pe,
        "output_tokens": ec,
        "prefill_tok_s": pe / (pd / 1e9),
        "decode_tok_s": ec / (ed / 1e9),
        "wall_s": wall,
        "num_ctx": num_ctx,
        "expected_tokens": expected_tokens(model, prompt),
        # Two rules: count close to the ceiling (the usual rule) OR well below the expected count.
        # The second is the one that caught the real truncation of 2026-11-30 (45 thousand tokens arrived as 19,970 = num_ctx/2).
        "truncation_suspect": pe >= num_ctx - 8 or pe < 0.9 * expected_tokens(model, prompt),
        "done_reason": raw.get("done_reason"),
    }

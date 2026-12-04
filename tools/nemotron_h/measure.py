#!/usr/bin/env python3
"""Measure one Nemotron-H serving row against a running llama.cpp or oblinfer server.

Sends a fixed prompt of `context - 32` tokens, asks for 32 greedy tokens, and writes one JSON row. llama.cpp gets
the prompt as token ids (`/tokenize` + `/completion`); oblinfer has no token-id endpoint, so it gets filler text and
the row records the token count the server actually prefilled.
"""

import argparse
import datetime
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

FILLER = "The quick brown fox jumps over the lazy dog. "
# The single-user rendered prompt of oblinfer's Jinja template (verified against its reported prompt_tokens).
# The suffix carries the assistant generation prompt the template appends (6 tokens), so a row sized to
# `context - n_predict` fits the window together with the reply.
CHAT_PREFIX = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n"


def post_json(url, payload, timeout):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read()
            if res.status != 200:
                raise RuntimeError(f"POST {url} -> HTTP {res.status}: {raw[:2000]!r}")
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"POST {url} -> HTTP {err.code}: {err.read()[:2000]!r}") from err
    return json.loads(raw)


def get_json(url, timeout):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res:
            raw = res.read()
            if res.status != 200:
                raise RuntimeError(f"GET {url} -> HTTP {res.status}: {raw[:2000]!r}")
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"GET {url} -> HTTP {err.code}: {err.read()[:2000]!r}") from err
    return json.loads(raw)


class VramSampler(threading.Thread):
    """Peak total `memory.used` across the visible GPUs while the request runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=5)
                used = sum(int(line.strip()) for line in out.splitlines() if line.strip())
                self.peak = max(self.peak, used * 1024 * 1024)
            except Exception:
                pass
            self._halt.wait(0.1)

    def stop(self):
        self._halt.set()
        self.join(timeout=2)


def prompt_tokens(base_url, target, timeout):
    text = FILLER * ((target // 8) + 2)
    # POST keeps a long filler out of the URL.
    ids = post_json(f"{base_url}/tokenize", {"content": text, "add_special": False}, timeout)["tokens"]
    if len(ids) < target:
        raise RuntimeError(f"tokenizer returned {len(ids)} ids, need {target}")
    return ids[:target]


def sized_chat_text(tokenizer_path, target):
    """Body text whose rendered chat prompt tokenizes to exactly `target` tokens."""
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError as exc:
        raise RuntimeError("oblinfer prompt sizing needs the tokenizers package") from exc
    tok = HFTokenizer.from_file(str(tokenizer_path))

    def count(body):
        return len(tok.encode(CHAT_PREFIX + body + CHAT_SUFFIX, add_special_tokens=False).ids)

    lo, hi = 0, max(1, target // 8 + 4)
    while count(FILLER * hi) < target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(FILLER * mid) <= target:
            lo = mid
        else:
            hi = mid - 1
    body = FILLER * lo
    for k in range(len(FILLER) + 1):
        candidate = body + FILLER[:k]
        if count(candidate) <= target:
            body = candidate
    if count(body) != target:
        raise RuntimeError(f"cannot size prompt to {target} tokens (got {count(body)})")
    return body


def timing_values(timings, usage):
    prompt_n = timings.get("prompt_n")
    if prompt_n is None:
        prompt_n = usage.get("prompt_tokens")
    predicted_n = timings.get("predicted_n")
    if predicted_n is None:
        predicted_n = usage.get("completion_tokens")

    prompt_ms = timings.get("prompt_ms")
    if prompt_ms is None and "prompt_eval_time" in timings:
        prompt_ms = timings["prompt_eval_time"] * 1000.0
    predicted_ms = timings.get("predicted_ms")
    if predicted_ms is None and "eval_time" in timings:
        predicted_ms = timings["eval_time"] * 1000.0
    if prompt_n is None or predicted_n is None or not prompt_ms or predicted_ms is None:
        raise RuntimeError(f"timings missing prompt/predicted counts: {timings}")

    prefill = prompt_n * 1000.0 / prompt_ms if prompt_ms > 0 else 0.0
    decode = (predicted_n - 1) * 1000.0 / predicted_ms if predicted_ms > 0 and predicted_n > 1 else 0.0
    if prefill <= 0 or decode <= 0:
        raise RuntimeError(f"non-positive throughput: prefill={prefill} decode={decode} timings={timings}")

    draft_n = timings.get("draft_n", 0)
    draft_ok = timings.get("draft_n_accepted", 0)
    return prompt_n, predicted_n, prompt_ms, prefill, decode, draft_n, draft_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=["llama", "oblinfer"], required=True)
    ap.add_argument("--model", choices=["light", "bolt"], required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--spec", type=int, choices=[0, 1], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8936")
    ap.add_argument("--tokenizer", help="model tokenizer.json; required to size oblinfer chat prompts")
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--spec-trace", help="JSONL trace written by the engine for this row")
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    target = args.context - args.n_predict
    if target < 1:
        raise SystemExit(f"context {args.context} is smaller than n_predict {args.n_predict}")

    sampler = VramSampler()
    sampler.start()
    started = time.monotonic()
    if args.engine == "llama":
        ids = prompt_tokens(args.base_url, target, args.timeout)
        body = {"prompt": ids, "n_predict": args.n_predict, "temperature": 0, "top_k": 1,
                "cache_prompt": False, "stream": False}
    else:
        if not args.tokenizer:
            raise RuntimeError("oblinfer rows need --tokenizer to size the prompt; pass it via parity.sh")
        text = sized_chat_text(args.tokenizer, target)
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": args.n_predict,
                "temperature": 0, "top_p": 1, "top_k": 1, "stream": False}
    try:
        response = post_json(f"{args.base_url}/completion" if args.engine == "llama"
                             else f"{args.base_url}/v1/chat/completions", body, args.timeout)
    finally:
        elapsed = time.monotonic() - started
        sampler.stop()

    timings = response.get("timings")
    if not isinstance(timings, dict):
        raise RuntimeError(f"response has no timings: {json.dumps(response)[:2000]}")
    usage = response.get("usage") or {}
    prompt_n, predicted_n, prompt_ms, prefill, decode, draft_n, draft_ok = timing_values(timings, usage)

    spec_trace = None
    if args.spec_trace:
        rounds = 0
        try:
            with open(args.spec_trace) as fh:
                rounds = sum(1 for _ in fh)
        except OSError:
            pass
        spec_trace = {"path": args.spec_trace, "rounds": rounds}

    row = {
        "engine": args.engine,
        "model": args.model,
        "context": args.context,
        "spec": bool(args.spec),
        "prefill_tok_s": round(prefill, 2),
        "ttft_ms": round(prompt_ms, 2),
        "decode_tok_s": round(decode, 2),
        "acceptance": round(draft_ok / draft_n, 4) if draft_n else None,
        "peak_vram_bytes": sampler.peak,
        "prompt_tokens": prompt_n,
        "predicted_tokens": predicted_n,
        "draft_n": draft_n,
        "draft_n_accepted": draft_ok,
        # llama rows send raw token ids and can be replayed anywhere; oblinfer rows send rendered chat text.
        "prompt_source": "token_ids" if args.engine == "llama" else "chat_text",
        "prompt_comparable": args.engine == "llama",
        "spec_trace": spec_trace,
        "elapsed_s": round(elapsed, 2),
        "base_url": args.base_url,
        "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(args.out, "w") as fh:
        json.dump(row, fh, indent=2)
        fh.write("\n")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # fail loudly: the harness must not record a row it could not measure
        print(f"measure.py: {exc}", file=sys.stderr)
        raise SystemExit(1)

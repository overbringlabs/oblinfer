#!/usr/bin/env python3
"""LFM3 greedy-ids anchor capture (step-7 gate input).

Assumes a llama.cpp llama-server is ALREADY running on the given port (started manually on this
box with the recorded flags; llama-swap is never touched). Tokenizes a text prefix, requests a
temp-0 completion given the prompt as a token array (server uses them verbatim, no BOS added),
and writes the golden JSON consumed by tests/model/test_lfm3_ids.cpp.

usage: anchor.py --base-url http://127.0.0.1:10199 --prompt-file /tmp/lfm3/prompt.txt \
                 --model-name LFM3-1.7B-Q8_0.gguf --out golden.json [--n 64]
"""
import argparse
import json
import urllib.request


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-prompt", type=int, default=0, help="truncate tokenized prompt (0 = keep all)")
    args = ap.parse_args()

    text = open(args.prompt_file).read()
    ids = post(f"{args.base_url}/tokenize", {"content": text, "add_special": False})["tokens"]
    if args.max_prompt and len(ids) > args.max_prompt:
        ids = ids[:args.max_prompt]
    print(f"prompt tokens: {len(ids)}")

    # return_tokens: server only fills the ids array on request (server-context.cpp:2127).
    # Penalties neutralized: the DEFAULT sampler chain applies repeat_penalty 1.1, which would
    # break pure-greedy identity against the engine's raw argmax.
    res = post(f"{args.base_url}/completion",
               {"prompt": ids, "n_predict": args.n, "temperature": 0.0, "cache_prompt": False,
                "return_tokens": True, "return_details": True,
                "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                "dry_multiplier": 0.0, "mirostat": 0})
    gen = res.get("tokens")
    if gen is None:
        raise SystemExit(f"response has no token array; keys: {sorted(res.keys())}")
    out = {
        "model": args.model_name,
        "server": "llama.cpp llama-server (flags recorded in the test header comment)",
        "prompt_tokens": ids,
        "completion_tokens": gen,
    }
    json.dump(out, open(args.out, "w"))
    print(f"wrote {args.out}: {len(gen)} generated ids, first10={gen[:10]}")


if __name__ == "__main__":
    main()

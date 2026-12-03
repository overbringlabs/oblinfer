#!/usr/bin/env python3
# inkling bar (I0): llama.cpp rows for INKLING2 on supra, flags mirrored EXACTLY from
# /DATA/llm/config.yaml inkling-2-mini-dspark (unsloth UD-IQ4_XS + draft-dspark n=3, layer split,
# q8_0 KV, fa on, cache-ram 0, 262k). Cells per the pre-registration in
# reviews/20261203_inkling-perf-scouts.md follow-up: cold pp at 8k/117k/250k, tg@250k spec-ON and
# spec-OFF, tg@8k, incremental-turn (4k appended to a cached ~248k prefix). Synthetic cells use
# token-array prompts (uniform ids, fixed seed) to match the engine bench's --long-prompt regime;
# if the build rejects token arrays the vocab probe says so and the run aborts for redesign rather
# than fake the cell. Medians of 3 per cell. Artifacts -> /home/tisaak/inkling-bar (DISK; supra
# /tmp is tmpfs, C-20261203-01). Wrap EACH invocation in /tmp/gpu-run.sh (per-run lock,
# C-20261128-02); this script never takes the lock itself and refuses to start on a busy port.
import json, os, socket, statistics, subprocess, sys, time, urllib.request, random

BIN = "/DATA/llm/llama-server_unsloth"
GGUF = "/DATA/llm/Inkling-2-Mini-UD-IQ4_XS.gguf"
DRAFT = "/DATA/llm/dspark-Inkling-2-Mini-Q8_0.gguf"
PORT = int(os.environ.get("BAR_PORT", "10093"))
OUT = os.environ.get("BAR_OUT", "/home/tisaak/inkling-bar")
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/run.log", "a", buffering=1)

BASE = [BIN, "--port", str(PORT), "--parallel", "1", "-m", GGUF,
        "-ctk", "q8_0", "-ctv", "q8_0", "-ctkd", "q4_0", "-ctvd", "q4_0",
        "--ctx-size", "262144", "-b", "1024", "-ub", "512", "--split-mode", "layer",
        "--threads", "6", "--threads-batch", "6", "--jinja",
        "--temp", "1.0", "--top_p", "1.0", "--top_k", "0", "--min-p", "0.0",
        "--presence-penalty", "0.1", "--repeat-penalty", "1.0",
        "-ngl", "999", "--kv-offload", "--no-context-shift", "--load-mode", "mmap",
        "--cache-ram", "0", "--no-cache-idle-slots", "-fa", "on",
        "--reasoning", "on", "--reasoning-preserve"]
SPEC = ["--spec-type", "draft-dspark", "--spec-draft-model", DRAFT, "--spec-draft-n-max", "3"]
# --cache-ram 0 (the serving profile) makes cache_prompt inert; the incremental cell needs a real
# prompt cache, so the inc run passes BAR_CACHE=1 -> launch with --cache-ram 8192 instead. Deviation
# from the config.yaml entry is recorded in the cell name (inc250k-cache).
if os.environ.get("BAR_CACHE") == "1":
    i = BASE.index("--cache-ram"); BASE[i + 1] = "8192"

def say(*a): print(*a, file=LOG)

def post(path, obj, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def get(path, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return json.loads(r.read())

def port_free():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) != 0

def wait_ready(proc, t=900):
    t0 = time.time()
    while time.time() - t0 < t:
        if proc.poll() is not None:
            raise RuntimeError(f"server died rc={proc.returncode}")
        try:
            if get("/health").get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError("server not ready in time")

def vocab_hi():
    # largest candidate ceiling whose ids round-trip as a token-array prompt
    for hi in (260_000, 200_000, 151_669, 128_000):
        try:
            post("/completion", {"token": [7, 8, hi - 1], "n_predict": 1, "cache_prompt": False},
                 timeout=120)
            return hi
        except Exception as e:
            say(f"vocab probe {hi} rejected: {e}")
    return None

def cell(name, ids, n=1, reps=3, prefix=None):
    res = []
    for i in range(reps):
        if prefix is not None:  # incremental-turn regime: warm the prefix, then measure the delta
            try:
                post("/completion", {"token": prefix, "n_predict": 1, "cache_prompt": True},
                     timeout=3600)
            except Exception as e:
                say(f"{name} warm rep{i}: FAIL {e}")
        obj = {"n_predict": n, "cache_prompt": prefix is None or True}
        obj["token"] = (prefix + ids) if prefix is not None else ids
        try:
            r = post("/completion", obj, timeout=3600)
            t = r.get("timings", {})
            row = {"prompt_n": t.get("prompt_n"), "pp": t.get("prompt_per_second"),
                   "tg": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n")}
            res.append(row)
            say(f"{name} rep{i}: {row}")
        except Exception as e:
            say(f"{name} rep{i}: FAIL {e}")
            res.append(None)
    ok = [r for r in res if r and r.get("pp")]
    med = {k: statistics.median([r[k] for r in ok]) for k in ok[0]} if ok else None
    say(f"{name} MEDIAN: {med}")
    json.dump({"cell": name, "median": med, "reps": res}, open(f"{OUT}/{name}.json", "w"))

def ids_len(n, hi):
    rnd = random.Random(20261203)
    return [rnd.randrange(3, hi - 3) for _ in range(n)]

def main():
    spec_on = "--nospec" not in sys.argv
    tag = "" if spec_on else "-nospec"
    if not port_free():
        say(f"port {PORT} busy - refusing (house rule)"); sys.exit(2)
    say(f"=== I0 run {time.strftime('%F %T')} spec_on={spec_on} pid={os.getpid()}")
    cmd = BASE + (SPEC if spec_on else [])
    proc = subprocess.Popen(cmd, stdout=open(f"{OUT}/server{tag}.log", "w"),
                            stderr=subprocess.STDOUT)
    try:
        wait_ready(proc)
        hi = vocab_hi()
        if hi is None:
            say("ABORT: token-array prompts unsupported on this build - redesign needed"); return
        say(f"vocab probe hi={hi}")
        cells = os.environ.get("CELLS", "pp8k,pp117k,pp250k,tg250k,tg8k,inc250k")
        for c in cells.split(","):
            if c == "pp8k":    cell(f"pp8k{tag}", ids_len(8192, hi))
            elif c == "pp117k": cell(f"pp117k{tag}", ids_len(116_984, hi))
            elif c == "pp250k": cell(f"pp250k{tag}", ids_len(251_658, hi))
            elif c == "tg250k": cell(f"tg250k{tag}", ids_len(251_658, hi), n=32)
            elif c == "tg8k":   cell(f"tg8k{tag}", ids_len(8192, hi), n=32)
            elif c == "inc250k":
                if os.environ.get("BAR_CACHE") != "1":
                    say("inc250k skipped: needs BAR_CACHE=1 launch (cache-ram 0 makes it inert)"); continue
                pre = ids_len(251_658 - 4096, hi)
                cell(f"inc250k{tag}", ids_len(4096, hi), n=32, prefix=pre)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        say("server stopped")

main()

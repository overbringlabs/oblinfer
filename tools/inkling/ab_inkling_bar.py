#!/usr/bin/env python3
# inkling bar (I0) v2: llama.cpp rows for INKLING2 on supra. v1 aborted: this build (0.12.042,
# unsloth b12588) returns 400 on token-array /completion prompts (and its set_token_state path
# logs a dspark state-size mismatch even when reached). Redesigned around REAL TEXT cells: a
# corpus is assembled from on-disk docs/code, trimmed to exact token targets THROUGH THE SERVER'S
# OWN /tokenize (calibration cached), so the same text feeds both engines' rows. Flags mirrored
# from /DATA/llm/config.yaml inkling-2-mini-dspark.
# Cells: cold pp {8k,117k,250k}, tg {8k,250k}; spec-ON and spec-OFF launches; incremental turn
# under BAR_CACHE=1 (the serving profile's cache-ram 0 makes caching inert). Medians of 3.
# Artifacts -> /home/tisaak/inkling-bar (DISK; C-20261203-01). Wrap each launch in gpu-run.sh;
# this script never takes the lock itself and refuses a busy port.
import glob, json, os, socket, statistics, subprocess, sys, time, urllib.request

BIN = "/DATA/llm/llama-server_unsloth"
GGUF = "/DATA/llm/Inkling-2-Mini-UD-IQ4_XS.gguf"
DRAFT = "/DATA/llm/dspark-Inkling-2-Mini-Q8_0.gguf"
PORT = int(os.environ.get("BAR_PORT", "10093"))
OUT = os.environ.get("BAR_OUT", "/home/tisaak/inkling-bar")
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/run.log", "a", buffering=1)

SRC = []
for pat in ("/home/tisaak/elixir_llm_benchmarking_reqs.md",
            "/home/tisaak/work/ob-ink-ep/native/src/arch/inkling/**/*.cpp",
            "/home/tisaak/work/ob-ink-ep/native/src/arch/inkling/**/*.h",
            "/home/tisaak/work/ob-ink-ep/native/src/arch/inkling/**/*.cu",
            "/home/tisaak/work/ob-ink-ep/native/README*",
            "/home/tisaak/github/maya-inkling-mini/*.md",
            "/home/tisaak/github/maya-inkling-mini/docs/**/*.md"):
    SRC += sorted(glob.glob(pat, recursive=True))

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
if os.environ.get("BAR_CACHE") == "1":
    BASE[BASE.index("--cache-ram") + 1] = "8192"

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

def build_corpus_text():
    pool, total = [], 0
    for f in SRC:
        try:
            t = open(f, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        pool.append(f"\n// ==== {os.path.basename(f)} ====\n" + t)
        total += len(t)
        if total > 1_600_000:
            break
    return "".join(pool)

def tokenize_len(chunk):
    # /tokenize caps large bodies; chunks used here stay under it
    r = post("/tokenize", {"content": chunk, "add_special": False}, timeout=600)
    return len(r.get("tokens", []))

def calibrate(corpus):
    cache = f"{OUT}/calib.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    n0 = tokenize_len(corpus[:200000])
    ratio = 200000 / max(n0, 1)
    say(f"calib ratio={ratio:.2f} chars/tok (from {n0} tok / 200k chars)")
    out = {}
    for key, target in (("p8k", 8192), ("p117k", 116_984), ("p250k", 251_658)):
        cut = int(target * ratio)
        for _ in range(6):
            got = tokenize_len(corpus[:cut])
            if abs(got - target) <= target * 0.004:
                break
            cut = min(int(cut * target / max(got, 1)), len(corpus))
        out[key] = {"end": cut, "tokens": got}
        say(f"{key}: tokens={got} target={target} chars={cut}")
    json.dump(out, open(cache, "w"), indent=1)
    return out

def cell(name, text, n=1, reps=3, warm=None):
    res = []
    for i in range(reps):
        if warm is not None:
            try:
                post("/completion", {"prompt": warm, "n_predict": 1, "cache_prompt": True},
                     timeout=3600)
            except Exception as e:
                say(f"{name} warm rep{i}: FAIL {e}")
        obj = {"prompt": (warm + text) if warm else text, "n_predict": n,
               "cache_prompt": True if warm else False}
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

def main():
    spec_on = "--nospec" not in sys.argv
    tag = "" if spec_on else "-nospec"
    if not port_free():
        say(f"port {PORT} busy - refusing (house rule)"); sys.exit(2)
    say(f"=== I0v2 {time.strftime('%F %T')} spec_on={spec_on} cache={os.environ.get('BAR_CACHE','0')} pid={os.getpid()}")
    proc = subprocess.Popen(BASE + (SPEC if spec_on else []),
                            stdout=open(f"{OUT}/server{tag}.log", "w"), stderr=subprocess.STDOUT)
    try:
        wait_ready(proc)
        corpus = build_corpus_text()
        cal = calibrate(corpus)
        cells = os.environ.get("CELLS", "pp8k,pp117k,pp250k,tg250k,tg8k,inc250k")
        for c in cells.split(","):
            if c == "pp8k":      cell(f"pp8k{tag}", corpus[:cal["p8k"]["end"]])
            elif c == "pp117k":  cell(f"pp117k{tag}", corpus[:cal["p117k"]["end"]])
            elif c == "pp250k":  cell(f"pp250k{tag}", corpus[:cal["p250k"]["end"]])
            elif c == "tg250k":  cell(f"tg250k{tag}", corpus[:cal["p250k"]["end"]], n=32)
            elif c == "tg8k":    cell(f"tg8k{tag}", corpus[:cal["p8k"]["end"]], n=32)
            elif c == "inc250k":
                if os.environ.get("BAR_CACHE") != "1":
                    say("inc250k skipped: needs BAR_CACHE=1"); continue
                warm = corpus[:cal["p250k"]["end"] - 4096]
                tail = corpus[cal["p250k"]["end"] - 4096:cal["p250k"]["end"]]
                cell(f"inc250k{tag}", tail, n=32, warm=warm)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        say("server stopped")

main()

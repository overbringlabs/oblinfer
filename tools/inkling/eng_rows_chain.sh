#!/bin/bash
# Engine same-text rows vs the measured llama.cpp inkling bar (I0 follow-up) + I1 hop exposure lap.
# Same flags as tools/inkling/ep_verify_sweep.sh FLAGS; same corpus as ab_inkling_bar.py calib.
# Per-run lock (C-20261128-02); waits for lock release AND idle cards; artifacts on DISK.
BAR=/home/tisaak/inkling-bar
BENCH=/home/tisaak/work/ob-ink-ep/native/build/apps/bench/oblinfer-bench
MODEL_DIR=/home/tisaak/work/ob-ink-ep/models/Inkling-2-Mini
FLAGS="--model-dir $MODEL_DIR --second-gpu 1 --expert-split 64 --kv-split --dense-fp8 --kv-fp8 --spec"
cd "$BAR" || exit 1
rm -f ENGROWS-DONE ENGROWS-ABORTED
DEADLINE=$(( $(date +%s) + 21600 ))
idle_gate() {
  while [ "$(date +%s)" -lt $DEADLINE ]; do
    fuser /tmp/supra-gpu.lock >/dev/null 2>&1 && { sleep 60; continue; }
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d ' MiB' | sort -rn | head -1)
    if [ "${m:-99999}" -lt 1500 ]; then return 0; fi
    sleep 60
  done
  echo "idle gate timeout" > ENGROWS-ABORTED; exit 1
}
python3 make_engine_jsonl.py || { echo "jsonl build failed" > ENGROWS-ABORTED; exit 1; }
idle_gate
timeout 1500 /tmp/gpu-run.sh "$BENCH" $FLAGS --max-ctx 262144 --forced engine_rows.jsonl > eng_forced.log 2>&1
echo "A_RC=$?" >> eng_forced.log
idle_gate
timeout 1500 /tmp/gpu-run.sh "$BENCH" $FLAGS --max-ctx 262144 --forced engine_rows.jsonl --forced-free 20261203 > eng_free.log 2>&1
echo "B_RC=$?" >> eng_free.log
idle_gate
# synthetic control: reproduce the banked rows (2722 pp / 316.3 tg @250k, 3190 @3072) as sanity
timeout 1500 /tmp/gpu-run.sh "$BENCH" $FLAGS --max-ctx 262144 --long-prompt 250000 --tokens 64 --runs 1 > eng_synth250.log 2>&1
echo "C1_RC=$?" >> eng_synth250.log
idle_gate
timeout 900 /tmp/gpu-run.sh "$BENCH" $FLAGS --max-ctx 8192 --long-prompt 3072 --tokens 64 --runs 1 > eng_synth3k.log 2>&1
echo "C2_RC=$?" >> eng_synth3k.log
idle_gate
# I1 exposure lap: hop share at parts=8 (today's default). Full-process capture (model load runs
# ~160 s first); the hop copies are identified afterward by their exact 113,246,208 B signature.
timeout 1200 /tmp/gpu-run.sh nsys profile -d 420 --force-overwrite=true -o "$BAR/hop8" \
  "$BENCH" $FLAGS --max-ctx 8192 --long-prompt 3072 --tokens 8 > eng_nsys.log 2>&1
echo "D_RC=$?" >> eng_nsys.log
nsys stats --report cuda_gpu_mem_time_sum "$BAR/hop8.nsys-rep" > eng_nsys_stats.log 2>&1 || \
  nsys stats --report cuda_gpu_mem_time_sum "$BAR/hop8.qdrep" >> eng_nsys_stats.log 2>&1
echo "NSYS_RC=$?" >> eng_nsys_stats.log
echo DONE > ENGROWS-DONE

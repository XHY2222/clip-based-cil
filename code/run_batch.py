#!/usr/bin/env python3
"""Run a list of experiment commands in parallel on all visible GPUs (one process per GPU slot).
usage: python3 code/run_batch.py <cmdfile> [--per_gpu 4]
Each non-empty line in cmdfile: <out_json_path> <args to cil_frozen.py...>; skipped if out exists."""
import os, subprocess, sys, time, shlex
cmdfile = sys.argv[1]
per_gpu = int(sys.argv[sys.argv.index("--per_gpu") + 1]) if "--per_gpu" in sys.argv else 4
script = sys.argv[sys.argv.index("--script") + 1] if "--script" in sys.argv else "code/cil_frozen.py"
try:
    ngpu = len(subprocess.check_output(["nvidia-smi", "-L"]).decode().strip().splitlines())
except Exception:
    ngpu = 0
slots = [str(g) for g in range(max(ngpu, 1)) for _ in range(per_gpu)]
jobs = []
for line in open(cmdfile):
    line = line.strip()
    if not line or line.startswith("#"): continue
    out, rest = line.split(None, 1)
    if os.path.exists(out): continue
    jobs.append((out, rest))
print(f"{len(jobs)} jobs, {len(slots)} slots", flush=True)
running = {}
while jobs or running:
    for s in list(running):
        p, out = running[s]
        if p.poll() is not None:
            print(f"done rc={p.returncode} {out}", flush=True); del running[s]
    for s in range(len(slots)):
        if s not in running and jobs:
            out, rest = jobs.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[s], OMP_NUM_THREADS="2")
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            logf = open(out.replace(".json", ".log"), "w")
            p = subprocess.Popen((f"python3 -W ignore {script} {rest} --out {out}" if "--no_threads" in sys.argv else f"python3 -W ignore {script} {rest} --threads 2 --out {out}"), shell=True,
                                 env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[s] = (p, out)
    time.sleep(2)
print("ALL DONE", flush=True)

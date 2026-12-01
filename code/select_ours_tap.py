"""Pre-registered selection: pick ONE config per (dataset, budget) by validation FINAL accuracy
(ties -> validation average accuracy) among val2_* runs; then read the same key from the test run.
usage: python3 code/select_ours_tap.py [--test]"""
import json, glob, os, sys
R = "/user/xiaohuiyu/clip-based-cil/results/ours_tap"
TAP = {"cifar224": (84.15, 89.844), "imagenetr": (83.05, 88.064)}  # paper b0 (final, avg); our repro in results/tap
sel = {}
for ds in ["cifar224", "imagenetr"]:
    PFX = next((a.split("=")[1] for a in sys.argv if a.startswith("--prefix=")), "val3")
    runs = sorted(glob.glob(f"{R}/{PFX}_{ds}_*.json"))
    if not runs: continue
    for B in ["2048", "4096", "8192", "full"]:
        best = None
        for f in runs:
            j = json.load(open(f)); S = j["summary"]; n = os.path.basename(f)[len(f"{PFX}_{ds}_"):-5]
            for k in S:
                if k.startswith(f"B{B}_") and "_g" in k:
                    sc = (round(S[k]["final"], 2), S[k]["avg"])
                    if best is None or sc > best[0]: best = (sc, n, k, j["bytes"][B])
        sel[(ds, B)] = best
        print(f"{ds:9s} B={B:5s} ({best[3]:.0f} B/cls)  prompt={best[1]:10s} key={best[2]:32s} val final={best[0][0]:.2f} avg={best[0][1]:.2f}")
json.dump({f"{k[0]}|{k[1]}": {"prompt": v[1], "key": v[2], "val_final": v[0][0], "val_avg": v[0][1]} for k, v in sel.items()},
          open(f"{R}/selection.json", "w"), indent=1)
if "--test" in sys.argv:
    for (ds, B), v in sel.items():
        f = f"{R}/test_{ds}_{v[1]}.json"
        if not os.path.exists(f): print("missing", f); continue
        j = json.load(open(f)); S = j["summary"][v[2]]
        tapf = json.load(open(f"/user/xiaohuiyu/clip-based-cil/results/tap/b0/{ds}.json"))
        print(f"TEST {ds:9s} B={B:5s} ({j['bytes'][B]:.0f} B/cls) ours final={S['final']:.2f} avg={S['avg']:.2f} | "
              f"TAP(repro) final={tapf['final_accuracy']:.2f} avg={tapf['average_accuracy']:.2f}")

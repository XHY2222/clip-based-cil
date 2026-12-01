import json, glob, os, sys, re
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{d}/*.json")):
    j = json.load(open(f)); s = j["summary"]; n = os.path.basename(f)[:-5]
    lin, q = s["beta1.0"], s.get("qda0.2", {})
    fu = max(s[k]["final"] for k in s if k.startswith("beta"))
    al = j.get("alloc_stats", {})
    rows.append((n, j["bytes_per_class"], lin["final"]*100, lin["avg_inc"]*100, lin["forgetting"]*100,
                 q.get("final", 0)*100, q.get("avg_inc", 0)*100, q.get("forgetting", 0)*100, fu*100,
                 al.get("r_mean", ""), al.get("b_hist", ""), j["time"]["compress_s"] + j["time"]["train_s"]))
def key(r):
    m = re.search(r"_B(\d+)", r[0]); return (int(m.group(1)) if m else 0, r[0])
print(f"{'run':26s} {'B/cls':>8s} | {'lin_fin':>7s} {'lin_avg':>7s} {'lin_fgt':>7s} | {'qda_fin':>7s} {'qda_avg':>7s} {'qda_fgt':>7s} | {'bestfuse':>8s} | r_mean bits time")
for r in sorted(rows, key=key):
    print(f"{r[0]:26s} {r[1]:8.0f} | {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.2f} | {r[5]:7.2f} {r[6]:7.2f} {r[7]:7.2f} | {r[8]:8.2f} | {r[9] if r[9]=='' else round(r[9],1)} {r[10]} {r[11]:.0f}s")

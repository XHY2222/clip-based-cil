import json, glob, os, re, sys, statistics as st
d = sys.argv[1]
G = {}
for f in glob.glob(f"{d}/*.json"):
    n = re.sub(r"_s\d+$", "", os.path.basename(f)[:-5]); j = json.load(open(f)); s = j["summary"]
    G.setdefault(n, []).append((j["bytes_per_class"], s["beta1.0"]["final"]*100, s["beta1.0"]["avg_inc"]*100,
                               s["beta1.0"]["forgetting"]*100, s["qda0.2"]["final"]*100,
                               max(s[k]["final"] for k in s if k.startswith("beta"))*100, s["beta0.9"]["final"]*100,
                               j["time"]["compress_s"]))
def key(n):
    m = re.search(r"_B(\d+)", n); return (int(m.group(1)) if m else 0, n)
M = lambda v: st.mean(v); S = lambda v: st.stdev(v) if len(v) > 1 else 0
print(f"{'config':24s} n  B/cls   | lin_final     lin_avg  fgt  | qda   | fuse0.9 | comp_s")
out = {}
for n in sorted(G, key=key):
    v = G[n]; c = list(zip(*v))
    out[n] = {"bytes": M(c[0]), "lin": M(c[1]), "lin_sd": S(c[1]), "avg": M(c[2]), "fgt": M(c[3]), "qda": M(c[4]), "fuse09": M(c[6])}
    print(f"{n:24s} {len(v)} {M(c[0]):7.0f} | {M(c[1]):6.2f}±{S(c[1]):.2f}  {M(c[2]):6.2f} {M(c[3]):5.2f} | {M(c[4]):5.2f} | {M(c[6]):6.2f}  | {M(c[7]):.1f}")
json.dump(out, open(f"{d}/_agg.json", "w"), indent=1)

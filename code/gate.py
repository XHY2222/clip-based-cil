"""Section 6.1 gate experiment + 6.4 theory checks on frozen CLIP features.

(1) Principal angles between visual Fisher/LDA discriminative subspace and text-difference
    subspace per class (K nearest text neighbours). Also random-subspace baseline.
(2) Spectrum statistics of per-class covariances (effective rank, energy captured by top-r).
(3) Prop.1 tightness: bound D_c(r,b) / exact weighted W2^2 for several (r,b).
(4) Greedy vs exhaustive allocation on 5 classes, ranks 1..6.
(5) Energy of class covariance along discriminative directions vs top PCs.
"""
import sys, os, json, itertools, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from drd import *
import argparse
p = argparse.ArgumentParser(); p.add_argument("--dataset", default="cifar100"); p.add_argument("--K", type=int, default=10)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = torch.load(f"{FEAT_DIR}/{a.dataset}_clip_vitb16.pt")
X = F.normalize(D["train"]["x"].double(), dim=-1); Y = D["train"]["y"]
T = D["text"].double(); C = T.shape[0]; d = X.shape[1]
cls = list(range(C))
mus, covs, ns = class_stats(X, Y, cls)
M = torch.stack([mus[c] for c in cls])
Sw = sum(covs[c] * (ns[c] - 1) for c in cls) / sum(ns[c] - 1 for c in cls)
Swi = torch.linalg.inv(Sw + 1e-4 * Sw.trace() / d * torch.eye(d, dtype=Sw.dtype))
out = {}

# (1) principal angles
def orth(V):
    Q, _ = torch.linalg.qr(V.t()); return Q  # d x k
g = torch.Generator().manual_seed(0)
ang_med, ang_first, rnd_med, ang_raw_med = [], [], [], []
for c in cls:
    sims = T @ T[c]; sims[c] = -9
    nb = sims.topk(a.K).indices
    Qv = orth(torch.stack([Swi @ (mus[c] - mus[k]) for k in nb.tolist()]))
    Qr = orth(torch.stack([(mus[c] - mus[k]) for k in nb.tolist()]))      # raw mean difference (no Sw^-1)
    Qt = orth(T[c][None] - T[nb])
    Qrand = orth(torch.randn(a.K, d, generator=g, dtype=torch.float64))
    def angles(A, B):
        s = torch.linalg.svdvals(A.t() @ B).clamp(-1, 1)
        return torch.rad2deg(torch.arccos(s))
    th = angles(Qv, Qt); ang_med.append(th.median().item()); ang_first.append(th[0].item())
    ang_raw_med.append(angles(Qr, Qt).median().item())
    rnd_med.append(angles(Qv, Qrand).median().item())
med = lambda v: sorted(v)[len(v) // 2]
out["principal_angles"] = {"median_of_median_angle_LDA_vs_text": med(ang_med),
                           "median_first_angle_LDA_vs_text": med(ang_first),
                           "median_of_median_angle_meandiff_vs_text": med(ang_raw_med),
                           "median_of_median_angle_LDA_vs_random": med(rnd_med),
                           "gate_pass(<=60deg)": med(ang_med) <= 60}
print(json.dumps(out["principal_angles"]), flush=True)

# (2) spectra
er, top = [], {r: [] for r in [1, 4, 8, 16, 32, 64]}
for c in cls:
    e = torch.linalg.eigvalsh(covs[c]).flip(0).clamp_min(0)
    er.append((e.sum() ** 2 / (e ** 2).sum()).item())
    for r in top: top[r].append((e[:r].sum() / e.sum()).item())
out["spectrum"] = {"eff_rank_median": med(er), "eff_rank_min": min(er), "eff_rank_max": max(er),
                   **{f"energy_top{r}_median": med(v) for r, v in top.items()},
                   "trace_median": med([covs[c].trace().item() for c in cls]),
                   "mean_norm": med([mus[c].norm().item() for c in cls])}
print(json.dumps(out["spectrum"]), flush=True)

# (5) energy along discriminative directions: fraction of var along u_ck vs avg direction
fr = []
for c in cls:
    U, pi = text_weight_dirs(T, c, cls, a.K, 10.0)
    var_u = (U @ covs[c] @ U.t()).diagonal()
    fr.append((var_u.mean() / (covs[c].trace() / d)).item())
out["var_along_text_dirs_over_avg_median"] = med(fr)
print("var along text dirs / avg var:", med(fr), flush=True)

# (3) Prop.1 tightness on 20 classes
rows = []
for c in cls[:20]:
    for alpha in [0.0, 10.0]:
        U, pi = text_weight_dirs(T, c, cls, a.K, 10.0)
        W = weight_matrix(d, U, pi, alpha)
        L, lam, Wh = weighted_factor(covs[c], W)
        eps = 1e-4
        S = covs[c] + eps * torch.eye(d, dtype=torch.float64)
        g_ = distortion_grid(mus[c], covs[c], L, lam, Wh, [1, 4, 16, 64], [2, 4, 8], resid=False)
        for (r, b), (R, Dv) in g_.items():
            cc = compress_lowrank(mus[c], covs[c], L, lam, r, b, resid=False, eps_global=eps)
            w2 = w2_gauss(mus[c], S, cc.mu, cc.cov(), Wh)
            rows.append({"c": c, "alpha": alpha, "r": r, "b": b, "bound": Dv, "w2": w2, "ratio": Dv / max(w2, 1e-15)})
rat = {}
for r_ in rows: rat.setdefault((r_["alpha"], r_["r"], r_["b"]), []).append(r_["ratio"])
out["prop1_ratio_median"] = {f"a{k[0]}_r{k[1]}_b{k[2]}": med(v) for k, v in sorted(rat.items())}
print(json.dumps(out["prop1_ratio_median"]), flush=True)

# (4) greedy vs exhaustive: 5 classes, ranks 1..6, bits {2,4,8}
res4 = []
for trial in range(5):
    cs = cls[trial * 5:(trial + 1) * 5]
    grids = {}
    for c in cs:
        L, lam, Wh = weighted_factor(covs[c], torch.eye(d, dtype=torch.float64))
        g_ = distortion_grid(mus[c], covs[c], L, lam, Wh, list(range(1, 7)), [2, 4, 8], resid=True)
        grids[c] = [(R, Dv, cfg) for cfg, (R, Dv) in g_.items()]
    for budget_cls in [1024, 1536, 2048, 3072]:
        Bb = budget_cls * 8 * len(cs)
        al, used = greedy_allocate(grids, Bb)
        dg = sum(dict((cfg, Dv) for _, Dv, cfg in grids[c])[al[c]] for c in cs)
        best = math.inf
        def pareto(pts):
            pts = sorted(pts, key=lambda q: (q[0], q[1])); o = []
            for q in pts:
                if not o or q[1] < o[-1][1]: o.append(q)
            return o
        for combo in itertools.product(*[pareto(grids[c]) for c in cs]):
            if sum(p_[0] for p_ in combo) <= Bb:
                best = min(best, sum(p_[1] for p_ in combo))
        res4.append({"trial": trial, "budget": budget_cls, "greedy": dg, "opt": best, "ratio": dg / best})
out["greedy_vs_opt"] = res4
print("greedy/opt ratios:", [round(r["ratio"], 4) for r in res4], flush=True)
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(out, open(f"{ROOT}/results/gate_{a.dataset}.json", "w"), indent=1)

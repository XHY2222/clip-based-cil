"""Frozen-feature class-incremental learning with compressed Gaussian statistics.

Protocol (Frozen Feature Setting, proposal 6.1):
  * CLIP ViT-B/16 image encoder frozen; features L2-normalised.
  * Classes split into T tasks (class order: torch.randperm seed 1993).
  * After task t, statistics of the NEW classes are computed from their real training
    features and compressed under the byte budget; the raw data are then discarded.
  * Classifier: linear head re-trained at every task on pseudo-features sampled from the
    (compressed) Gaussians of ALL seen classes (SLCA "classifier alignment" style), fused with
    the CLIP zero-shot text head:  s = (1-beta) log p_text + beta log p_lin.
    Also reports a Gaussian Bayes (QDA) classifier computed directly from compressed stats.
  * No task id at test time.

Methods (--method):
  full     : FP32 mean + FP32 full covariance (upper bound)
  diag     : FP32 mean + FP16 diagonal variance... (precision via --diag_bits)
  mean     : quantised mean + per-class isotropic variance (fp16)
  shared   : per-class quantised mean + one shared FP32 full covariance (amortised bytes)
  uniform  : uniform rank r / bit-width b for every class (max feasible r under budget)
  drd      : convex-hull greedy allocation of (r_c, b_c) under the total budget,
             weighted by text-prior W_c (alpha>0) or isotropic (alpha=0)
"""
import argparse, json, os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from drd import *

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="cifar100")
p.add_argument("--tasks", type=int, default=10)
p.add_argument("--method", default="drd")
p.add_argument("--budget", type=float, default=2048, help="bytes per class (average)")
p.add_argument("--bits", default="2,3,4,6,8")
p.add_argument("--b_fixed", type=int, default=0, help="uniform/drd: restrict to this bit-width")
p.add_argument("--r_fixed", type=int, default=0, help="drd: restrict rank (vary bits only)")
p.add_argument("--rmax", type=int, default=256)
p.add_argument("--b_mu", type=int, default=8)
p.add_argument("--mu_out", type=int, default=0, help="store k largest |mu| entries in fp16")
p.add_argument("--rot", type=int, default=0, help="shared random orthogonal rotation of feature space (seed-regenerable, 0 bytes)")
p.add_argument("--qrot", type=int, default=0, help="rotate only inside quantisation (feature basis unchanged)")
p.add_argument("--fill", type=int, default=1, help="greedy leftover-budget fill pass")
p.add_argument("--alpha", type=float, default=0.0)
p.add_argument("--K", type=int, default=10)
p.add_argument("--tau", type=float, default=10.0)
p.add_argument("--wdir", default="text", choices=["text", "lda", "meandiff"])
p.add_argument("--alloc_scope", default="task", choices=["task", "class"],
               help="task: greedy over the new classes of the task with budget n_new*B; class: per-class budget B")
p.add_argument("--resid", type=int, default=1, help="store per-class isotropic residual variance")
p.add_argument("--eps", type=float, default=0.0, help="global isotropic eps when resid=0")
p.add_argument("--shrink", type=float, default=0.0, help="shrinkage added to empirical cov (x mean var)")
p.add_argument("--beta", default="0,0.5,0.7,0.8,0.9,1.0")
p.add_argument("--n_pseudo", type=int, default=256, help="pseudo samples / class / epoch")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--qda", type=int, default=1)
p.add_argument("--qda_shrinks", default="0,0.01,0.05,0.2,0.5", help="S <- (1-g) S + g tr(S)/d I at QDA time (same for all methods)")
p.add_argument("--renorm", type=int, default=0, help="L2-normalise pseudo features before training the head")
p.add_argument("--logit_scale", type=float, default=1.0)
p.add_argument("--seed", type=int, default=1993)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--out", default="")
p.add_argument("--tag", default="")
a = p.parse_args()
torch.set_num_threads(a.threads)
set_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

D = torch.load(f"{FEAT_DIR}/{a.dataset}_clip_vitb16.pt")
Xtr, Ytr = F.normalize(D["train"]["x"].float(), dim=-1), D["train"]["y"]
Xte, Yte = F.normalize(D["test"]["x"].float(), dim=-1), D["test"]["y"]
TXT = D["text"].float()
C = len(D["names"]); d = Xtr.shape[1]
import drd as _drd; _drd.MU_OUT = a.mu_out
if a.qrot:
    _drd.QROT, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(12345), dtype=torch.float64))
if a.rot:
    Rm, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(12345)))
    Xtr, Xte, TXT = Xtr @ Rm, Xte @ Rm, TXT @ Rm   # orthogonal: cosines / linear heads / QDA unchanged for exact stats
order = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_orders.json")))[a.dataset]  # C3Box order (np seed 1993)
per = C // a.tasks
task_cls = [order[i * per:(i + 1) * per] for i in range(a.tasks)]
bits = [int(b) for b in a.bits.split(",")]
if a.b_fixed: bits = [a.b_fixed]
betas = [float(b) for b in a.beta.split(",")]
B_bits = a.budget * 8

store = {}          # c -> CompressedClass
info = {}           # c -> dict of diagnostics
shared_cov = None
t_compress = 0.0; t_train = 0.0
log = {"args": vars(a), "tasks": []}
acc_matrix = []     # acc_matrix[t][j] accuracy on task j classes after task t (beta = best-by-default)


def build_W(c, seen, mus=None, Swi=None):
    if a.alpha == 0:
        return torch.eye(d, dtype=torch.float64)
    if a.wdir == "text":
        U, pi = text_weight_dirs(TXT.double(), c, seen, a.K, a.tau)
    else:  # visual directions: neighbours chosen by text similarity, direction from (stored) means
        allmu = {k: store[k].mu.double() for k in store}; allmu.update({k: v.double() for k, v in mus.items()})
        others = [k for k in seen if k != c]
        sims = torch.stack([TXT[k] for k in others]) @ TXT[c]
        top = sims.topk(min(a.K, len(others))).indices.tolist()
        nb = [others[i] for i in top]
        V = torch.stack([allmu[c] - allmu[k] for k in nb])
        if a.wdir == "lda": V = V @ Swi
        U = F.normalize(V, dim=-1).double()
        pi = torch.softmax(a.tau * sims[top].double(), 0)
    return weight_matrix(d, U, pi, a.alpha)


for t in range(a.tasks):
    new = task_cls[t]
    seen = sum(task_cls[:t + 1], [])
    t0 = time.time()
    mus, covs, ns = class_stats(Xtr, Ytr, new)
    if a.shrink > 0:
        for c in new:
            covs[c] = covs[c] + a.shrink * covs[c].trace() / d * torch.eye(d, dtype=covs[c].dtype)
    if a.method == "full":
        for c in new:
            store[c] = CompressedClass(mus[c], covs[c], 0.0, 32 * d + 32 * d * (d + 1) // 2, d, 32, "full")
    elif a.method == "diag":
        for c in new:
            store[c] = CompressedClass(mus[c].float().double(), None, 0.0, 32 * d + 32 * d, 0, 32, "diag",
                                       var=covs[c].diag().clamp_min(1e-8))
    elif a.method == "mean":
        for c in new:
            store[c] = compress_lowrank(mus[c], covs[c], None, None, 0, 8, a.b_mu, True)
    elif a.method == "shared":
        # shared covariance pooled over classes seen so far (estimated from first task's real data and
        # updated with each new task's real data -- only the shared matrix is stored).
        pooled = sum(covs[c] * (ns[c] - 1) for c in new)
        nn_ = sum(ns[c] - 1 for c in new)
        if shared_cov is None:
            shared_cov = [pooled, nn_]
        else:
            shared_cov = [shared_cov[0] + pooled, shared_cov[1] + nn_]
        S = shared_cov[0] / shared_cov[1]
        for c in new:
            mu_q = quant_sym(mus[c][:, None], a.b_mu, dim=0)[:, 0]
            store[c] = CompressedClass(mu_q, None, 0.0, d * a.b_mu + 48, 0, 0, "shared")
        for c in seen:
            store[c].kind = "full"; store[c].L = S  # all classes use current shared cov
        shared_bits = 32 * d * (d + 1) // 2
    else:  # lowrank family: uniform / drd
        grids, facs = {}, {}
        Swi = None
        if a.alpha > 0 and a.wdir == "lda":  # pooled within-class cov of the current task's real data
            Sw = sum(covs[c] for c in new) / len(new)
            Swi = torch.linalg.inv(Sw + 1e-3 * Sw.trace() / d * torch.eye(d, dtype=Sw.dtype))
        for c in new:
            W = build_W(c, seen, mus, Swi)
            L, lam, Wh = weighted_factor(covs[c], W)
            ranks = list(range(0, min(a.rmax, d) + 1)) if not a.r_fixed else [0, a.r_fixed]
            g = distortion_grid(mus[c], covs[c], L, lam, Wh, ranks, bits, a.b_mu, bool(a.resid), a.eps)
            grids[c] = [(R, Dv, cfg) for cfg, (R, Dv) in g.items()]
            facs[c] = (L, lam, Wh, W)
        if a.method == "ufill":
            # byte-matched uniform: fixed b (best total D), ranks r or r+1 so the task uses its full budget
            best = None
            for b in bits:
                tot = B_bits * len(new)
                r0 = max([r for r in range(0, min(a.rmax, d)) if rate_bits(d, r, b, a.b_mu, bool(a.resid)) * len(new) <= tot] or [0])
                left = tot - rate_bits(d, r0, b, a.b_mu, bool(a.resid)) * len(new)
                extra = int(left // (d * b + B_SCALE))
                al = {c: (r0 + (1 if i < extra else 0), b) for i, c in enumerate(new)}
                Dt = sum(dict(((cfg), Dv) for _, Dv, cfg in grids[c])[al[c]] for c in new)
                if best is None or Dt < best[0]: best = (Dt, al)
            alloc = best[1]
        elif a.method == "uniform":
            # max rank for each bit-width under per-class budget; choose b minimising total distortion
            best = None
            for b in bits:
                rs = [r for r in range(0, min(a.rmax, d) + 1) if rate_bits(d, r, b, a.b_mu, bool(a.resid)) <= B_bits]
                if not rs: continue
                r = max(rs)
                Dt = sum(dict(((cfg), Dv) for _, Dv, cfg in grids[c])[(r, b)] for c in new)
                if best is None or Dt < best[0]: best = (Dt, r, b)
            alloc = {c: (best[1], best[2]) for c in new}
        else:
            if a.alloc_scope == "task":
                alloc, used = greedy_allocate(grids, B_bits * len(new), fill=bool(a.fill))
            else:
                alloc = {}
                for c in new:
                    al, _ = greedy_allocate({c: grids[c]}, B_bits, fill=bool(a.fill)); alloc[c] = al[c]
        for c in new:
            r, b = alloc[c]
            L, lam, Wh, W = facs[c]
            store[c] = compress_lowrank(mus[c], covs[c], L, lam, r, b, a.b_mu, bool(a.resid), a.eps)
            Dc = dict(((cfg), Dv) for _, Dv, cfg in grids[c])[(r, b)]
            info[c] = {"r": r, "b": b, "D": Dc, "bits": store[c].bits}
    t_compress += time.time() - t0

    # ------------------------------------------------------------------ classifier
    t1 = time.time()
    idx = {c: i for i, c in enumerate(seen)}
    gen = torch.Generator().manual_seed(a.seed + t)
    head = torch.nn.Linear(d, len(seen)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        xs = torch.cat([store[c].sample(a.n_pseudo, gen) for c in seen]).to(dev)
        if a.renorm: xs = F.normalize(xs, dim=-1)
        ys = torch.cat([torch.full((a.n_pseudo,), idx[c]) for c in seen]).to(dev)
        perm = torch.randperm(len(xs), generator=gen).to(dev)
        for i in range(0, len(xs), 512):
            j = perm[i:i + 512]
            loss = F.cross_entropy(head(xs[j]) * a.logit_scale, ys[j])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    t_train += time.time() - t1

    # ------------------------------------------------------------------ evaluation
    mask = torch.isin(Yte, torch.tensor(seen))
    xt, yt = Xte[mask], Yte[mask]
    yi = torch.tensor([idx[c] for c in yt.tolist()])
    with torch.no_grad():
        lp_lin = F.log_softmax(a.logit_scale * head(xt.to(dev)).cpu(), -1)
        lp_txt = F.log_softmax(100.0 * xt @ TXT[seen].t(), -1)
        res = {}
        for bt in betas:
            pred = ((1 - bt) * lp_txt + bt * lp_lin).argmax(1)
            res[f"beta{bt}"] = (pred == yi).float().mean().item()
            # per-task accuracy
            res[f"beta{bt}_per_task"] = [((pred == yi)[torch.isin(yt, torch.tensor(task_cls[j]))]).float().mean().item()
                                         for j in range(t + 1)]
        if a.qda:
            xtd = xt.double().to(dev)
            for g in [float(v) for v in a.qda_shrinks.split(",")]:
                scores = torch.empty(len(xt), len(seen))
                for c in seen:
                    S = store[c].cov().double().to(dev)
                    tr = S.trace() / d
                    S = (1 - g) * S + (g * tr + 1e-6 * tr.clamp_min(1e-8)) * torch.eye(d, dtype=S.dtype, device=dev)
                    Lc, info_ = torch.linalg.cholesky_ex(S); jit = 1e-6
                    if not torch.isfinite(S).all(): raise RuntimeError(f"non-finite covariance for class {c}")
                    while info_.item() != 0:
                        jit *= 10
                        Lc, info_ = torch.linalg.cholesky_ex(S + jit * tr.clamp_min(1e-8) * torch.eye(d, dtype=S.dtype, device=dev))
                    z = torch.linalg.solve_triangular(Lc, (xtd - store[c].mu.double().to(dev)).t(), upper=False)
                    scores[:, idx[c]] = (-0.5 * (z ** 2).sum(0) - torch.log(Lc.diagonal()).sum()).float().cpu()
                pq_ = scores.argmax(1)
                res[f"qda{g}"] = (pq_ == yi).float().mean().item()
                res[f"qda{g}_per_task"] = [((pq_ == yi)[torch.isin(yt, torch.tensor(task_cls[j]))]).float().mean().item()
                                           for j in range(t + 1)]
    tot_bits = sum(store[c].bits for c in seen)
    if a.method == "shared": tot_bits += shared_bits
    res["bytes_per_class"] = tot_bits / 8 / len(seen)
    res["n_seen"] = len(seen)
    log["tasks"].append(res)
    print(f"[t{t}] seen={len(seen)} B/cls={res['bytes_per_class']:.0f} "
          + " ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float) and k != "bytes_per_class"),
          flush=True)


# ---------------------------------------------------------------------- summary metrics
def summarize(key):
    accs = [r[key] for r in log["tasks"]]
    pt = [r[key + "_per_task"] for r in log["tasks"]] if key + "_per_task" in log["tasks"][0] else None
    out = {"final": accs[-1], "avg_inc": sum(accs) / len(accs)}
    if pt:
        T = len(pt)
        fg = [max(pt[i][j] for i in range(j, T - 1)) - pt[T - 1][j] for j in range(T - 1)]
        out["forgetting"] = sum(fg) / len(fg)
    return out


log["summary"] = {k: summarize(k) for k in log["tasks"][-1] if not k.endswith("per_task")
                  and isinstance(log["tasks"][-1][k], float) and k not in ("bytes_per_class",)}
log["bytes_per_class"] = log["tasks"][-1]["bytes_per_class"]
log["time"] = {"compress_s": t_compress, "train_s": t_train}
if info:
    log["alloc"] = {str(c): v for c, v in info.items()}
    rs = [v["r"] for v in info.values()]; bs = [v["b"] for v in info.values()]
    log["alloc_stats"] = {"r_mean": sum(rs) / len(rs), "r_min": min(rs), "r_max": max(rs),
                          "b_hist": {b: bs.count(b) for b in sorted(set(bs))}}
print(json.dumps({k: v for k, v in log.items() if k in ("summary", "bytes_per_class", "time", "alloc_stats")}))
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(log, open(a.out, "w"), indent=1)

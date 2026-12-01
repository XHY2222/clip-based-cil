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
p.add_argument("--n_per_class", type=int, default=0, help="DIAGNOSTIC: keep only n training samples per class (after the val split), seed 7")
p.add_argument("--resid_shape", default="iso", choices=["iso", "shared"], help="low-rank residual: eps*I or rho*S_shared (same 16 bits/class)")
p.add_argument("--shared_rank", type=int, default=32, help="S_shared stored fp16 rank-k + fp16 diag; bytes amortised over all C classes and charged to the per-class budget")
p.add_argument("--oracle", default="", choices=["", "exact_mu", "qmu_fullcov"], help="DIAGNOSTIC only (offline, uses exact stats): exact_mu = compressed cov + exact mean; qmu_fullcov = full cov + b_mu-quantised mean. Bytes reported are nominal.")
p.add_argument("--mu_out", type=int, default=0, help="store k largest |mu| entries in fp16")
p.add_argument("--rot", type=int, default=0, help="shared random orthogonal rotation of feature space (seed-regenerable, 0 bytes)")
p.add_argument("--qrot", type=int, default=0, help="rotate only inside quantisation (feature basis unchanged)")
p.add_argument("--fill", type=int, default=1, help="greedy leftover-budget fill pass")
p.add_argument("--alpha", type=float, default=0.0)
p.add_argument("--K", type=int, default=10)
p.add_argument("--tau", type=float, default=10.0)
p.add_argument("--wdir", default="text", choices=["text", "lda", "meandiff", "head"])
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
# ---- route-correction additions (original D-RD pseudo-feature-replay study)
p.add_argument("--feat", default="clip_vitb16", help="feature file suffix: features/{dataset}_{feat}.pt (laion_tap = TAP splits)")
p.add_argument("--identity_order", type=int, default=0, help="labels are already incremental ids (TAP features)")
p.add_argument("--val", type=int, default=0, help="hold out 10%% of each class's train features (seed 0) as the evaluation set")
p.add_argument("--new_real", type=int, default=1, help="head trained on REAL current-task features + pseudo-features of OLD classes")
p.add_argument("--alloc_obj", default="dist", choices=["dist", "risk"],
               help="risk: minimise sum_c L_c*sqrt(D_c), L_c = max_k ||W_c^{-1/2}(w_k-w_c)|| from a probe linear head")
p.add_argument("--probe_epochs", type=int, default=30)
p.add_argument('--val_seed', type=int, default=0)
a = p.parse_args()
torch.set_num_threads(a.threads)
set_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

D = torch.load(f"{FEAT_DIR}/{a.dataset}_{a.feat}.pt")
Xtr, Ytr = F.normalize(D["train"]["x"].float(), dim=-1), D["train"]["y"].long()
Xte, Yte = F.normalize(D["test"]["x"].float(), dim=-1), D["test"]["y"].long()
if a.val:
    g_ = torch.Generator().manual_seed(a.val_seed); tr_i, va_i = [], []
    for c_ in range(len(D["names"])):
        ix = (Ytr == c_).nonzero().flatten(); ix = ix[torch.randperm(len(ix), generator=g_)]
        k_ = max(1, int(round(0.1 * len(ix)))); va_i += ix[:k_].tolist(); tr_i += ix[k_:].tolist()
    Xte, Yte = Xtr[va_i], Ytr[va_i]; Xtr, Ytr = Xtr[tr_i], Ytr[tr_i]
if a.n_per_class > 0:
    g7 = torch.Generator().manual_seed(7); keep = []
    for c_ in range(len(D["names"])):
        ix = (Ytr == c_).nonzero().flatten(); keep += ix[torch.randperm(len(ix), generator=g7)[:a.n_per_class]].tolist()
    keep = torch.tensor(sorted(keep)); Xtr, Ytr = Xtr[keep], Ytr[keep]
TXT = D["text"].float()
C = len(D["names"]); d = Xtr.shape[1]
import drd as _drd; _drd.MU_OUT = a.mu_out
if a.qrot:
    _drd.QROT, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(12345), dtype=torch.float64))
if a.rot:
    Rm, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(12345)))
    Xtr, Xte, TXT = Xtr @ Rm, Xte @ Rm, TXT @ Rm   # orthogonal: cosines / linear heads / QDA unchanged for exact stats
order = list(range(len(D["names"]))) if a.identity_order else \
    json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_orders.json")))[a.dataset]
per = C // a.tasks
task_cls = [order[i * per:(i + 1) * per] for i in range(a.tasks)]
bits = [int(b) for b in a.bits.split(",")]
if a.b_fixed: bits = [a.b_fixed]
betas = [float(b) for b in a.beta.split(",")]
B_bits = a.budget * 8
SH = {"S": None, "n": 0, "chol": None}
SH_BITS = 16 * (d * a.shared_rank + d) if a.resid_shape == "shared" else 0
B_bits = B_bits - SH_BITS / C   # byte-matched: final bytes/class (incl. amortised S_shared) == budget


def compress_shared_cov(S):
    e, U = torch.linalg.eigh(S); e = e.flip(0); U = U.flip(1); k = a.shared_rank
    Lk = (U[:, :k] * e[:k].clamp_min(0).sqrt()).half().double()
    dg = (S - Lk @ Lk.t()).diag().clamp_min(1e-8).half().double()
    return Lk @ Lk.t() + torch.diag(dg)


class SharedResidClass(CompressedClass):
    """rank-r quantised factor + rho * S_shared (S_shared is the CURRENT shared matrix, as stored)."""
    __slots__ = ("rho",)

    def cov(self):
        C_ = self.rho * SH["S"].to(self.L.dtype)
        return C_ + self.L @ self.L.t() if self.r > 0 else C_

    def sample(self, n, gen=None):
        x = self.mu.float() + math.sqrt(self.rho) * (torch.randn(n, self.mu.numel(), generator=gen) @ SH["chol"].t())
        if self.r > 0:
            x = x + torch.randn(n, self.r, generator=gen) @ self.L.float().t()
        return x

store = {}          # c -> CompressedClass
info = {}           # c -> dict of diagnostics
shared_cov = None
t_compress = 0.0; t_train = 0.0
log = {"args": vars(a), "tasks": []}
acc_matrix = []     # acc_matrix[t][j] accuracy on task j classes after task t (beta = best-by-default)


LCMAP = {}   # class id -> risk sensitivity L_c (alloc_obj=risk)
HEADW = {}   # class id -> probe-head weight vector (float64), filled each task when needed


def train_head(seen, epochs, new_cls, gen):
    """Linear head on REAL current-task features (new_real) + pseudo-features of old classes from the memory."""
    idx_ = {c: i for i, c in enumerate(seen)}
    head_ = torch.nn.Linear(d, len(seen)).to(dev)
    opt_ = torch.optim.AdamW(head_.parameters(), lr=a.lr, weight_decay=a.wd)
    sch_ = torch.optim.lr_scheduler.CosineAnnealingLR(opt_, epochs)
    real_m = torch.isin(Ytr, torch.tensor(new_cls))
    xr, yr = Xtr[real_m], torch.tensor([idx_[int(c)] for c in Ytr[real_m]])
    for ep in range(epochs):
        old = [c for c in seen if c not in new_cls] if a.new_real else list(seen)
        xs_l, ys_l = [], []
        if old:
            xs_l.append(torch.cat([store[c].sample(a.n_pseudo, gen) for c in old]))
            ys_l.append(torch.cat([torch.full((a.n_pseudo,), idx_[c]) for c in old]))
        if a.new_real:
            xs_l.append(xr); ys_l.append(yr)
        xs = torch.cat(xs_l).to(dev).float(); ys = torch.cat(ys_l).to(dev)
        if a.renorm: xs = F.normalize(xs, dim=-1)
        perm = torch.randperm(len(xs), generator=gen).to(dev)
        for i in range(0, len(xs), 512):
            j = perm[i:i + 512]
            loss = F.cross_entropy(head_(xs[j]) * a.logit_scale, ys[j])
            opt_.zero_grad(); loss.backward(); opt_.step()
        sch_.step()
    return head_


def build_W(c, seen, mus=None, Swi=None):
    if a.alpha == 0:
        return torch.eye(d, dtype=torch.float64)
    if a.wdir == "head":  # classifier-aware: u_ck = (w_c - w_k)/||.||, neighbours/weights as for text
        others = [k for k in seen if k != c]
        sims = torch.stack([TXT[k] for k in others]) @ TXT[c]
        top = sims.topk(min(a.K, len(others))).indices.tolist(); nb = [others[i] for i in top]
        U = F.normalize(torch.stack([HEADW[c] - HEADW[k] for k in nb]), dim=-1)
        pi = torch.softmax(a.tau * sims[top].double(), 0)
        return weight_matrix(d, U, pi, a.alpha)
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
    if a.resid_shape == "shared":   # incremental update from the STORED compressed matrix + count only
        sc_new = sum(covs[c] * (ns[c] - 1) for c in new); n_new = sum(ns[c] - 1 for c in new)
        S_raw = sc_new / n_new if SH["S"] is None else (SH["S"] * SH["n"] + sc_new) / (SH["n"] + n_new)
        SH["S"] = compress_shared_cov(S_raw); SH["n"] += n_new
        SH["chol"] = torch.linalg.cholesky(SH["S"] + 1e-8 * torch.eye(d, dtype=SH["S"].dtype)).float()
    if a.shrink > 0:
        for c in new:
            covs[c] = covs[c] + a.shrink * covs[c].trace() / d * torch.eye(d, dtype=covs[c].dtype)
    if a.method == "full":
        for c in new:
            mu_ = quant_mean(mus[c], a.b_mu) if a.oracle == "qmu_fullcov" else mus[c]
            store[c] = CompressedClass(mu_, covs[c], 0.0, 32 * d + 32 * d * (d + 1) // 2, d, 32, "full")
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
        if a.wdir == "head" or a.alloc_obj == "risk":
            ph = train_head(seen, a.probe_epochs, new, torch.Generator().manual_seed(a.seed + 1000 + t))
            Wh_ = ph.weight.detach().double().cpu()
            for i_, c_ in enumerate(seen): HEADW[c_] = Wh_[i_]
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
            if a.alloc_obj == "risk":
                e_, Q_ = torch.linalg.eigh(W); Wmh = (Q_ * e_.clamp_min(1e-12).rsqrt()) @ Q_.t()
                Lc_ = max(float((Wmh @ (HEADW[k] - HEADW[c])).norm()) for k in seen if k != c) if len(seen) > 1 else 1.0
                grids[c] = [(R, Lc_ * math.sqrt(max(Dv, 0.0)), cfg) for cfg, (R, Dv) in g.items()]
                LCMAP[c] = Lc_
            else:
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
            if a.oracle == "exact_mu": store[c].mu = mus[c]
            if a.resid_shape == "shared":
                cc = store[c]; sr = SharedResidClass(cc.mu, cc.L, 0.0, cc.bits, cc.r, cc.b)
                tr_res = max((covs[c].trace() - (cc.L ** 2).sum()).item(), 0.0)
                sr.rho = float(torch.tensor(tr_res / SH["S"].trace().item()).half()); store[c] = sr
            Dc = dict(((cfg), Dv) for _, Dv, cfg in grids[c])[(r, b)]
            info[c] = {"r": r, "b": b, "D": Dc, "bits": store[c].bits}
    t_compress += time.time() - t0

    # ------------------------------------------------------------------ classifier
    t1 = time.time()
    idx = {c: i for i, c in enumerate(seen)}
    gen = torch.Generator().manual_seed(a.seed + t)
    head = train_head(seen, a.epochs, new, gen)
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
        if t == a.tasks - 1:
            p1 = lp_lin.argmax(1); log['class_acc'] = {str(c): float((p1 == yi)[yt == c].float().mean()) for c in seen}
            yc_ = yi.cpu(); lc_ = lp_lin.cpu(); n_ = len(seen)
            cm_ = torch.zeros(n_, n_, dtype=torch.long); cm_.index_put_((yc_, lc_.argmax(1)), torch.ones_like(yc_), accumulate=True)
            oth_ = lc_.clone(); oth_.scatter_(1, yc_[:, None], -1e9); mg_ = lc_.gather(1, yc_[:, None])[:, 0] - oth_.max(1).values
            log['conf'] = cm_.tolist(); log['conf_order'] = [int(c) for c in seen]
            log['class_margin'] = {str(c): float(mg_[(yt.cpu() == c)].mean()) for c in seen}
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
    tot_bits += SH_BITS * len(seen) / C   # amortised S_shared share of the classes seen so far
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
if LCMAP: log["Lc"] = {str(c): v for c, v in LCMAP.items()}
if info:
    log["alloc"] = {str(c): v for c, v in info.items()}
    rs = [v["r"] for v in info.values()]; bs = [v["b"] for v in info.values()]
    log["alloc_stats"] = {"r_mean": sum(rs) / len(rs), "r_min": min(rs), "r_max": max(rs),
                          "b_hist": {b: bs.count(b) for b in sorted(set(bs))}}
print(json.dumps({k: v for k, v in log.items() if k in ("summary", "bytes_per_class", "time", "alloc_stats")}))
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(log, open(a.out, "w"), indent=1)

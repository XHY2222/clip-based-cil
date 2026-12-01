"""Discriminative Rate-Distortion (D-RD) compression of per-class Gaussian statistics.

Everything is pure torch (no numpy, see common.py).

Storage model (bits) for a class with rank r and factor bit-width b:
    R(r, b) = d*b_mu + r*(d*b + 16) + 32 + 16      (mean scale fp16 + meta 32)
  special configs:
    'diag'  : mean (b_mu) + d * 16-bit variances
    'full'  : FP32 mean + FP32 upper-tri covariance
Sampling model:  x = mu_hat + L_hat z1 + sqrt(eps_c) z2  where eps_c is a per-class
isotropic residual variance (the mean of the discarded eigenvalues, 16 bits) — this is an
optional improvement over the proposal's global eps ("resid" flag).
"""
import math
import heapq
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- quantisation
def quant_sym(x: torch.Tensor, b: int, dim=0):
    """Symmetric uniform per-column (along `dim` reduction) quantiser with 2^b-1 levels.
    Returns de-quantised tensor. b>=16 -> fp16 round-trip; b>=32 -> identity."""
    if b >= 32:
        return x.clone()
    if b == 16:
        return x.half().to(x.dtype)
    eta = x.abs().amax(dim=dim, keepdim=True)
    eta = eta.half().to(x.dtype)  # scale itself stored in fp16 (may underflow to 0 for ~zero columns)
    safe = torch.where(eta > 0, eta, torch.ones_like(eta))
    L = 2 ** (b - 1) - 1 if b > 1 else 1  # levels each side: {-L..L} => 2L+1 = 2^b - 1 levels
    q = torch.round(x / safe * L).clamp(-L, L)
    return torch.where(eta > 0, q * eta / L, torch.zeros_like(x))


# ----------------------------------------------------------------------------- statistics
def class_stats(X, Y, classes):
    mus, covs, ns = {}, {}, {}
    for c in classes:
        xc = X[Y == c].double()
        mu = xc.mean(0)
        xc0 = xc - mu
        covs[c] = (xc0.t() @ xc0 / max(len(xc) - 1, 1))
        mus[c] = mu
        ns[c] = len(xc)
    return mus, covs, ns


def text_weight_dirs(text, c, seen, K=10, tau=10.0):
    """u_{c,k} and pi_{c,k} from CLIP text embeddings among `seen` classes (excluding c)."""
    others = [k for k in seen if k != c]
    if len(others) == 0:
        return None, None
    tc = text[c]
    sims = text[others] @ tc
    k = min(K, len(others))
    top = sims.topk(k).indices
    nb = [others[i] for i in top.tolist()]
    U = F.normalize(tc[None] - text[nb], dim=-1)  # k x d
    pi = torch.softmax(tau * sims[top], 0)
    return U.double(), pi.double()


def weight_matrix(d, U, pi, alpha):
    W = torch.eye(d, dtype=torch.float64)
    if U is None or alpha == 0:
        return W
    return W + alpha * (U.t() * pi) @ U


def sqrtm_spd(W):
    e, V = torch.linalg.eigh(W)
    return (V * e.clamp_min(0).sqrt()) @ V.t(), (V * e.clamp_min(1e-12).rsqrt()) @ V.t()


def weighted_factor(cov, W):
    """L = W^{-1/2} U~ Lambda~^{1/2}, columns sorted by weighted eigenvalue (desc).
    Returns L (d x d), weighted eigenvalues lam~ (desc), Wh = W^{1/2}."""
    Wh, Wih = sqrtm_spd(W)
    St = Wh @ cov @ Wh
    e, V = torch.linalg.eigh(St)
    e = e.flip(0).clamp_min(0); V = V.flip(1)
    L = Wih @ (V * e.sqrt())
    return L, e, Wh


# ----------------------------------------------------------------------------- rate model
B_MU = 8
B_SCALE = 16
B_META = 32 + 16  # (r,b) header + mean scale
MU_OUT = 0        # number of largest-|mu| entries stored separately (fp16 value + 16-bit index)
QROT = None       # optional d x d orthogonal matrix: quantise in rotated coords, de-rotate (0 bytes, seed-regenerable)


def qfactor(L, b):
    if QROT is None:
        return quant_sym(L, b, dim=0)
    R = QROT.to(L.dtype)
    return R @ quant_sym(R.t() @ L, b, dim=0)


def quant_mean(mu, b_mu):
    if QROT is not None:
        R = QROT.to(mu.dtype)
        return R @ _quant_mean(R.t() @ mu, b_mu)
    return _quant_mean(mu, b_mu)


def _quant_mean(mu, b_mu):
    if b_mu >= 32 or MU_OUT == 0:
        return quant_sym(mu[:, None], b_mu, dim=0)[:, 0]
    idx = mu.abs().topk(MU_OUT).indices
    rest = mu.clone(); rest[idx] = 0
    q = quant_sym(rest[:, None], b_mu, dim=0)[:, 0]
    q[idx] = mu[idx].half().to(mu.dtype)
    return q


def rate_bits(d, r, b, b_mu=B_MU, resid=True):
    return d * b_mu + MU_OUT * 32 + r * (d * b + B_SCALE) + B_META + (16 if resid else 0)


class CompressedClass:
    """Holds what would actually be stored (de-quantised for convenience)."""
    __slots__ = ("mu", "L", "eps", "bits", "r", "b", "kind", "var", "_chol")

    def __init__(self, mu, L, eps, bits, r, b, kind="lowrank", var=None):
        self.mu, self.L, self.eps, self.bits, self.r, self.b, self.kind, self.var = mu, L, eps, bits, r, b, kind, var

    def cov(self):
        d = self.mu.numel()
        if self.kind == "full":
            return self.L
        if self.kind == "diag":
            return torch.diag(self.var)
        C = torch.eye(d, dtype=self.L.dtype) * self.eps
        if self.r > 0:
            C = C + self.L @ self.L.t()
        return C

    def sample(self, n, gen=None):
        d = self.mu.numel()
        mu = self.mu.float()
        if self.kind == "full":
            if not hasattr(self, "_chol") or self._chol[0] is not self.L:
                object.__setattr__(self, "_chol", (self.L, torch.linalg.cholesky(
                    self.L + 1e-6 * torch.eye(d, dtype=self.L.dtype)).float()))
            return mu + torch.randn(n, d, generator=gen) @ self._chol[1].t()
        if self.kind == "diag":
            return mu + torch.randn(n, d, generator=gen) * self.var.float().sqrt()
        x = mu + math.sqrt(self.eps) * torch.randn(n, d, generator=gen)
        if self.r > 0:
            x = x + torch.randn(n, self.r, generator=gen) @ self.L.float().t()
        return x


def compress_lowrank(mu, cov, L, lam, r, b, b_mu=B_MU, resid=True, eps_global=0.0):
    d = mu.numel()
    mu_q = quant_mean(mu, b_mu)
    Lr = qfactor(L[:, :r], b) if r > 0 else torch.zeros(mu.numel(), 0, dtype=mu.dtype)
    if resid:
        # isotropic fill: (trace(cov) - ||Lr||_F^2)/d in the unweighted space, stored fp16
        eps = max((cov.trace() - (Lr ** 2).sum()).item() / d, 0.0)
        eps = float(torch.tensor(eps).half().float())
    else:
        eps = eps_global
    return CompressedClass(mu_q, Lr, eps, rate_bits(d, r, b, b_mu, resid), r, b)


def distortion_grid(mu, cov, L, lam, Wh, ranks, bits, b_mu=B_MU, resid=True, eps_global=0.0,
                    exact_w2=False):
    """D_c(r,b) per Proposition 1 (empirical quantisation error), in weighted metric.
    With resid=True we add the trace term of the isotropic fill mismatch upper bound:
    the bound of Prop.1 still holds with the shared-noise coupling when eps_c is matched
    on both sides only if eps is in the reference; we keep Prop.1's form (trunc+quant+mean)
    which is the quantity optimised by the allocator."""
    d = mu.numel()
    mu_q = quant_mean(mu, b_mu)
    Dmean = ((Wh @ (mu - mu_q)) ** 2).sum().item()
    tail = torch.flip(torch.cumsum(torch.flip(lam, [0]), 0), [0])  # tail[i] = sum_{j>=i} lam_j
    tail = torch.cat([tail, torch.zeros(1, dtype=tail.dtype)])
    out = {}
    WL = Wh @ L
    for b in bits:
        # per-column quantisation error in weighted metric, cumulative over columns
        Lq = qfactor(L[:, :max(ranks)], b)
        colerr = ((Wh @ (L[:, :max(ranks)] - Lq)) ** 2).sum(0)
        cum = torch.cat([torch.zeros(1, dtype=colerr.dtype), torch.cumsum(colerr, 0)])
        for r in ranks:
            out[(r, b)] = (rate_bits(d, r, b, b_mu, resid), Dmean + tail[r].item() + cum[r].item())
    return out


# ----------------------------------------------------------------------------- allocation
def lower_hull(points):
    """points: list of (R, D, cfg). Returns lower convex hull with R increasing, D decreasing."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    # pareto filter
    par = []
    for p in pts:
        if not par or p[1] < par[-1][1] - 1e-15:
            if par and p[0] == par[-1][0]:
                par[-1] = p
            else:
                par.append(p)
    hull = []
    for p in par:
        while len(hull) >= 2:
            (r1, d1, _), (r2, d2, _) = hull[-2], hull[-1]
            # slope check: remove hull[-1] if it is above the segment hull[-2] -> p
            if (d2 - d1) * (p[0] - r1) >= (p[1] - d1) * (r2 - r1):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def greedy_allocate(grids, budget_bits, caps=None, fill=True):
    """grids: {c: list of (R, D, cfg)}; caps: {c: max R allowed (monotone recompression)}.
    Convex-hull marginal greedy (Shoham-Gersho). Returns {c: cfg}, total bits."""
    hulls, k = {}, {}
    used = 0
    for c, pts in grids.items():
        if caps is not None and c in caps:
            pts = [p for p in pts if p[0] <= caps[c]] or [min(pts, key=lambda p: p[0])]
        h = lower_hull(pts)
        hulls[c] = h; k[c] = 0; used += h[0][0]
    heap = []
    for c, h in hulls.items():
        if len(h) > 1:
            lamb = (h[0][1] - h[1][1]) / (h[1][0] - h[0][0])
            heapq.heappush(heap, (-lamb, c))
    while heap:
        _, c = heapq.heappop(heap)
        h = hulls[c]
        dR = h[k[c] + 1][0] - h[k[c]][0]
        if used + dR <= budget_bits:
            k[c] += 1; used += dR
            if k[c] + 1 < len(h):
                lamb = (h[k[c]][1] - h[k[c] + 1][1]) / (h[k[c] + 1][0] - h[k[c]][0])
                heapq.heappush(heap, (-lamb, c))
        # else: drop c (its next step does not fit). Smaller steps of other classes may still fit.
    cur = {c: hulls[c][k[c]] for c in hulls}
    if fill:  # leftover pass: any (possibly non-hull) config that fits the remaining budget
        allp = {c: ([p for p in grids[c] if p[0] <= caps[c]] if caps is not None and c in caps else grids[c])
                for c in grids}
        while True:
            best = None
            for c, pts in allp.items():
                for p in pts:
                    dR = p[0] - cur[c][0]; dD = cur[c][1] - p[1]
                    if dD > 0 and used + dR <= budget_bits:
                        score = dD / max(dR, 1)
                        if best is None or score > best[0]: best = (score, c, p, dR)
            if best is None: break
            _, c, p, dR = best; cur[c] = p; used += dR
    return {c: cur[c][2] for c in cur}, used


def uniform_config(d, budget_bits_per_class, bits_choices, ranks, b_fixed=None, resid=True):
    """Best uniform (r,b) under per-class budget: max rank for given b (or best b by rank*b heuristic
    -> we return all feasible (r,b) maximal-rank pairs and let caller pick)."""
    out = []
    for b in ([b_fixed] if b_fixed else bits_choices):
        rs = [r for r in ranks if rate_bits(d, r, b, resid=resid) <= budget_bits_per_class]
        if rs:
            out.append((max(rs), b))
    return out


# ----------------------------------------------------------------------------- gaussian W2
def w2_gauss(mu1, S1, mu2, S2, Wh=None):
    """Exact (weighted) 2-Wasserstein^2 between Gaussians. Weighted version: transform by W^{1/2}."""
    if Wh is not None:
        mu1, mu2 = Wh @ mu1, Wh @ mu2
        S1, S2 = Wh @ S1 @ Wh, Wh @ S2 @ Wh
    e, V = torch.linalg.eigh(S1)
    s1h = (V * e.clamp_min(0).sqrt()) @ V.t()
    M = s1h @ S2 @ s1h
    em = torch.linalg.eigvalsh((M + M.t()) / 2).clamp_min(0)
    return ((mu1 - mu2) ** 2).sum().item() + (S1.trace() + S2.trace() - 2 * em.sqrt().sum()).item()

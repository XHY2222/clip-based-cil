"""Our method under the exact TAP setting (tap/configs/<protocol>/<ds>.json, TAP data splits,
TAP class order, laion400m_e32 ViT-B/16, TAP square-resize test transform).

Method ("ours"):
  1. First-session adaptation: shallow visual prompts (n_prompt tokens after CLS) trained on task-0
     images only with a text-initialised cosine classifier, then frozen (no representation drift).
  2. Compressed Gaussian class memory: per class 8-bit mean + rank-r b-bit factor (byte-matched uniform
     allocation, quantisation-only random rotation) + isotropic residual; one shared covariance
     (fp16 low-rank + diag) amortised over classes. All bytes counted.
  3. Classifier (no task id): Gaussian posterior from compressed stats (shrunk to shared cov)
     fused with text posterior (template-averaged text centers) and optionally a pseudo-feature linear head.
Hyper-parameters are selected on a validation split carved from the TRAIN set (--val 1: 10% of each
class's train images held out, used as the test set); final numbers use --val 0 (real test set).
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tap_local")); sys.path.insert(1, str(ROOT / "tap")); sys.path.insert(2, str(HERE))
import torch, torch.nn.functional as F
from torchvision import transforms
import open_clip
import run_tap  # patches tap data.image_transform (numpy-free ToTensor)
import data as tap_data
import drd as _drd
from drd import weighted_factor, distortion_grid, compress_lowrank, rate_bits, B_SCALE, CompressedClass, quant_mean, qfactor, sqrtm_spd, greedy_allocate

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True); p.add_argument("--protocol", default="b0")
p.add_argument("--val", type=int, default=0)
p.add_argument("--n_prompt", type=int, default=10); p.add_argument("--prompt_epochs", type=int, default=3)
p.add_argument("--lr_p", type=float, default=5e-3); p.add_argument("--lr_c", type=float, default=1e-3)
p.add_argument("--scale", type=float, default=20.0); p.add_argument("--bs", type=int, default=64)
p.add_argument("--no_prompt", type=int, default=0)
p.add_argument("--txt_raw", type=int, default=0, help="text expert uses features of the frozen (un-prompted) encoder")
p.add_argument("--deep", type=int, default=0, help="VPT-deep: separate prompt tokens replaced at the input of every block")
p.add_argument("--budgets", default="2048,4096,8192,16384,32768,full")
p.add_argument("--comp", default="lowrank", choices=["lowrank", "whiten"],
               help="whiten: store class covariance relative to the (stored) shared covariance: S-whitened eigen-directions with "
                    "the largest Gaussian-KL deviation (both larger AND smaller variance than shared), signed fp16 values, residual = rho*S")
p.add_argument("--comp_alpha", type=float, default=0.0,
               help="whiten: compress the classifier's shrunk covariance a*Sigma_c+(1-a)*S instead of Sigma_c; -1 = TAP config gda_qda_shrinkage")
p.add_argument("--mu_center", type=int, default=0, help="quantise class mean relative to a fixed global center (mean of task-0 class means, fp16, amortised)")
p.add_argument("--resid_shape", default="iso", choices=["iso", "shared"], help="residual of low-rank PCA: eps*I or rho*S_shared (same 16 bits)")
p.add_argument("--alloc", default="uniform", choices=["uniform", "drd"], help="drd: proposal Alg.1 convex-hull greedy (r_c,b_c) allocation across the task's new classes")
p.add_argument("--wmetric", default="eye", choices=["eye", "shared", "auto"], help="base distortion metric: Euclidean or classifier-aligned shared-cov whitening")
p.add_argument("--dw_alpha", type=float, default=0.0, help="proposal W_c strength along confusable-neighbour directions")
p.add_argument("--dw_dir", default="text", choices=["text", "meandiff"])
p.add_argument("--dw_K", type=int, default=10); p.add_argument("--dw_tau", type=float, default=10.0)
p.add_argument("--dist", default="w2", choices=["w2", "kl", "risk"],
               help="kl: classifier-aware distortion = KL( N(mu, a*Sigma+(1-a)*S) || N(mu_hat, a*Sigma_hat+(1-a)*S) ), "
                    "a = TAP gda_qda_shrinkage; exactly the Gaussian the classifier evaluates (incl. quantisation, residual, reg)")
# risk: D_c(r,b) = mean training cross-entropy of class c under the classifier's own Gaussian score
#       softplus( logsumexp_{k!=c} s_k(x)/T - s_c^{(r,b)}(x)/T ), T = TAP clip_poe_gda_temperature, competitors = stored
#       old-class statistics (budget-specific) + current-task classes; current-task data only (exemplar-free).
p.add_argument("--alloc_w", default="none", choices=["none", "conf"],
               help="conf: scale each class's distortion by the closeness of its nearest semantic competitor (confusable classes earn budget first)")
p.add_argument("--tw", type=int, default=0, help="TAP-style per-class template weighting of text centers (current-task images only)")
p.add_argument("--alphas", default="0,0.05,0.1,0.25,0.5,0.75,1.0")
p.add_argument("--bits", default="2,3,4,6,8"); p.add_argument("--qrot", type=int, default=1)
p.add_argument("--b_mu", type=int, default=8, help="mean bit-width (16 = fp16)")
p.add_argument("--resid", type=int, default=1, help="store isotropic residual variance (else none)")
p.add_argument("--shared_rank", type=int, default=128, help="shared cov stored as fp16 rank-k + fp16 diag; 0 = fp16 full")
p.add_argument("--n_pseudo", type=int, default=256); p.add_argument("--head_epochs", type=int, default=60)
p.add_argument("--workers", type=int, default=10); p.add_argument("--out", required=True)
a = p.parse_args()
dev = "cuda"
cfg = json.loads((ROOT / "tap/configs" / a.protocol / f"{a.dataset}.json").read_text())
torch.manual_seed(cfg["torch_seed"]); random.seed(cfg["class_order_seed"])
bench = tap_data.Benchmark(cfg["dataset"], str(ROOT / "data/tap"))
if a.qrot:
    _drd.QROT, _ = torch.linalg.qr(torch.randn(512, 512, generator=torch.Generator().manual_seed(12345), dtype=torch.float64))
bits = [int(b) for b in a.bits.split(",")]

# ---------------------------------------------------------------- splits (optionally carve val from train)
tr_s, tr_t = bench.samples["train"], bench.targets["train"]
te_s, te_t = bench.samples["test"], bench.targets["test"]
if a.val:
    g = torch.Generator().manual_seed(0); tr_idx, va_idx = [], []
    tt = torch.as_tensor(list(map(int, tr_t)))
    for c in range(len(bench.order)):
        idx = (tt == c).nonzero().flatten(); idx = idx[torch.randperm(len(idx), generator=g)]
        k = max(1, int(round(0.1 * len(idx)))); va_idx += idx[:k].tolist(); tr_idx += idx[k:].tolist()
    te_s, te_t = tr_s[va_idx], tr_t[va_idx]; tr_s, tr_t = tr_s[tr_idx], tr_t[tr_idx]
tr_y = torch.as_tensor(list(map(int, tr_t))); te_y = torch.as_tensor(list(map(int, te_t)))

eval_tf = run_tap.image_transform()
train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
                               transforms.RandomHorizontalFlip(), run_tap.PILToTensor01(),
                               transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


class DS(torch.utils.data.Dataset):
    def __init__(self, s, t, idx, tf): self.s, self.t, self.idx, self.tf = s, t, idx, tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        from PIL import Image
        j = self.idx[i]
        im = Image.open(self.s[j]).convert("RGB") if bench.use_path else Image.fromarray(self.s[j])
        return self.tf(im), int(self.t[j])


def loader(s, t, idx, train):
    return torch.utils.data.DataLoader(DS(s, t, idx, train_tf if train else eval_tf), batch_size=a.bs if train else 256,
                                       shuffle=train, num_workers=a.workers, drop_last=train)

# ---------------------------------------------------------------- model + prompts
clip = open_clip.create_model("ViT-B-16", pretrained=str(ROOT / "models/laion400m_e32/open_clip_pytorch_model.bin")).to(dev).eval()
clip.requires_grad_(False)
tok = open_clip.get_tokenizer("ViT-B-16")
V = clip.visual
NL = len(V.transformer.resblocks)
P = torch.nn.Parameter(torch.randn(NL if a.deep else 1, a.n_prompt, V.conv1.out_channels, device=dev) * 0.02)


def encode(x, use_prompt=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = V.conv1(x); h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        h = torch.cat([V.class_embedding.to(h.dtype) + torch.zeros(h.shape[0], 1, h.shape[-1], dtype=h.dtype, device=h.device), h], 1)
        h = h + V.positional_embedding.to(h.dtype)
        if use_prompt and not a.no_prompt:
            h = torch.cat([h[:, :1], P[:1].to(h.dtype).expand(h.shape[0], -1, -1), h[:, 1:]], 1)
        h = V.ln_pre(h).permute(1, 0, 2)
        if a.deep and use_prompt and not a.no_prompt:
            n = a.n_prompt
            for i, blk in enumerate(V.transformer.resblocks):
                if i > 0:
                    h = torch.cat([h[:1], P[i].to(h.dtype).unsqueeze(1).expand(-1, h.shape[1], -1), h[1 + n:]], 0)
                h = blk(h)
            h = h.permute(1, 0, 2)
        else:
            h = V.transformer(h).permute(1, 0, 2)
        f = V.ln_post(h[:, 0]) @ V.proj
    return F.normalize(f.float(), dim=-1)


with torch.no_grad():
    TF = torch.stack([F.normalize(clip.encode_text(tok([t.format(n) for t in cfg["templates"]]).to(dev)).float(), dim=-1)
                      for n in bench.names])  # C x n_templates x d, incremental-id order
    TXT = F.normalize(TF.mean(1), dim=-1)

incs = cfg["increments"]; bounds = [sum(incs[:i]) for i in range(len(incs) + 1)]
t0 = time.time()
# ---------------------------------------------------------------- 1. first-session prompt adaptation
if not a.no_prompt:
    idx0 = (tr_y < bounds[1]).nonzero().flatten().tolist()
    W = torch.nn.Parameter(TXT[:bounds[1]].clone())
    opt = torch.optim.AdamW([{"params": [P], "lr": a.lr_p, "weight_decay": 0.0}, {"params": [W], "lr": a.lr_c, "weight_decay": 0.0}])
    dl = loader(tr_s, tr_t, idx0, True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr_p, a.lr_c], total_steps=a.prompt_epochs * len(dl), pct_start=0.1)
    for ep in range(a.prompt_epochs):
        for x, y in dl:
            f = encode(x.to(dev, non_blocking=True))
            loss = F.cross_entropy(a.scale * f @ F.normalize(W, dim=-1).t(), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
P.requires_grad_(False)
t_prompt = time.time() - t0


@torch.no_grad()
def extract(s, t, idx, use_prompt=True):
    fs = []
    for x, _ in loader(s, t, idx, False): fs.append(encode(x.to(dev, non_blocking=True), use_prompt).cpu())
    return torch.cat(fs) if fs else torch.zeros(0, 512)


# ---------------------------------------------------------------- 2/3. incremental statistics + classifiers
budgets = a.budgets.split(",")
store = {B: {} for B in budgets}; scatter_tot = torch.zeros(512, 512, dtype=torch.float64); n_tot = 0
log = {"args": vars(a), "config": cfg, "time_prompt_s": t_prompt, "stages": []}
Xte_all = extract(te_s, te_t, list(range(len(te_y))))
Xte_txt = extract(te_s, te_t, list(range(len(te_y))), use_prompt=False) if a.txt_raw else Xte_all


def compress_shared(S):
    if a.shared_rank == 0: return S.half().double(), 16 * 512 * 513 // 2
    e, U = torch.linalg.eigh(S); e = e.flip(0); U = U.flip(1); k = a.shared_rank
    Lk = (U[:, :k] * e[:k].clamp_min(0).sqrt()).half().double()
    R = S - Lk @ Lk.t(); dg = R.diag().clamp_min(1e-8).half().double()
    return Lk @ Lk.t() + torch.diag(dg), 16 * (512 * k + 512)


class WhitenedClass:
    def __init__(self, mu, G, vals, rho, bits, k, b):
        self.mu, self.G, self.vals, self.rho, self.bits, self.r, self.b = mu, G, vals, rho, bits, k, b

    def cov_with(self, S, floor=0.05):
        """Decode: rho*S + G diag(vals) G^T, then floor the S-whitened spectrum at floor*rho (quantised G is not exactly
        S-orthonormal, so negative vals can otherwise make the decoded covariance near-singular). Deterministic from stored bytes."""
        C = self.rho * S
        if self.r == 0: return C
        C = C + (self.G * self.vals) @ self.G.t()
        if (self.vals < 0).any():
            e, Q = torch.linalg.eigh(S); e = e.clamp_min(1e-10)
            Wh = (Q * e.sqrt()) @ Q.t(); Wih = (Q * e.rsqrt()) @ Q.t()
            M = Wih @ C @ Wih; M = (M + M.t()) / 2
            lam, U = torch.linalg.eigh(M)
            C = Wh @ ((U * lam.clamp_min(floor * self.rho)) @ U.t()) @ Wh
        return C


def compress_whiten(mu, cov, Sref, Bbits):
    """mu, cov, Sref on dev (float64). Gaussian-KL-optimal low-rank deviation from rho*Sref."""
    d = mu.numel(); I = torch.eye(d, dtype=torch.float64, device=dev)
    e, Q = torch.linalg.eigh(Sref); e = e.clamp_min(1e-10)
    Wih = (Q * e.rsqrt()) @ Q.t(); Wh = (Q * e.sqrt()) @ Q.t()
    # class covariance with TAP's own covariance_reg (n_c < d makes the empirical cov singular)
    M = Wih @ (cov + float(cfg["covariance_reg"]) * I) @ Wih; M = (M + M.t()) / 2
    lam, Vv = torch.linalg.eigh(M); lam = lam.clamp_min(1e-10)
    logdetM = torch.log(lam).sum()
    mu_q = quant_mean(mu.cpu(), a.b_mu).to(dev)
    fixed = d * a.b_mu + _drd.MU_OUT * 32 + 48 + 16
    best = None
    for b in bits:
        k = int((Bbits - fixed) // (d * b + 32)); k = max(0, min(k, d))
        rho = lam.mean()
        for _ in range(3):
            x = lam / rho; score = x - 1 - torch.log(x)
            sel = score.topk(k).indices if k > 0 else torch.zeros(0, dtype=torch.long, device=dev)
            mask = torch.ones(d, dtype=torch.bool, device=dev); mask[sel] = False
            rho = lam[mask].mean() if mask.any() else lam.mean()
        rho_q = float(rho.half())
        if k > 0:
            Gq = qfactor((Wh @ Vv[:, sel]).cpu(), b).to(dev)
            vals = (lam[sel] - rho_q).clamp_min(-0.95 * rho_q).half().double()
            Gw = Wih @ Gq; Mh = rho_q * I + (Gw * vals) @ Gw.t()
        else:
            Gq = torch.zeros(d, 0, dtype=torch.float64, device=dev); vals = torch.zeros(0, dtype=torch.float64, device=dev); Mh = rho_q * I
        Lh, info = torch.linalg.cholesky_ex(Mh); jit = 1e-6
        while info.item() != 0 and jit < 1e-1:
            Lh, info = torch.linalg.cholesky_ex(Mh + jit * rho_q * I); jit *= 10
        if info.item() != 0: continue
        kl = 0.5 * ((torch.cholesky_inverse(Lh) * M).sum() - d + 2 * torch.log(Lh.diagonal()).sum() - logdetM).item()
        if best is None or kl < best[0]: best = (kl, Gq, vals, rho_q, fixed + k * (d * b + 32), k, b)
    if best is None:  # fallback: mean + rho * shared only
        rho_q = float(lam.mean().half()); return WhitenedClass(mu_q, torch.zeros(d, 0, dtype=torch.float64, device=dev),
                                                                torch.zeros(0, dtype=torch.float64, device=dev), rho_q, fixed, 0, 0)
    _, Gq, vals, rho_q, nb, k, b = best
    return WhitenedClass(mu_q, Gq, vals, rho_q, nb, k, b)


def fit_template_weights(Xn, yn, lo, hi):
    """TAP-style calibration: per-class softmax weights over templates, CE on current-task features only."""
    nt = TF.shape[1]
    if nt == 1 or cfg.get("template_weight_epochs", 0) == 0: return
    logits = torch.zeros(hi - lo, nt, device=dev, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=cfg["template_weight_lr"])
    old = TXT[:lo].detach(); tf = TF[lo:hi]; Xd = Xn.float().to(dev); yd = yn.to(dev)
    for _ in range(cfg["template_weight_epochs"]):
        for i in range(0, len(Xd), cfg["batch_size"]):
            w = F.softmax(logits, 1); cur = F.normalize((w.unsqueeze(-1) * tf).sum(1), dim=1)
            sc = 100.0 * Xd[i:i + cfg["batch_size"]] @ torch.cat([old, cur]).t()
            ce = F.cross_entropy(sc / cfg["clip_poe_text_temperature"], yd[i:i + cfg["batch_size"]])
            kl = (w * (w.clamp_min(1e-12).log() - math.log(1 / nt))).sum(1).mean()
            loss = ce + cfg.get("template_weight_entropy", 0.0) * kl
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        w = F.softmax(logits, 1); TXT[lo:hi] = F.normalize(F.normalize((w.unsqueeze(-1) * tf).sum(1), dim=1), dim=1)


Ieye = torch.eye(512, dtype=torch.float64)


def kl_ranks(rmx):
    rs = list(range(0, 33)) + list(range(36, 129, 4)) + list(range(136, 401, 8))
    return [r for r in rs if r <= rmx]


def kl_grid(mu, cov, L, S_sh, Qs, s_eig, ranks):
    """Exact KL of the classifier's decoded Gaussian for every (r,b) on the grid.
    Decoded classifier cov: al*Lq_r Lq_r^T + (al*rho_r + 1-al)*S_sh + 1e-4 I  (rho_r: fp16 residual fraction, as stored).
    Woodbury/determinant lemma in the eigenbasis of S_sh -> only r x r factorisations."""
    al = float(cfg["gda_qda_shrinkage"]); d = 512
    mq = mu - m0 if a.mu_center else mu
    muh = quant_mean(mq, a.b_mu) + (m0 if a.mu_center else 0)
    dl = Qs.t() @ (mu - muh).to(dev)
    Tfull = al * cov.to(dev) + (1 - al) * S_sh.to(dev) + 1e-4 * torch.eye(d, dtype=torch.float64, device=dev)
    Tt = Qs.t() @ Tfull @ Qs; Ttd = Tt.diagonal()
    logdetT = 2 * torch.log(torch.linalg.cholesky(Tfull).diagonal()).sum()
    trcov = cov.trace().item(); trS = S_sh.trace().item()
    out = []
    rmx = max(ranks)
    for b in bits:
        Lq = qfactor(L[:, :rmx], b)
        cs = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum((Lq ** 2).sum(0), 0)])
        Lt = Qs.t() @ Lq.to(dev)
        for r in ranks:
            rho = float(torch.tensor(max(trcov - cs[r].item(), 0.0) / trS).half())
            k = al * rho + 1 - al
            av = k * s_eig + 1e-4
            tr_ = (Ttd / av).sum(); q_ = (dl ** 2 / av).sum(); ld_ = torch.log(av).sum()
            if r > 0:
                P = Lt[:, :r] / av[:, None]
                Cr = torch.eye(r, dtype=torch.float64, device=dev) + al * (Lt[:, :r].t() @ P)
                ch = torch.linalg.cholesky(Cr)
                Mr = P.t() @ (Tt @ P)
                tr_ = tr_ - al * torch.cholesky_solve(Mr, ch).diagonal().sum()
                pd = (P.t() @ dl)[:, None]
                q_ = q_ - al * (pd * torch.cholesky_solve(pd, ch)).sum()
                ld_ = ld_ + 2 * torch.log(ch.diagonal()).sum()
            D = 0.5 * (tr_ - d + q_ + ld_ - logdetT)
            out.append((rate_bits(512, r, b, a.b_mu, bool(a.resid)), float(D), (r, b)))
    return out


def risk_own(mu, cov, L, Xc, S_sh, Qs, s_eig, ranks):
    """Own-class classifier log-likelihood of class c's training features for every (r,b) config (constant dropped).
    Decoded classifier cov: al*Lq_r Lq_r^T + (al*rho_r + 1-al)*S + 1e-4 I with the decoded quantised mean.
    Woodbury / determinant lemma in the eigenbasis of S -> only r x r factorisations."""
    al = float(cfg["gda_qda_shrinkage"])
    mq = mu - m0 if a.mu_center else mu
    muh = quant_mean(mq, a.b_mu) + (m0 if a.mu_center else 0)
    Yt = (Xc.to(dev) - muh.to(dev)) @ Qs
    Y2 = Yt ** 2
    trcov = cov.trace().item(); trS = S_sh.trace().item()
    rates, cfgs, cols = [], [], []
    rmx = max(ranks)
    for b in bits:
        Lq = qfactor(L[:, :rmx], b)
        cs = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum((Lq ** 2).sum(0), 0)])
        Lt = Qs.t() @ Lq.to(dev)
        for r in ranks:
            rho = float(torch.tensor(max(trcov - cs[r].item(), 0.0) / trS).half())
            A = (al * rho + 1 - al) * s_eig + 1e-4
            quad = (Y2 / A).sum(1); ld = torch.log(A).sum()
            if r > 0:
                P = Lt[:, :r] / A[:, None]
                ch = torch.linalg.cholesky(torch.eye(r, dtype=torch.float64, device=dev) + al * (Lt[:, :r].t() @ P))
                U = Yt @ P
                quad = quad - al * (U * torch.cholesky_solve(U.t(), ch).t()).sum(1)
                ld = ld + 2 * torch.log(ch.diagonal()).sum()
            cols.append(-0.5 * (quad + ld))
            rates.append(rate_bits(512, r, b, a.b_mu, bool(a.resid))); cfgs.append((r, b))
    return rates, cfgs, torch.stack(cols, 1)


def gauss_scores(Xd, mus, covs):
    """Classifier log-likelihood (as in evaluation, constant dropped) of each row of Xd under each Gaussian."""
    Lc, info = torch.linalg.cholesky_ex(covs); jit = 1e-4
    while (info != 0).any():
        bad = info != 0; covs[bad] = covs[bad] + jit * torch.eye(covs.shape[-1], dtype=covs.dtype, device=covs.device); jit *= 10
        Lc, info = torch.linalg.cholesky_ex(covs)
    hl = torch.log(Lc.diagonal(dim1=-2, dim2=-1)).sum(-1)
    out = torch.empty(len(Xd), len(mus), dtype=torch.float64, device=Xd.device)
    for i0 in range(0, len(Xd), 256):
        df_ = Xd[i0:i0 + 256].unsqueeze(0) - mus.unsqueeze(1)
        z = torch.linalg.solve_triangular(Lc, df_.transpose(1, 2), upper=False)
        out[i0:i0 + 256] = (-0.5 * (z ** 2).sum(1) - hl.unsqueeze(-1)).t()
    return out
m0 = None; rho_sh = {B: {} for B in budgets}
for t in range(len(incs)):
    lo, hi = bounds[t], bounds[t + 1]; new = list(range(lo, hi)); seen = list(range(hi))
    idx = sorted(((tr_y >= lo) & (tr_y < hi)).nonzero().flatten().tolist(), key=lambda i: (int(tr_y[i]), i))
    X = extract(tr_s, tr_t, idx).double(); Y = tr_y[idx]
    stats = {}
    for c in new:
        xc = X[Y == c]; mu = xc.mean(0); xc0 = xc - mu; sc = xc0.t() @ xc0; cov = sc / max(len(xc) - 1, 1)
        scatter_tot += sc; n_tot += len(xc); stats[c] = (mu, cov)
    S_shared, shared_bits = compress_shared(scatter_tot / max(n_tot - hi, 1))
    if a.mu_center and m0 is None:
        m0 = torch.stack([stats[c][0] for c in new]).mean(0).half().double()  # fixed after task 0
    if a.mu_center: shared_bits += 16 * 512
    Sref = (S_shared + 1e-4 * Ieye).to(dev)
    pre, alloc_B = {}, {}
    if a.alloc == "drd" or a.wmetric != "eye" or a.dw_alpha > 0 or a.alloc_w != "none" or a.dist != "w2":
        kl_cache = {}
        if a.dist in ("kl", "risk"):
            s_eig, Qs = torch.linalg.eigh(S_shared.to(dev)); s_eig = s_eig.clamp_min(0)
        cmax = max(float(B) for B in budgets if B != "full") * 8 * 3
        rmax = min(400, max(r for r in range(0, 512) if rate_bits(512, r, 2, a.b_mu, bool(a.resid)) <= cmax))
        ranks = list(range(0, rmax + 1))
        mem_mu = {k: store[budgets[0]][k].mu.double().to(dev) for k in range(lo)}
        for c in new: mem_mu[c] = stats[c][0].to(dev)
        T64 = TXT.double().cpu()
        Si = torch.linalg.inv(Sref.cpu().double()); Si = (Si + Si.t()) / 2; Si = Si * (512 / Si.trace())
        Bh_sh, _ = sqrtm_spd(Si)
        wconf = {}
        if a.alloc_w == "conf":
            for c in seen:
                oth = [k for k in seen if k != c]
                wconf[c] = 1.0 + 0.5 * float((T64[oth] @ T64[c]).max().clamp(0, 1))  # in [1,1.5]: confusable classes weigh up to 1.5x
        for B in budgets:
            if B == "full": continue
            Bh = Bh_sh if (a.wmetric == "shared" or (a.wmetric == "auto" and float(B) >= 4096)) else Ieye
            if a.dist == "risk":
                al_ = float(cfg["gda_qda_shrinkage"]); Tv_ = float(cfg["clip_poe_gda_temperature"])
                Sd_ = S_shared.to(dev); Ie_ = torch.eye(512, dtype=torch.float64, device=dev)
                mus_c, covs_c = [], []
                for k in seen:
                    if k in stats:
                        mus_c.append(stats[k][0].to(dev)); ck = stats[k][1].to(dev)
                    else:
                        cc_ = store[B][k]; mus_c.append(cc_.mu.double().to(dev))
                        if k in rho_sh[B]:
                            Lk_ = cc_.L.double().to(dev); ck = Lk_ @ Lk_.t() + rho_sh[B][k] * Sd_
                        else:
                            ck = cc_.cov().double().to(dev)
                    covs_c.append(al_ * ck + (1 - al_) * Sd_ + 1e-4 * Ie_)
                sc_ = gauss_scores(X.to(dev), torch.stack(mus_c), torch.stack(covs_c)) / Tv_
                del covs_c
                pos_ = {k: i for i, k in enumerate(seen)}; comp_c = {}
                for c in new:
                    s_ = sc_[(Y == c).to(dev)].clone(); s_[:, pos_[c]] = -float("inf")
                    comp_c[c] = torch.logsumexp(s_, 1)
                del sc_
            for c in new:
                mu, cov = stats[c]
                if a.dist == "risk":
                    if c not in kl_cache:
                        Lk, lamk, _ = weighted_factor(cov, Ieye)
                        cmax_c = max(float(BB) for BB in budgets if BB != "full") * 8 * 3
                        rmx_c = min(400, max(r for r in range(0, 512) if rate_bits(512, r, 2, a.b_mu, bool(a.resid)) <= cmax_c))
                        kl_cache[c] = (Lk, lamk) + risk_own(mu, cov, Lk, X[Y == c], S_shared, Qs, s_eig, kl_ranks(rmx_c))
                    Lk, lamk, rates_, cfgs_, So_ = kl_cache[c]
                    Dr = F.softplus(comp_c[c][:, None] - So_ / Tv_).mean(0).tolist()
                    wc = wconf.get(c, 1.0) if a.alloc_w == "conf" else 1.0
                    pre[(B, c)] = (Lk, lamk, [(R, wc * Dv, cf_) for R, Dv, cf_ in zip(rates_, Dr, cfgs_)])
                    continue
                if a.dist == "kl":
                    if c not in kl_cache:
                        Lk, lamk, _ = weighted_factor(cov, Ieye)
                        cmax_c = max(float(BB) for BB in budgets if BB != "full") * 8 * 3
                        rmx_c = min(400, max(r for r in range(0, 512) if rate_bits(512, r, 2, a.b_mu, bool(a.resid)) <= cmax_c))
                        kl_cache[c] = (Lk, lamk, kl_grid(mu, cov, Lk, S_shared, Qs, s_eig, kl_ranks(rmx_c)))
                    Lk, lamk, gl = kl_cache[c]
                    wc = wconf.get(c, 1.0) if a.alloc_w == "conf" else 1.0
                    pre[(B, c)] = (Lk, lamk, [(R, wc * Dv, cf_) for (R, Dv, cf_) in gl])
                    continue
                W = Bh @ Bh
                if a.dw_alpha > 0:
                    oth = [k for k in seen if k != c]
                    sims = T64[oth] @ T64[c]
                    top = sims.topk(min(a.dw_K, len(oth))).indices.tolist(); nb = [oth[i] for i in top]
                    Vd = (T64[c][None] - T64[nb]) if a.dw_dir == "text" else torch.stack([mem_mu[c].cpu() - mem_mu[k].cpu() for k in nb])
                    U = F.normalize(Vd @ Bh, dim=-1)
                    pi = torch.softmax(a.dw_tau * sims[top], 0)
                    W = Bh @ (Ieye + a.dw_alpha * (U.t() * pi) @ U) @ Bh
                L, lam, Wh = weighted_factor(cov, W)
                g = distortion_grid(mu - m0 if a.mu_center else mu, cov, L, lam, Wh, ranks, bits, a.b_mu, bool(a.resid))
                wc = wconf.get(c, 1.0) if a.alloc_w == "conf" else 1.0
                pre[(B, c)] = (L, lam, [(R, wc * Dv, cfg) for cfg, (R, Dv) in g.items()])
            Bb = float(B) * 8
            if a.alloc == "drd":
                alloc_B[B], _ = greedy_allocate({c: pre[(B, c)][2] for c in new}, Bb * len(new))
            else:
                alloc_B[B] = {c: min((q for q in pre[(B, c)][2] if q[0] <= Bb), key=lambda q: q[1])[2] for c in new}
            log.setdefault("alloc", {})[f"t{t}_B{B}"] = {str(c): list(alloc_B[B][c]) for c in new}
    for c in new:
        mu, cov = stats[c]
        for B in budgets:
            if B == "full":
                store[B][c] = CompressedClass(mu, cov, 0.0, 32 * 512 + 32 * 512 * 513 // 2, 512, 32, "full"); continue
            Bb = float(B) * 8
            if a.comp == "whiten":
                cv = cov.to(dev)
                ca = float(cfg["gda_qda_shrinkage"]) if a.comp_alpha < 0 else a.comp_alpha
                if ca > 0: cv = ca * cv + (1 - ca) * Sref
                store[B][c] = compress_whiten(mu.to(dev), cv, Sref, Bb); continue
            if (B, c) in pre:
                L, lam = pre[(B, c)][0], pre[(B, c)][1]; best = (0.0,) + tuple(alloc_B[B][c])
            else:
                L, lam, Wh = weighted_factor(cov, torch.eye(512, dtype=torch.float64))
                best = None
                for b in bits:
                    r = max([r for r in range(0, 400) if rate_bits(512, r, b, a.b_mu, bool(a.resid)) <= Bb] or [0])
                    g_ = distortion_grid(mu, cov, L, lam, Wh, [r], [b], a.b_mu, bool(a.resid))
                    Dv = g_[(r, b)][1]
                    if best is None or Dv < best[0]: best = (Dv, r, b)
            mq = mu - m0 if a.mu_center else mu
            cc = compress_lowrank(mq, cov, L, lam, best[1], best[2], a.b_mu, bool(a.resid), 0.0)
            if a.mu_center: cc.mu = cc.mu + m0
            if a.resid_shape == "shared":
                tr_res = max((cov.trace() - (cc.L ** 2).sum()).item(), 0.0)
                rho_sh[B][c] = float(torch.tensor(tr_res / S_shared.trace().item()).half())
            store[B][c] = cc
    if a.tw: fit_template_weights(extract(tr_s, tr_t, idx, use_prompt=False).double() if a.txt_raw else X, Y, lo, hi)
    yt_mask = te_y < hi; xt = Xte_all[yt_mask].to(dev); yt = te_y[yt_mask].to(dev); xtt = Xte_txt[yt_mask].to(dev)
    stage = {"task": t, "seen": hi}
    lp_txt = {}
    for Tt in [0.25, 0.32, 0.4, 0.5, 1.0]:
        lp_txt[Tt] = F.log_softmax(100.0 * xtt @ TXT[:hi].t() / Tt, -1)
    stage["text"] = (lp_txt[1.0].argmax(1) == yt).float().mean().item() * 100
    Sd = S_shared.to(dev)
    for B in budgets:
        mus = torch.stack([store[B][c].mu.double().to(dev) for c in seen])
        def dec(c):
            cc = store[B][c]
            if isinstance(cc, WhitenedClass): return cc.cov_with(Sd)
            if c in rho_sh[B]:
                Lc_ = cc.L.double().to(dev); return Lc_ @ Lc_.t() + rho_sh[B][c] * Sd
            return cc.cov().double().to(dev)
        covs = torch.stack([dec(c) for c in seen])
        stage[f"B{B}_rmean"] = sum(store[B][c].r for c in seen) / hi
        bytes_cls = (sum(store[B][c].bits for c in seen) + shared_bits) / 8 / hi
        stage[f"B{B}_bytes"] = bytes_cls
        for al in [float(v) for v in a.alphas.split(",")]:
            Sg = al * covs + (1 - al) * Sd.unsqueeze(0)
            Sg = Sg + 1e-4 * torch.eye(512, dtype=torch.float64, device=dev)
            Lc, info = torch.linalg.cholesky_ex(Sg); jit = 1e-4
            while (info != 0).any():
                bad = info != 0; Sg[bad] = Sg[bad] + jit * torch.eye(512, dtype=torch.float64, device=dev); jit *= 10
                Lc, info = torch.linalg.cholesky_ex(Sg)
            vis = torch.empty(len(xt), len(seen), dtype=torch.float32, device=dev); xtd = xt.double()
            for i0 in range(0, len(xt), 256):
                df_ = (xtd[i0:i0 + 256].unsqueeze(0) - mus.unsqueeze(1))
                z = torch.linalg.solve_triangular(Lc, df_.transpose(1, 2), upper=False)
                vis[i0:i0 + 256] = (-0.5 * (z ** 2).sum(1) - torch.log(Lc.diagonal(dim1=-2, dim2=-1)).sum(-1, keepdim=True)).t().float()
                del df_, z  # N x C
            stage[f"B{B}_a{al}_vis"] = (vis.argmax(1) == yt).float().mean().item() * 100
            for Tv in [0.3, 0.45, 0.64, 1.0, 1.5]:
                lv = F.log_softmax(vis / Tv, -1)
                for Tt in [0.25, 0.32, 0.4, 0.5]:
                    for gm in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
                        s = (1 - gm) * lv + gm * lp_txt[Tt]
                        stage[f"B{B}_a{al}_Tv{Tv}_Tt{Tt}_g{gm}"] = (s.argmax(1) == yt).float().mean().item() * 100
            del Sg, Lc
    log["stages"].append(stage)
    best_k = max((k for k in stage if k.startswith(f"B{budgets[-1]}_") and k.count("_g")), key=lambda k: stage[k])
    print(f"[t{t}] seen={hi} text={stage['text']:.2f} best({budgets[-1]})={best_k}:{stage[best_k]:.2f} ({time.time()-t0:.0f}s)", flush=True)

keys = [k for k in log["stages"][-1] if not k.endswith("_bytes") and not k.endswith("_rmean") and k not in ("task", "seen")]
log["summary"] = {k: {"final": log["stages"][-1][k], "avg": sum(s[k] for s in log["stages"]) / len(log["stages"])} for k in keys}
log["bytes"] = {B: log["stages"][-1][f"B{B}_bytes"] for B in budgets}
log["rmean"] = {B: log["stages"][-1][f"B{B}_rmean"] for B in budgets}
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(log, open(a.out, "w"))
for B in budgets:
    kb = max((k for k in keys if k.startswith(f"B{B}_")), key=lambda k: log["summary"][k]["avg"])
    print(f"B={B} ({log['bytes'][B]:.0f} B/cls) best-by-avg {kb}: final={log['summary'][kb]['final']:.2f} avg={log['summary'][kb]['avg']:.2f}")

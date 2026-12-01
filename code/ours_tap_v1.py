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
from drd import weighted_factor, distortion_grid, compress_lowrank, rate_bits, B_SCALE, CompressedClass

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True); p.add_argument("--protocol", default="b0")
p.add_argument("--val", type=int, default=0)
p.add_argument("--n_prompt", type=int, default=10); p.add_argument("--prompt_epochs", type=int, default=3)
p.add_argument("--lr_p", type=float, default=5e-3); p.add_argument("--lr_c", type=float, default=1e-3)
p.add_argument("--scale", type=float, default=20.0); p.add_argument("--bs", type=int, default=64)
p.add_argument("--no_prompt", type=int, default=0)
p.add_argument("--budgets", default="2048,4096,8192,full")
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
P = torch.nn.Parameter(torch.randn(1, a.n_prompt, V.conv1.out_channels, device=dev) * 0.02)


def encode(x, use_prompt=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = V.conv1(x); h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        h = torch.cat([V.class_embedding.to(h.dtype) + torch.zeros(h.shape[0], 1, h.shape[-1], dtype=h.dtype, device=h.device), h], 1)
        h = h + V.positional_embedding.to(h.dtype)
        if use_prompt and not a.no_prompt:
            h = torch.cat([h[:, :1], P.to(h.dtype).expand(h.shape[0], -1, -1), h[:, 1:]], 1)
        h = V.ln_pre(h).permute(1, 0, 2); h = V.transformer(h).permute(1, 0, 2)
        f = V.ln_post(h[:, 0]) @ V.proj
    return F.normalize(f.float(), dim=-1)


with torch.no_grad():
    TXT = []
    for n in bench.names:
        e = F.normalize(clip.encode_text(tok([t.format(n) for t in cfg["templates"]]).to(dev)).float(), dim=-1).mean(0)
        TXT.append(F.normalize(e, dim=0))
    TXT = torch.stack(TXT)  # in incremental-id order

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
def extract(s, t, idx):
    fs = []
    for x, _ in loader(s, t, idx, False): fs.append(encode(x.to(dev, non_blocking=True)).cpu())
    return torch.cat(fs) if fs else torch.zeros(0, 512)


# ---------------------------------------------------------------- 2/3. incremental statistics + classifiers
budgets = a.budgets.split(",")
store = {B: {} for B in budgets}; scatter_tot = torch.zeros(512, 512, dtype=torch.float64); n_tot = 0
log = {"args": vars(a), "config": cfg, "time_prompt_s": t_prompt, "stages": []}
Xte_all = extract(te_s, te_t, list(range(len(te_y))))


def compress_shared(S):
    if a.shared_rank == 0: return S.half().double(), 16 * 512 * 513 // 2
    e, U = torch.linalg.eigh(S); e = e.flip(0); U = U.flip(1); k = a.shared_rank
    Lk = (U[:, :k] * e[:k].clamp_min(0).sqrt()).half().double()
    R = S - Lk @ Lk.t(); dg = R.diag().clamp_min(1e-8).half().double()
    return Lk @ Lk.t() + torch.diag(dg), 16 * (512 * k + 512)


for t in range(len(incs)):
    lo, hi = bounds[t], bounds[t + 1]; new = list(range(lo, hi)); seen = list(range(hi))
    idx = ((tr_y >= lo) & (tr_y < hi)).nonzero().flatten().tolist()
    X = extract(tr_s, tr_t, idx).double(); Y = tr_y[idx]
    for c in new:
        xc = X[Y == c]; mu = xc.mean(0); xc0 = xc - mu; sc = xc0.t() @ xc0; cov = sc / max(len(xc) - 1, 1)
        scatter_tot += sc; n_tot += len(xc)
        for B in budgets:
            if B == "full":
                store[B][c] = CompressedClass(mu, cov, 0.0, 32 * 512 + 32 * 512 * 513 // 2, 512, 32, "full"); continue
            Bb = float(B) * 8
            L, lam, Wh = weighted_factor(cov, torch.eye(512, dtype=torch.float64))
            best = None
            for b in bits:
                r = max([r for r in range(0, 400) if rate_bits(512, r, b, a.b_mu, bool(a.resid)) <= Bb] or [0])
                g_ = distortion_grid(mu, cov, L, lam, Wh, [r], [b], a.b_mu, bool(a.resid))
                Dv = g_[(r, b)][1]
                if best is None or Dv < best[0]: best = (Dv, r, b)
            store[B][c] = compress_lowrank(mu, cov, L, lam, best[1], best[2], a.b_mu, bool(a.resid), 0.0)
    S_shared, shared_bits = compress_shared(scatter_tot / max(n_tot - hi, 1))
    yt_mask = te_y < hi; xt = Xte_all[yt_mask].to(dev); yt = te_y[yt_mask].to(dev)
    stage = {"task": t, "seen": hi}
    lp_txt = {}
    for Tt in [0.25, 0.32, 0.4, 0.5, 1.0]:
        lp_txt[Tt] = F.log_softmax(100.0 * xt @ TXT[:hi].t() / Tt, -1)
    stage["text"] = (lp_txt[1.0].argmax(1) == yt).float().mean().item() * 100
    Sd = S_shared.to(dev)
    for B in budgets:
        mus = torch.stack([store[B][c].mu.double() for c in seen]).to(dev)
        covs = torch.stack([store[B][c].cov().double() for c in seen]).to(dev)
        bytes_cls = (sum(store[B][c].bits for c in seen) + shared_bits) / 8 / hi
        stage[f"B{B}_bytes"] = bytes_cls
        for al in [0.0, 0.05, 0.1, 0.25, 0.5]:
            Sg = al * covs + (1 - al) * Sd.unsqueeze(0)
            Sg = Sg + 1e-4 * torch.eye(512, dtype=torch.float64, device=dev)
            Lc = torch.linalg.cholesky(Sg)
            diff = (xt.double().unsqueeze(0) - mus.unsqueeze(1))  # C x N x d
            z = torch.linalg.solve_triangular(Lc, diff.transpose(1, 2), upper=False)  # C x d x N
            vis = (-0.5 * (z ** 2).sum(1) - torch.log(Lc.diagonal(dim1=-2, dim2=-1)).sum(-1, keepdim=True)).t().float()  # N x C
            stage[f"B{B}_a{al}_vis"] = (vis.argmax(1) == yt).float().mean().item() * 100
            for Tv in [0.3, 0.45, 0.64, 1.0, 1.5]:
                lv = F.log_softmax(vis / Tv, -1)
                for Tt in [0.25, 0.32, 0.4, 0.5]:
                    for gm in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
                        s = (1 - gm) * lv + gm * lp_txt[Tt]
                        stage[f"B{B}_a{al}_Tv{Tv}_Tt{Tt}_g{gm}"] = (s.argmax(1) == yt).float().mean().item() * 100
            del Sg, Lc, diff, z
    log["stages"].append(stage)
    best_k = max((k for k in stage if k.startswith(f"B{budgets[-1]}_") and k.count("_g")), key=lambda k: stage[k])
    print(f"[t{t}] seen={hi} text={stage['text']:.2f} best({budgets[-1]})={best_k}:{stage[best_k]:.2f} ({time.time()-t0:.0f}s)", flush=True)

keys = [k for k in log["stages"][-1] if not k.endswith("_bytes") and k not in ("task", "seen")]
log["summary"] = {k: {"final": log["stages"][-1][k], "avg": sum(s[k] for s in log["stages"]) / len(log["stages"])} for k in keys}
log["bytes"] = {B: log["stages"][-1][f"B{B}_bytes"] for B in budgets}
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(log, open(a.out, "w"))
for B in budgets:
    kb = max((k for k in keys if k.startswith(f"B{B}_")), key=lambda k: log["summary"][k]["avg"])
    print(f"B={B} ({log['bytes'][B]:.0f} B/cls) best-by-avg {kb}: final={log['summary'][kb]['final']:.2f} avg={log['summary'][kb]['avg']:.2f}")

"""Prompt-Tuning Setting (proposal 6.1 / 5.x): shallow visual prompts on CLIP ViT-B/16 + compressed
Gaussian statistics replay + SDC drift compensation + pseudo-feature linear head fused with text head.

Per task t:
  1. features of current-task train images under the OLD prompt (for SDC);
  2. train prompts (shallow VPT, n_prompt tokens after CLS) + cosine classifier (init = text emb) on
     current images (augmented) + pseudo-features of old classes sampled from stored stats;
     loss = CE with additive cosine margin + lam_reg * ||P - P_prev||^2  (bounded prompt update);
  3. features of current-task train images under the NEW prompt -> SDC mean shift of old classes
     (optionally isotropic scale gamma); stats of new classes -> compress (full / ufill / drd, qrot...);
  4. linear head retrained on pseudo-features of all seen classes; evaluate on test of seen classes
     (no task id) with linear / text / fused / QDA.
"""
import argparse, json, os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import drd as _drd
from drd import *
from extract_features import load_cifar, load_imr, TEMPLATES
from transformers import CLIPModel, CLIPTokenizer
import random as _random

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="cifar100")
p.add_argument("--tasks", type=int, default=10)
p.add_argument("--method", default="ufill", choices=["full", "ufill", "drd", "mean", "diag"])
p.add_argument("--budget", type=float, default=4096)
p.add_argument("--bits", default="2,3,4,6,8")
p.add_argument("--qrot", type=int, default=1)
p.add_argument("--b_mu", type=int, default=8)
p.add_argument("--n_prompt", type=int, default=10)
p.add_argument("--no_prompt", type=int, default=0, help="frozen encoder (sanity: should match cil_frozen)")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr_p", type=float, default=5e-3)
p.add_argument("--lr_c", type=float, default=1e-3)
p.add_argument("--lam_reg", type=float, default=0.0, help="L2 pull of prompt toward previous task's prompt")
p.add_argument("--first_only", type=int, default=0, help="train prompt only on task 0 then freeze")
p.add_argument("--margin", type=float, default=0.1)
p.add_argument("--scale", type=float, default=20.0)
p.add_argument("--n_old", type=int, default=64, help="pseudo old-class features per batch")
p.add_argument("--sdc", type=int, default=1)
p.add_argument("--sdc_scale", type=int, default=0, help="also isotropic covariance scale gamma")
p.add_argument("--head_epochs", type=int, default=100)
p.add_argument("--head_lr", type=float, default=1e-2)
p.add_argument("--n_pseudo", type=int, default=256)
p.add_argument("--seed", type=int, default=1993)
p.add_argument("--workers", type=int, default=10)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--out", default="")
a = p.parse_args()
torch.set_num_threads(a.threads); set_seed(a.seed); _random.seed(a.seed)
dev = "cuda"
if a.qrot:
    _drd.QROT, _ = torch.linalg.qr(torch.randn(512, 512, generator=torch.Generator().manual_seed(12345), dtype=torch.float64))
bits = [int(b) for b in a.bits.split(",")]
B_bits = a.budget * 8

# ------------------------------------------------------------------ data
data, names = load_cifar() if a.dataset == "cifar100" else load_imr()
tr_img, tr_y = data["train"]; te_img, te_y = data["test"]
tr_y = torch.tensor(tr_y); te_y = torch.tensor(te_y)
C = len(names)
order = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_orders.json")))[a.dataset]
per = C // a.tasks
task_cls = [order[i * per:(i + 1) * per] for i in range(a.tasks)]
small = a.dataset == "cifar100"


def aug(img):
    img = img.convert("RGB")
    if small:
        w, h = img.size
        pad = Image.new("RGB", (w + 8, h + 8)); pad.paste(img, (4, 4))
        x, y = _random.randint(0, 8), _random.randint(0, 8)
        img = pad.crop((x, y, x + w, y + h))
    else:
        w, h = img.size; s = _random.uniform(0.6, 1.0)
        cw, ch = int(w * math.sqrt(s)), int(h * math.sqrt(s))
        x, y = _random.randint(0, w - cw), _random.randint(0, h - ch)
        img = img.crop((x, y, x + cw, y + ch))
    if _random.random() < 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


class DS(torch.utils.data.Dataset):
    def __init__(self, idx, imgs, ys, train):
        self.idx, self.imgs, self.ys, self.train = idx, imgs, ys, train
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]; im = decode(self.imgs[j])
        if self.train: im = aug(im)
        return pil_to_clip_tensor(im), self.ys[j]


def loader(idx, imgs, ys, train):
    return torch.utils.data.DataLoader(DS(idx, imgs, ys, train), batch_size=a.bs if train else 256, shuffle=train,
                                       num_workers=a.workers, drop_last=train, persistent_workers=False)

# ------------------------------------------------------------------ model
clip = CLIPModel.from_pretrained(CLIP_PATH).to(dev).eval()
for q in clip.parameters(): q.requires_grad_(False)
tok = CLIPTokenizer.from_pretrained(CLIP_PATH)
with torch.no_grad():
    T = []
    for n in names:
        t = tok([tp.format(n) for tp in TEMPLATES], padding=True, return_tensors="pt").to(dev)
        T.append(F.normalize(F.normalize(clip.get_text_features(**t).float(), dim=-1).mean(0), dim=0))
    TXT = torch.stack(T)
vm = clip.vision_model
P = torch.nn.Parameter(torch.randn(1, a.n_prompt, vm.config.hidden_size, device=dev) * 0.02)


def encode(px, prompt=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = vm.embeddings(px)
        if prompt is not None and not a.no_prompt:
            h = torch.cat([h[:, :1], prompt.expand(h.shape[0], -1, -1).to(h.dtype), h[:, 1:]], 1)
        h = vm.pre_layrnorm(h)
        h = vm.encoder(inputs_embeds=h)[0]
        f = clip.visual_projection(vm.post_layernorm(h[:, 0]))
    return F.normalize(f.float(), dim=-1)


@torch.no_grad()
def extract(idx, imgs, ys, prompt):
    fs, ls = [], []
    for x, y in loader(idx, imgs, ys, False):
        fs.append(encode(x.to(dev, non_blocking=True), prompt).cpu()); ls.append(y)
    return torch.cat(fs), torch.cat(ls)

# ------------------------------------------------------------------ compression of new classes
def compress_new(mus, covs, new):
    out = {}
    if a.method == "full":
        for c in new: out[c] = CompressedClass(mus[c], covs[c], 0.0, 32 * 512 + 32 * 512 * 513 // 2, 512, 32, "full")
        return out
    if a.method == "diag":
        for c in new: out[c] = CompressedClass(mus[c], None, 0.0, 32 * 1024, 0, 32, "diag", var=covs[c].diag().clamp_min(1e-8))
        return out
    if a.method == "mean":
        for c in new: out[c] = compress_lowrank(mus[c], covs[c], None, None, 0, 8, a.b_mu, True)
        return out
    I = torch.eye(512, dtype=torch.float64); grids, facs = {}, {}
    for c in new:
        L, lam, Wh = weighted_factor(covs[c], I)
        g = distortion_grid(mus[c], covs[c], L, lam, Wh, list(range(0, 257)), bits, a.b_mu, True)
        grids[c] = [(R, Dv, cfg) for cfg, (R, Dv) in g.items()]; facs[c] = (L, lam)
    if a.method == "drd":
        alloc, _ = greedy_allocate(grids, B_bits * len(new))
    else:  # ufill
        best = None
        for b in bits:
            tot = B_bits * len(new)
            r0 = max([r for r in range(0, 256) if rate_bits(512, r, b, a.b_mu) * len(new) <= tot] or [0])
            extra = int((tot - rate_bits(512, r0, b, a.b_mu) * len(new)) // (512 * b + B_SCALE))
            al = {c: (r0 + (1 if i < extra else 0), b) for i, c in enumerate(new)}
            Dt = sum(dict((cfg, Dv) for _, Dv, cfg in grids[c])[al[c]] for c in new)
            if best is None or Dt < best[0]: best = (Dt, al)
        alloc = best[1]
    for c in new:
        r, b = alloc[c]; L, lam = facs[c]
        out[c] = compress_lowrank(mus[c], covs[c], L, lam, r, b, a.b_mu, True)
    return out


def shift_mean(cc, delta, gamma=1.0):
    mu = cc.mu.double() + delta.double()
    if cc.kind in ("full", "diag", "shared"):
        cc.mu = mu
    else:
        cc.mu = quant_mean(mu, a.b_mu)  # re-store at the same precision
    if gamma != 1.0:
        if cc.kind == "full": cc.L = cc.L * gamma ** 2
        elif cc.kind == "diag": cc.var = cc.var * gamma ** 2
        else:
            if cc.r > 0: cc.L = cc.L * gamma
            cc.eps = cc.eps * gamma ** 2

# ------------------------------------------------------------------ main loop
store = {}; log = {"args": vars(a), "tasks": []}; t_prompt = 0.0
P_prev = P.detach().clone()
gen = torch.Generator().manual_seed(a.seed)
for t in range(a.tasks):
    new = task_cls[t]; seen = sum(task_cls[:t + 1], []); old = sum(task_cls[:t], [])
    idx = {c: i for i, c in enumerate(seen)}
    tr_idx = torch.isin(tr_y, torch.tensor(new)).nonzero().flatten().tolist()
    train_prompt = not a.no_prompt and not (a.first_only and t > 0)
    if a.sdc and t > 0 and train_prompt:
        f_old, _ = extract(tr_idx, tr_img, tr_y, P.detach())
    t0 = time.time()
    if train_prompt:
        W = torch.nn.Parameter(TXT[seen].clone())
        opt = torch.optim.AdamW([{"params": [P], "lr": a.lr_p, "weight_decay": 0.0},
                                 {"params": [W], "lr": a.lr_c, "weight_decay": 0.0}])
        dl = loader(tr_idx, tr_img, tr_y, True)
        nsteps = a.epochs * len(dl); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr_p, a.lr_c], total_steps=nsteps, pct_start=0.1)
        ymap = torch.full((C,), -1, dtype=torch.long); ymap[torch.tensor(seen)] = torch.arange(len(seen))
        for ep in range(a.epochs):
            for x, y in dl:
                f = encode(x.to(dev, non_blocking=True), P)
                yy = ymap[y].to(dev)
                if old and a.n_old > 0:
                    oc = torch.tensor(old)[torch.randint(len(old), (a.n_old,), generator=gen)]
                    fo = torch.stack([store[c].sample(1, gen)[0] for c in oc.tolist()]).to(dev)
                    f = torch.cat([f, F.normalize(fo, dim=-1)]); yy = torch.cat([yy, ymap[oc].to(dev)])
                cos = f @ F.normalize(W, dim=-1).t()
                logits = a.scale * (cos - a.margin * F.one_hot(yy, len(seen)))
                loss = F.cross_entropy(logits, yy)
                if a.lam_reg > 0 and t > 0: loss = loss + a.lam_reg * ((P - P_prev) ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        pchg = (P.detach() - P_prev).norm().item()
        P_prev = P.detach().clone()
    else:
        pchg = 0.0
    t_prompt += time.time() - t0
    f_new, y_new = extract(tr_idx, tr_img, tr_y, P.detach())
    drift = {}
    if a.sdc and t > 0 and train_prompt:
        D = f_new - f_old; dnorm = D.norm(dim=1).mean().item()
        for c in old:
            d2 = ((f_old - store[c].mu.float()) ** 2).sum(1)
            w = torch.exp(-d2 / (2 * d2.median().clamp_min(1e-8) * 0.25))  # sigma^2 = median/4
            dm = (w[:, None] * D).sum(0) / w.sum().clamp_min(1e-12)
            g = 1.0
            if a.sdc_scale:
                g = math.sqrt(f_new.var(0).sum().item() / max(f_old.var(0).sum().item(), 1e-12))
            shift_mean(store[c], dm, g)
        drift = {"mean_feature_drift": dnorm}
    mus, covs, _ = class_stats(f_new, y_new, new)
    store.update(compress_new(mus, covs, new))
    # linear head on pseudo features
    head = torch.nn.Linear(512, len(seen)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.head_lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.head_epochs)
    for ep in range(a.head_epochs):
        xs = torch.cat([store[c].sample(a.n_pseudo, gen) for c in seen]).to(dev)
        ys = torch.cat([torch.full((a.n_pseudo,), idx[c]) for c in seen]).to(dev)
        perm = torch.randperm(len(xs), device=dev)
        for i in range(0, len(xs), 512):
            j = perm[i:i + 512]; l = F.cross_entropy(head(xs[j]), ys[j]); opt.zero_grad(); l.backward(); opt.step()
        sch.step()
    # evaluation
    te_idx = torch.isin(te_y, torch.tensor(seen)).nonzero().flatten().tolist()
    xt, yt = extract(te_idx, te_img, te_y, P.detach())
    yi = torch.tensor([idx[c] for c in yt.tolist()])
    res = {}
    with torch.no_grad():
        lp_lin = F.log_softmax(head(xt.to(dev)).cpu(), -1)
        lp_txt = F.log_softmax(100.0 * xt @ TXT[seen].cpu().t(), -1)
        for bt in [0.0, 0.5, 0.8, 0.9, 1.0]:
            pred = ((1 - bt) * lp_txt + bt * lp_lin).argmax(1)
            res[f"beta{bt}"] = (pred == yi).float().mean().item()
            res[f"beta{bt}_per_task"] = [(pred == yi)[torch.isin(yt, torch.tensor(task_cls[j]))].float().mean().item() for j in range(t + 1)]
        xtd = xt.double().to(dev); scores = torch.empty(len(xt), len(seen))
        for c in seen:
            S = store[c].cov().double().to(dev); tr = S.trace() / 512
            S = 0.8 * S + (0.2 * tr + 1e-6 * tr.clamp_min(1e-8)) * torch.eye(512, dtype=S.dtype, device=dev)
            Lc, info_ = torch.linalg.cholesky_ex(S); jit = 1e-6
            if not torch.isfinite(S).all(): raise RuntimeError(f"non-finite covariance for class {c}")
            while info_.item() != 0:
                jit *= 10; Lc, info_ = torch.linalg.cholesky_ex(S + jit * tr * torch.eye(512, dtype=S.dtype, device=dev))
            z = torch.linalg.solve_triangular(Lc, (xtd - store[c].mu.double().to(dev)).t(), upper=False)
            scores[:, idx[c]] = (-0.5 * (z ** 2).sum(0) - torch.log(Lc.diagonal()).sum()).float().cpu()
        pq = scores.argmax(1)
        res["qda0.2"] = (pq == yi).float().mean().item()
        res["qda0.2_per_task"] = [(pq == yi)[torch.isin(yt, torch.tensor(task_cls[j]))].float().mean().item() for j in range(t + 1)]
    res.update(drift); res["bytes_per_class"] = sum(store[c].bits for c in seen) / 8 / len(seen)
    res["prompt_norm_change"] = pchg
    log["tasks"].append(res)
    print(f"[t{t}] " + " ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float)), flush=True)


def summ(key):
    accs = [r[key] for r in log["tasks"]]; pt = [r[key + "_per_task"] for r in log["tasks"]]; T = len(pt)
    fg = [max(pt[i][j] for i in range(j, T - 1)) - pt[T - 1][j] for j in range(T - 1)]
    return {"final": accs[-1], "avg_inc": sum(accs) / T, "forgetting": sum(fg) / max(len(fg), 1)}
log["summary"] = {k: summ(k) for k in ["beta0.0", "beta0.5", "beta0.8", "beta0.9", "beta1.0", "qda0.2"]}
log["bytes_per_class"] = log["tasks"][-1]["bytes_per_class"]
log["time"] = {"compress_s": 0.0, "train_s": t_prompt}
print(json.dumps(log["summary"]))
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(log, open(a.out, "w"), indent=1)

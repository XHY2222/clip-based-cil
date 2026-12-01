import json, os, torch, torch.nn.functional as F
R = '/user/xiaohuiyu/clip-based-cil/results/route3'
K = 5


def avg_rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spear(x, y):
    rx, ry = avg_rank(x), avg_rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((a - my) ** 2 for a in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float('nan')


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rowmat(j):
    ix = torch.tensor(j['conf_order'])
    C = len(ix)
    M = torch.zeros(C, C)
    M[ix[:, None], ix[None, :]] = torch.tensor(j['conf']).float()
    return M / M.sum(1, keepdim=True).clamp_min(1)


print('Offline check (val split 0): does the extra confusion / margin loss of compressed stats vs full cov concentrate on similar classes?')
print('topK = share of added confusion mass on each class K=%d nearest neighbours (random expectation K/(C-1)); pair = Spearman(similarity, added confusion) over ordered pairs; mrg_* = Spearman(per-class margin drop, x)' % K)
for ds in ['cifar224', 'imagenetr']:
    full = load('%s/%s/cls_E_full.json' % (R, ds))
    if full is None or 'conf' not in full:
        print(ds, 'cls_E_full with conf missing')
        continue
    Dd = torch.load('features/%s_laion_tap.pt' % ds)
    T = F.normalize(Dd['text'].float(), dim=-1)
    X = F.normalize(Dd['train']['x'].float(), dim=-1)
    Y = Dd['train']['y'].long()
    C = T.shape[0]
    P = F.normalize(torch.stack([X[Y == c].mean(0) for c in range(C)]), dim=-1)
    sims = {'prot': P @ P.t(), 'txt': T @ T.t()}
    off = ~torch.eye(C, dtype=torch.bool)
    nbr = {k: (S.masked_fill(~off, -9.0)).topk(K, dim=1).indices for k, S in sims.items()}
    Rf = rowmat(full)
    mf = full['class_margin']
    basel = Rf * off
    btot = basel.sum().item()
    print('%s full-cov baseline: offdiag confusion per class=%.3f | ' % (ds, btot / C) + ' | '.join(
        '%s topK share=%.3f' % (k, basel.gather(1, nbr[k]).sum().item() / btot) for k in sims))
    for tag in ['A', 'B', 'Chead', 'Cmd']:
        for B in [1024, 2048, 4096, 8192]:
            j = load('%s/%s/cls_%s_B%d.json' % (R, ds, tag, B))
            if j is None or 'conf' not in j:
                continue
            dC = rowmat(j) - Rf
            add = dC.clamp_min(0) * off
            tot = add.sum().item()
            parts = []
            for k, S in sims.items():
                share = add.gather(1, nbr[k]).sum().item() / tot if tot > 0 else float('nan')
                parts.append('%s topK=%.3f(rand %.3f) pair=%+.2f' % (k, share, K / (C - 1), spear(S[off].tolist(), dC[off].tolist())))
            onbase = (add * (basel > 0)).sum().item() / tot if tot > 0 else float('nan')
            parts.append('on pairs already confused in full=%.3f (those pairs=%.3f of offdiag)' % (onbase, ((basel > 0).sum().item()) / (C * (C - 1))))
            cs = [c for c in mf if c in j['class_margin']]
            dm = [mf[c] - j['class_margin'][c] for c in cs]
            rel = [(mf[c] - j['class_margin'][c]) / max(abs(mf[c]), 1e-6) for c in cs]
            m0 = ' rel_prot_nn1=%+.2f rel_fullmargin=%+.2f' % (spear([sims['prot'][int(c)].masked_fill(~off[int(c)], -9.0).max().item() for c in cs], rel), spear([mf[c] for c in cs], rel))
            m = m0 + ' mrg_prot_nn1=%+.2f mrg_txt_nn1=%+.2f mrg_fullmargin=%+.2f' % (
                spear([sims['prot'][int(c)].masked_fill(~off[int(c)], -9.0).max().item() for c in cs], dm),
                spear([sims['txt'][int(c)].masked_fill(~off[int(c)], -9.0).max().item() for c in cs], dm),
                spear([mf[c] for c in cs], dm))
            if 'alloc' in j:
                m += ' mrg_D=%+.2f' % spear([j['alloc'][c]['D'] for c in cs if c in j['alloc']], [d for c, d in zip(cs, dm) if c in j['alloc']])
            print('%-9s %-6s %5dB meanmrgdrop=%+.3f added=%.3f | %s |%s' % (ds, tag, B, sum(dm) / len(dm), tot / C, ' | '.join(parts), m))

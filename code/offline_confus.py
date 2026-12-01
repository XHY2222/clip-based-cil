import json, os, torch, torch.nn.functional as F
R = '/user/xiaohuiyu/clip-based-cil/results'


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def spear(x, y):
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((a - my) ** 2 for a in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float('nan')


def nn(S, k):
    S = S.clone()
    S.fill_diagonal_(-9.0)
    return S.topk(k, dim=1).values.mean(1).tolist()


print('Spearman(class confusability or full-cov accuracy, per-class acc drop vs full cov); val split 0; budgets 1/2/4/8 KB')
for ds in ['cifar224', 'imagenetr']:
    D = torch.load('features/%s_laion_tap.pt' % ds)
    T = F.normalize(D['text'].float(), dim=-1)
    X = F.normalize(D['train']['x'].float(), dim=-1)
    Y = D['train']['y'].long()
    C = T.shape[0]
    P = F.normalize(torch.stack([X[Y == c].mean(0) for c in range(C)]), dim=-1)
    ST, SP = T @ T.t(), P @ P.t()
    feats = {'txt_nn1': nn(ST, 1), 'txt_nn5': nn(ST, 5), 'prot_nn1': nn(SP, 1), 'prot_nn5': nn(SP, 5)}
    fp = '%s/route2/%s/cls_E_full.json' % (R, ds)
    if not os.path.exists(fp):
        print(ds, 'cls_E_full missing')
        continue
    full = json.load(open(fp))['class_acc']
    for tag in ['A', 'B', 'Chead', 'Cmd']:
        for B in [1024, 2048, 4096, 8192]:
            p = '%s/route2/%s/cls_%s_B%d.json' % (R, ds, tag, B)
            if not os.path.exists(p):
                continue
            j = json.load(open(p))['class_acc']
            cs = [c for c in full if c in j]
            drop = [full[c] - j[c] for c in cs]
            row = ' '.join('%s=%+.2f' % (k, spear([v[int(c)] for c in cs], drop)) for k, v in feats.items())
            row += ' fullacc=%+.2f' % spear([full[c] for c in cs], drop)
            print('%-9s %-6s %5dB meandrop=%+.4f %s' % (ds, tag, B, sum(drop) / len(drop), row))

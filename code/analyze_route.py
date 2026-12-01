import json, os
R = '/user/xiaohuiyu/clip-based-cil/results'
DS = ['cifar224', 'imagenetr']
BS = [1024, 2048, 4096, 8192, 16384]


def get(path):
    return json.load(open(path)) if os.path.exists(path) else None


def sm(j):
    s = j['summary']['beta1.0']
    pt = j['tasks'][-1]['beta1.0_per_task']
    return {'bytes': j['bytes_per_class'], 'final': s['final'] * 100, 'old': sum(pt[:-1]) / len(pt[:-1]) * 100, 'fgt': s['forgetting'] * 100}


def delta(p, q, key='final'):
    a, b = get(p), get(q)
    return None if a is None or b is None else sm(a)[key] - sm(b)[key]


def fmt(v):
    return '   n/a' if v is None else '%+6.2f' % v


print('PART 1: two validation splits, final acc delta vs A (equal nominal budget); columns = 1/2/4/8/16 KB')
VAR = [('B_drd', 's1_B'), ('Bintra_drd', 's1_Bintra'), ('C_head', 's1_C_head'), ('C_meandiff', 's1_C_meandiff'), ('D_head', 's1_D_head'), ('E3_pca16', 's1_E3')]
for ds in DS:
    for n0, n1 in VAR:
        r0 = [delta('%s/route/%s/%s_B%d.json' % (R, ds, n0, B), '%s/route/%s/A_ufill_B%d.json' % (R, ds, B)) for B in BS]
        r1 = [delta('%s/route2/%s/%s_B%d.json' % (R, ds, n1, B), '%s/route2/%s/s1_A_B%d.json' % (R, ds, B)) for B in BS]
        print('%-9s %-11s split0 %s | split1 %s' % (ds, n0, ' '.join(fmt(x) for x in r0), ' '.join(fmt(x) for x in r1)))

print()
print('PART 2: fixed bit-width (equal budget) vs joint rank-bit choice A, split0, final acc; value = A minus fixed-bit')
for ds in DS:
    for b in [3, 4, 8]:
        row = []
        for B in BS:
            d = delta('%s/route/%s/A_ufill_B%d.json' % (R, ds, B), '%s/route2/%s/fb%d_B%d.json' % (R, ds, b, B))
            row.append(d)
        print('%-9s fixed %d-bit  A-fixed %s' % (ds, b, ' '.join(fmt(x) for x in row)))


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


print()
print('PART 3: Spearman(per-class distortion D_c, per-class accuracy drop vs full covariance)')
for ds in DS:
    full = get('%s/route2/%s/cls_E_full.json' % (R, ds))
    if full is None:
        print(ds, 'cls_E_full missing')
        continue
    cf = full['class_acc']
    for tag in ['A', 'B', 'Chead', 'Cmd']:
        row = []
        for B in [1024, 2048, 4096, 8192]:
            j = get('%s/route2/%s/cls_%s_B%d.json' % (R, ds, tag, B))
            if j is None or 'alloc' not in j:
                row.append('   n/a')
                continue
            cs = [c for c in j['class_acc'] if c in cf and c in j['alloc']]
            D = [j['alloc'][c]['D'] for c in cs]
            drop = [cf[c] - j['class_acc'][c] for c in cs]
            row.append('%+6.2f' % spear(D, drop))
        print('%-9s %-6s rho(1/2/4/8KB) %s' % (ds, tag, ' '.join(row)))

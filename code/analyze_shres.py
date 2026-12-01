"""route_s8: shared covariance shape residual (rho*S_shared, S_shared fp16 rank-k+diag, bytes amortised and charged)
vs A (isotropic residual), byte-matched. Final acc delta vs A, val splits 0/1; also forgetting delta and mean per-class rank."""
import json, os
R = '/user/xiaohuiyu/clip-based-cil/results'
BS = [1024, 2048, 4096, 8192]


def get(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fin(j):
    s = j['summary']['beta1.0']; return s['final'] * 100, s['forgetting'] * 100


for ds in ['cifar224', 'imagenetr']:
    base = {0: '%s/route/%s/A_ufill_B%%d.json' % (R, ds), 1: '%s/route2/%s/s1_A_B%%d.json' % (R, ds)}
    full = get('%s/route3/%s/cls_E_full.json' % (R, ds))
    print('%s  (full cov split0 final=%.2f)' % (ds, fin(full)[0] if full else float('nan')))
    for k in [8, 16, 32]:
        for vs in [0, 1]:
            row = []
            for B in BS:
                a, j = get(base[vs] % B), get('%s/route3/%s/shres_k%d_s%d_B%d.json' % (R, ds, k, vs, B))
                if a is None or j is None:
                    row.append('        n/a        '); continue
                fa, fj = fin(a), fin(j)
                row.append('%+5.2f fgt%+5.2f r%-4.1f' % (fj[0] - fa[0], fj[1] - fa[1], j['alloc_stats']['r_mean']))
            bpc = get('%s/route3/%s/shres_k%d_s%d_B%d.json' % (R, ds, k, vs, 1024))
            print('  k=%-2d split%d 1/2/4/8KB  %s   (B/cls@1KB=%s)' % (k, vs, ' | '.join(row), '%.0f' % bpc['bytes_per_class'] if bpc else 'n/a'))

"""route_s7: lower mean bit-width to buy covariance rank. Final acc delta vs A (b_mu=8), val splits 0 and 1."""
import json, os
R = '/user/xiaohuiyu/clip-based-cil/results'


def fin(p):
    return json.load(open(p))['summary']['beta1.0']['final'] * 100 if os.path.exists(p) else None


def rmean(p):
    if not os.path.exists(p):
        return None
    j = json.load(open(p)); return j.get('alloc_stats', {}).get('r_mean')


for ds in ['cifar224', 'imagenetr']:
    full = fin('%s/route3/%s/cls_E_full.json' % (R, ds))
    print('%s full=%.2f  mean-only cost (full - full+qmu): ' % (ds, full) + ' '.join(
        'b%d=%s' % (bm, '%.2f' % (full - fin('%s/route3/%s/dec_qmu%d_full.json' % (R, ds, bm))) if fin('%s/route3/%s/dec_qmu%d_full.json' % (R, ds, bm)) else 'n/a') for bm in [4, 5, 6]))
    base = {0: '%s/route/%s/A_ufill_B%%d.json' % (R, ds), 1: '%s/route2/%s/s1_A_B%%d.json' % (R, ds)}
    for bm in [4, 5, 6]:
        for vs in [0, 1]:
            row = []
            for B in [1024, 2048, 4096]:
                a, b = fin(base[vs] % B), fin('%s/route3/%s/bmu%d_A_s%d_B%d.json' % (R, ds, bm, vs, B))
                row.append('   n/a' if None in (a, b) else '%+6.2f(r%s)' % (b - a, rmean('%s/route3/%s/bmu%d_A_s%d_B%d.json' % (R, ds, bm, vs, B))))
            print('  b_mu=%d split%d  1/2/4KB %s' % (bm, vs, ' '.join(row)))

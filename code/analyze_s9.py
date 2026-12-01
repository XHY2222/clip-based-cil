"""Shared residual (k=16) minus A, final acc, per training seed x val split; seed 1993 from route_s8 / route / route2."""
import json, os
R = '/user/xiaohuiyu/clip-based-cil/results'


def fin(p):
    return json.load(open(p))['summary']['beta1.0']['final'] * 100 if os.path.exists(p) else None


for ds in ['cifar224', 'imagenetr']:
    for B in [1024, 2048]:
        cells = []
        for sd in [1993, 1994, 1995]:
            for vs in [0, 1]:
                if sd == 1993:
                    a = fin(('%s/route/%s/A_ufill_B%d.json' if vs == 0 else '%s/route2/%s/s1_A_B%d.json') % (R, ds, B))
                    b = fin('%s/route3/%s/shres_k16_s%d_B%d.json' % (R, ds, vs, B))
                else:
                    a = fin('%s/route3/%s/seed%d_A_s%d_B%d.json' % (R, ds, sd, vs, B))
                    b = fin('%s/route3/%s/seed%d_shres16_s%d_B%d.json' % (R, ds, sd, vs, B))
                cells.append(None if None in (a, b) else b - a)
        ok = [c for c in cells if c is not None]
        print('%-9s %dKB  seed x split: %s | mean=%s  positive=%d/%d' % (
            ds, B // 1024, ' '.join('   n/a' if c is None else '%+6.2f' % c for c in cells),
            '%+.2f' % (sum(ok) / len(ok)) if ok else 'n/a', sum(c > 0 for c in ok), len(ok)))

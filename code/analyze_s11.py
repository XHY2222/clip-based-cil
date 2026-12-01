"""Module 1 multi-seed: A minus fixed fp16 PCA (E3), final acc, 3 training seeds x 2 val splits, 1/2/4/8 KB."""
import json, os
R = '/user/xiaohuiyu/clip-based-cil/results'


def fin(p):
    return json.load(open(p))['summary']['beta1.0']['final'] * 100 if os.path.exists(p) else None


for ds in ['cifar224', 'imagenetr']:
    for B in [1024, 2048, 4096, 8192]:
        cells = []
        for sd in [1993, 1994, 1995]:
            for vs in [0, 1]:
                if sd == 1993:
                    a = fin(('%s/route/%s/A_ufill_B%d.json' if vs == 0 else '%s/route2/%s/s1_A_B%d.json') % (R, ds, B))
                    e = fin(('%s/route/%s/E3_pca16_B%d.json' if vs == 0 else '%s/route2/%s/s1_E3_B%d.json') % (R, ds, B))
                else:
                    a = fin('%s/route3/%s/seed%d_A_s%d_B%d.json' % (R, ds, sd, vs, B))
                    e = fin('%s/route3/%s/seed%d_E3_s%d_B%d.json' % (R, ds, sd, vs, B))
                cells.append(None if None in (a, e) else a - e)
        ok = [c for c in cells if c is not None]
        print('%-9s %dKB  %s | mean=%s positive=%d/%d' % (ds, B // 1024, ' '.join('   n/a' if c is None else '%+6.2f' % c for c in cells),
              '%+.2f' % (sum(ok) / len(ok)) if ok else 'n/a', sum(c > 0 for c in ok), len(ok)))

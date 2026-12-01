"""Mechanism test: shared residual (k=16) gain vs samples per class on CIFAR-100 (val splits 0/1, seed 1993).
n=all (~450/class) taken from route_s8 / route / route2."""
import json, os
R = '/user/xiaohuiyu/clip-based-cil/results'


def fs(p):
    if not os.path.exists(p):
        return None
    s = json.load(open(p))['summary']['beta1.0']; return s['final'] * 100, s['forgetting'] * 100


for n in ['all', 100, 50]:
    for vs in [0, 1]:
        full = fs('%s/route3/cifar224/cls_E_full.json' % R) if (n == 'all' and vs == 0) else (None if n == 'all' else fs('%s/route3/cifar224/npc%s_full_s%d.json' % (R, n, vs)))
        row = []
        for B in [1024, 2048, 4096]:
            if n == 'all':
                a = fs(('%s/route/cifar224/A_ufill_B%d.json' if vs == 0 else '%s/route2/cifar224/s1_A_B%d.json') % (R, B))
                b = fs('%s/route3/cifar224/shres_k16_s%d_B%d.json' % (R, vs, B))
            else:
                a = fs('%s/route3/cifar224/npc%s_A_s%d_B%d.json' % (R, n, vs, B))
                b = fs('%s/route3/cifar224/npc%s_shres16_s%d_B%d.json' % (R, n, vs, B))
            row.append('   n/a' if None in (a, b) else 'A=%.2f gain=%+.2f fgt%+.2f gap_to_full=%s' % (
                a[0], b[0] - a[0], b[1] - a[1], '%.2f' % (full[0] - a[0]) if full else 'n/a'))
        print('n=%-4s split%d full=%s | %s' % (n, vs, '%.2f' % full[0] if full else 'n/a', ' | '.join(row)))

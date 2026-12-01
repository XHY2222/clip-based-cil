"""Final method (deep VPT + dual path + Module 1 low-bit/high-rank PCA + Module 2 shared-shape residual), TAP b0 setting.
Step 1: per (dataset, budget) pick shared_rank in {32,16} and fusion key by max VALIDATION final acc; write frozen selection.
Step 2: only then read the TEST result for the frozen choice. TAP reproduced: CIFAR-100 84.16/89.84, ImageNet-R 83.07/88.06."""
import json, os
R = 'results/final_v4'
TAP = {'cifar224': (84.16, 89.84), 'imagenetr': (83.07, 88.06)}
BUD = ['1024', '1536', '2048', '4096', '8192', '16384', '32768', 'full']
L = lambda p: json.load(open(p))
sel = {}
for ds in TAP:
    for B in BUD:
        best = None
        for sr in [32, 16]:
            j = L('%s/val_%s_sr%d.json' % (R, ds, sr))
            for k, v in j['summary'].items():
                if k.startswith('B%s_' % B) and (best is None or v['final'] > best[0]):
                    best = (v['final'], sr, k, v['avg'], j['bytes'].get(B))
        sel['%s|%s' % (ds, B)] = {'shared_rank': best[1], 'key': best[2], 'val_final': best[0], 'val_avg': best[3], 'val_bytes': best[4]}
json.dump(sel, open('%s/selection_frozen_before_test.json' % R, 'w'), indent=1)
print('selection frozen ->', '%s/selection_frozen_before_test.json' % R)
for ds in TAP:
    print('\n%s  (TAP final %.2f / avg %.2f)' % (ds, *TAP[ds]))
    print('  budget  bytes/cls  sr  test final (dTAP)  test avg (dTAP)  | val final  key')
    for B in BUD:
        s = sel['%s|%s' % (ds, B)]
        j = L('%s/test_%s_sr%d.json' % (R, ds, s['shared_rank']))
        t = j['summary'][s['key']]
        print('  %-6s %9s  %2d  %6.2f (%+.2f)     %6.2f (%+.2f)   | %6.2f  %s' % (
            B, '%.0f' % j['bytes'][B] if B in j['bytes'] else 'n/a', s['shared_rank'], t['final'], t['final'] - TAP[ds][0],
            t['avg'], t['avg'] - TAP[ds][1], s['val_final'], s['key']))

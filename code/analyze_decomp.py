"""Stage-1 decomposition (val split 0): how much of the compressed-memory gap vs full cov comes from
mean quantisation vs covariance compression. Oracle runs are offline diagnostics only."""
import json, os
R = '/user/xiaohuiyu/clip-based-cil/results/route3'


def sm(p):
    if not os.path.exists(p):
        return None
    s = json.load(open(p))['summary']['beta1.0']
    return s['final'] * 100, s['forgetting'] * 100


for ds in ['cifar224', 'imagenetr']:
    full, qmu = sm('%s/%s/cls_E_full.json' % (R, ds)), sm('%s/%s/dec_qmu_full.json' % (R, ds))
    print('%s full=%s  full+8bit-mean=%s' % (ds, full, qmu))
    for B in [1024, 2048, 4096, 8192]:
        A, Ax = sm('%s/%s/cls_A_B%d.json' % (R, ds, B)), sm('%s/%s/dec_exactmu_A_B%d.json' % (R, ds, B))
        if None in (full, qmu, A, Ax):
            print('  %dKB missing' % (B // 1024)); continue
        gap = full[0] - A[0]
        print('  %dKB  A=%.2f/fgt %.2f  A+exact-mean=%.2f/fgt %.2f | gap=%.2f  mean-part(Ax-A)=%.2f  cov-part(full-Ax)=%.2f  mean-only(full-qmu)=%.2f'
              % (B // 1024, A[0], A[1], Ax[0], Ax[1], gap, Ax[0] - A[0], full[0] - Ax[0], full[0] - qmu[0]))

"""Offline mechanism check (train features, no training): after keeping each class's top-r PCA directions, how well is the
residual covariance R_c approximated by rho*S_shared (optimal rho) vs eps*I (optimal eps)? Relative Frobenius error, and
the share of R_c energy lying in the top-16 eigen-directions of S_shared."""
import torch, torch.nn.functional as F
torch.set_num_threads(2)
for ds in ['cifar224', 'imagenetr']:
    D = torch.load('features/%s_laion_tap.pt' % ds)
    X = F.normalize(D['train']['x'].double(), dim=-1); Y = D['train']['y'].long(); C = int(Y.max()) + 1; d = X.shape[1]
    covs, sc, nn = [], torch.zeros(d, d, dtype=torch.float64), 0
    for c in range(C):
        xc = X[Y == c]; x0 = xc - xc.mean(0); cv = x0.t() @ x0 / (len(xc) - 1); covs.append(cv); sc += cv * (len(xc) - 1); nn += len(xc) - 1
    S = sc / nn; es, Us = torch.linalg.eigh(S); U16 = Us[:, -16:]
    for r in [3, 8]:
        e_iso, e_sh, share, share_rand = [], [], [], []
        for cv in covs:
            e, U = torch.linalg.eigh(cv); P = U[:, -r:]
            Rc = cv - P @ torch.diag(e[-r:]) @ P.t()
            Q = torch.eye(d, dtype=cv.dtype) - P @ P.t(); Sq = Q @ S @ Q   # shared shape restricted to the truncated subspace
            nr = Rc.norm()
            eps = torch.trace(Rc) / torch.trace(Q); e_iso.append(((Rc - eps * Q).norm() / nr).item())
            rho = (Rc * Sq).sum() / (Sq * Sq).sum(); e_sh.append(((Rc - rho * Sq).norm() / nr).item())
            share.append((torch.trace(U16.t() @ Rc @ U16) / torch.trace(Rc)).item())
        m = lambda v: sum(v) / len(v)
        print('%-9s r=%d  rel.err iso=%.3f shared=%.3f (shared better on %d/%d classes) | tail energy in top-16 shared dirs=%.3f (random 16 dirs ~%.3f)'
              % (ds, r, m(e_iso), m(e_sh), sum(a < b for a, b in zip(e_sh, e_iso)), C, m(share), 16 / d))

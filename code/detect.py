"""Wallet feature extraction and risk detectors (LR, RF, XGBoost, MLP, GraphSAGE)."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_fscore_support,
                             precision_recall_curve, roc_curve)
import xgboost as xgb
from ledger import TRANSFER, SWAP, BRIDGE, DEPOSIT, CALL, WITHDRAW, ACCOUNT, EXCHANGE

FEATURE_NAMES = ["log_outdeg", "log_indeg", "log_uniq_out", "log_uniq_in", "log_usd_in", "log_usd_out",
                 "log_max_in", "flow_ratio", "log_lifetime", "log_iat_mean", "iat_cv", "frac_to_ex",
                 "frac_from_ex", "frac_swap", "frac_bridge", "frac_call", "frac_failed", "first_fund_ex",
                 "fast_fwd_frac", "log_age_at_T"]


def features(L):
    N = L.N
    s, d, ty, t, usd = L.src, L.dst, L.typ, L.t, L.usd
    outdeg = np.bincount(s, minlength=N).astype(float)
    indeg = np.bincount(d, minlength=N).astype(float)
    pairs = np.unique(np.stack([s, d], 1), axis=0)
    uo = np.bincount(pairs[:, 0], minlength=N); ui = np.bincount(pairs[:, 1], minlength=N)
    usd_in = np.bincount(d, usd, N); usd_out = np.bincount(s, usd, N)
    max_in = np.zeros(N); np.maximum.at(max_in, d, usd)
    # per-node time stats over incident events
    nodes = np.concatenate([s, d]); tt = np.concatenate([t, t])
    is_in = np.concatenate([np.zeros(L.M, bool), np.ones(L.M, bool)])
    o = np.lexsort((tt, nodes)); nodes, tt, is_in = nodes[o], tt[o], is_in[o]
    first = np.full(N, np.nan); last = np.full(N, np.nan)
    gstart = np.r_[True, nodes[1:] != nodes[:-1]]
    gend = np.r_[nodes[1:] != nodes[:-1], True]
    first[nodes[gstart]] = tt[gstart]; last[nodes[gend]] = tt[gend]
    gap = np.diff(tt, prepend=np.nan); gap[gstart] = np.nan
    cnt = np.bincount(nodes, ~np.isnan(gap), N)
    gs = np.bincount(nodes, np.nan_to_num(gap), N); gs2 = np.bincount(nodes, np.nan_to_num(gap) ** 2, N)
    iat_mean = np.where(cnt > 0, gs / np.maximum(cnt, 1), 0)
    iat_std = np.sqrt(np.maximum(np.where(cnt > 0, gs2 / np.maximum(cnt, 1), 0) - iat_mean ** 2, 0))
    # fast forward: out-usd sent within 6h of latest incoming
    BIG = 1e9
    base = nodes * BIG
    val = np.where(is_in, base + tt, base - 1)
    lastin = np.maximum.accumulate(val) - base
    lastin = np.where(lastin < 0, np.nan, lastin)
    out_mask = ~is_in
    # map back usd for out events
    eidx = np.concatenate([np.arange(L.M), np.arange(L.M)])[o]
    fast = out_mask & ~np.isnan(lastin) & (tt - np.nan_to_num(lastin, nan=-1e18) < 6 * 3600)
    fast_usd = np.bincount(nodes[fast], usd[eidx[fast]], N)
    kd = L.kind[d]; ks = L.kind[s]
    to_ex = np.bincount(s, (kd == EXCHANGE).astype(float), N)
    from_ex = np.bincount(d, (ks == EXCHANGE).astype(float), N)
    n_sw = np.bincount(s, (ty == SWAP).astype(float), N)
    n_br = np.bincount(s, (ty == BRIDGE).astype(float), N)
    n_ca = np.bincount(s, (ty == CALL).astype(float), N)
    n_fa = np.bincount(s, (L.status == 0).astype(float), N)
    # first incoming from exchange
    first_in = np.full(N, -1)
    o2 = np.lexsort((L.ord, d)); dd = d[o2]
    fs = np.r_[True, dd[1:] != dd[:-1]]
    first_in[dd[fs]] = o2[fs]
    ffe = np.where(first_in >= 0, (L.kind[s[np.maximum(first_in, 0)]] == EXCHANGE), False).astype(float)
    od = np.maximum(outdeg, 1); idg = np.maximum(indeg, 1)
    F = np.stack([np.log1p(outdeg), np.log1p(indeg), np.log1p(uo), np.log1p(ui), np.log1p(usd_in), np.log1p(usd_out),
                  np.log1p(max_in), np.log1p(usd_out) - np.log1p(usd_in), np.log1p(np.nan_to_num(last - first)),
                  np.log1p(iat_mean), iat_std / np.maximum(iat_mean, 1), to_ex / od, from_ex / idg, n_sw / od,
                  n_br / od, n_ca / od, n_fa / od, ffe, fast_usd / np.maximum(usd_out, 1),
                  np.log1p(np.nan_to_num(L.T - first))], 1)
    return np.nan_to_num(F)


def split_nodes(L, rng):
    """Group/time-aware split: illicit accounts follow their incident's time; benign random."""
    T = L.T
    inc_t = {i['id']: i['t0'] for i in L.incidents}
    owner = np.full(L.N, -1)
    for e in np.flatnonzero(L.inc != -1):
        k = L.inc[e] if L.inc[e] >= 0 else -2 - L.inc[e]
        for v in (L.src[e], L.dst[e]):
            if L.label[v] == 1 and owner[v] < 0:
                owner[v] = k
    part = np.full(L.N, -1)
    acc = np.flatnonzero((L.kind == ACCOUNT) & ((L.outdeg + L.indeg) > 0))
    r = rng.random(L.N)
    for v in acc:
        if L.label[v] == 1 and owner[v] >= 0:
            f = inc_t[owner[v]] / T
            part[v] = 0 if f < 0.6 else (1 if f < 0.75 else 2)
        else:
            part[v] = 0 if r[v] < 0.6 else (1 if r[v] < 0.75 else 2)
    inc_part = {i['id']: (0 if i['t0'] / T < 0.6 else (1 if i['t0'] / T < 0.75 else 2)) for i in L.incidents}
    return part, inc_part


def norm_adj(L):
    m = L.src != L.dst
    r = np.concatenate([L.src[m], L.dst[m]]); c = np.concatenate([L.dst[m], L.src[m]])
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(L.N, L.N)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    Dinv = sp.diags(1.0 / np.maximum(deg, 1))
    return (Dinv @ A).tocsr()


class GraphSAGE:
    """Two-layer GraphSAGE (mean aggregator) trained full-batch with Adam; numpy implementation."""

    def __init__(self, d_in, h=64, lr=0.01, epochs=300, wd=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        g = lambda a, b: rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b))
        self.P = dict(W1s=g(d_in, h), W1n=g(d_in, h), b1=np.zeros(h), W2s=g(h, h), W2n=g(h, h), b2=np.zeros(h),
                      w=g(h, 1)[:, 0], b=np.zeros(1))
        self.lr, self.epochs, self.wd = lr, epochs, wd

    def _fwd(self, X, AX, A):
        P = self.P
        Z1 = X @ P['W1s'] + AX @ P['W1n'] + P['b1']; H1 = np.maximum(Z1, 0)
        AH1 = A @ H1
        Z2 = H1 @ P['W2s'] + AH1 @ P['W2n'] + P['b2']; H2 = np.maximum(Z2, 0)
        n = np.linalg.norm(H2, axis=1, keepdims=True) + 1e-9
        Hn = H2 / n
        logit = Hn @ P['w'] * 5 + P['b'][0]
        return Z1, H1, AH1, Z2, H2, n, Hn, logit

    def fit(self, X, A, y, mask):
        AX = A @ X; self.AX = AX
        m = {k: np.zeros_like(v) for k, v in self.P.items()}; v2 = {k: np.zeros_like(v) for k, v in self.P.items()}
        idx = np.flatnonzero(mask); yy = y[idx]
        pw = (len(yy) - yy.sum()) / max(yy.sum(), 1)
        wts = np.where(yy == 1, pw, 1.0); wts /= wts.sum()
        for ep in range(1, self.epochs + 1):
            Z1, H1, AH1, Z2, H2, n, Hn, logit = self._fwd(X, AX, A)
            p = 1 / (1 + np.exp(-logit[idx]))
            dlog = np.zeros(len(X)); dlog[idx] = (p - yy) * wts
            P = self.P; G = {}
            G['b'] = np.array([dlog.sum()])
            G['w'] = Hn.T @ dlog * 5
            dHn = np.outer(dlog, P['w']) * 5
            dH2 = (dHn - Hn * (dHn * Hn).sum(1, keepdims=True)) / n
            dZ2 = dH2 * (Z2 > 0)
            G['W2s'] = H1.T @ dZ2; G['W2n'] = AH1.T @ dZ2; G['b2'] = dZ2.sum(0)
            dH1 = dZ2 @ P['W2s'].T + A.T @ (dZ2 @ P['W2n'].T)
            dZ1 = dH1 * (Z1 > 0)
            G['W1s'] = X.T @ dZ1; G['W1n'] = AX.T @ dZ1; G['b1'] = dZ1.sum(0)
            for k in P:
                g = G[k] + (self.wd * P[k] if P[k].ndim > 1 else 0)
                m[k] = .9 * m[k] + .1 * g; v2[k] = .999 * v2[k] + .001 * g * g
                P[k] -= self.lr * (m[k] / (1 - .9 ** ep)) / (np.sqrt(v2[k] / (1 - .999 ** ep)) + 1e-8)
        return self

    def predict(self, X, A):
        out = self._fwd(X, A @ X, A)
        self.emb = out[6]
        return 1 / (1 + np.exp(-out[7]))


def evaluate(y, p, thr):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= thr, average='binary', zero_division=0)
    return dict(prec=pr, rec=rc, f1=f1, roc=roc_auc_score(y, p), prauc=average_precision_score(y, p))


def best_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return th[np.argmax(f[:-1])]


def run_detectors(L, seed=0, verbose=False, fast=False):
    rng = np.random.default_rng(seed + 100)
    F = features(L)
    part, inc_part = split_nodes(L, rng)
    tr, va, te = part == 0, part == 1, part == 2
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    X = (F - mu) / sd
    y = L.label.astype(int)
    A = norm_adj(L)
    probs, res, curves = {}, {}, {}
    models = {
        'LR': LogisticRegression(max_iter=2000, class_weight='balanced'),
        'RF': RandomForestClassifier(300, min_samples_leaf=2, class_weight='balanced_subsample', n_jobs=2, random_state=seed),
        'XGBoost': xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, n_jobs=2, random_state=seed,
                                     scale_pos_weight=(tr.sum() - y[tr].sum()) / max(y[tr].sum(), 1), eval_metric='logloss'),
        'MLP': MLPClassifier((64, 64), max_iter=300, early_stopping=True, random_state=seed),
    }
    if fast:
        models = {'XGBoost': models['XGBoost']}
    for name, mdl in models.items():
        mdl.fit(X[tr], y[tr])
        probs[name] = mdl.predict_proba(X)[:, 1]
    sage = GraphSAGE(X.shape[1], seed=seed).fit(X, A, y, tr)
    probs['GraphSAGE'] = sage.predict(X, A)
    emb = sage.emb
    probs['Ensemble'] = 0.5 * probs['XGBoost'] + 0.5 * probs['GraphSAGE']
    for name, p in probs.items():
        thr = best_thr(y[va], p[va])
        res[name] = evaluate(y[te], p[te], thr)
        res[name]['thr'] = float(thr)
        fpr, tpr, _ = roc_curve(y[te], p[te]); prc, rcc, _ = precision_recall_curve(y[te], p[te])
        curves[name] = dict(fpr=fpr, tpr=tpr, prec=prc, rec=rcc)
        if verbose:
            print(name, {k: round(v, 3) for k, v in res[name].items()})
    imp = models['XGBoost'].feature_importances_.tolist()
    return dict(res=res, curves=curves, risk=probs['Ensemble'], emb=emb, part=part, inc_part=inc_part,
                probs=probs, imp=imp, F=F, model=dict(mu=mu, sd=sd, xgb=models['XGBoost'], sage=sage))


def apply_models(M, L):
    """Apply detectors trained on another ledger (no retraining) to ledger L: returns (risk, embeddings).
    Used for adaptive attacks, where the deployed detector is fixed before the attacker moves."""
    X = (features(L) - M['mu']) / M['sd']
    A = norm_adj(L)
    p_x = M['xgb'].predict_proba(X)[:, 1]
    p_s = M['sage'].predict(X, A)
    return 0.5 * p_x + 0.5 * p_s, M['sage'].emb


if __name__ == '__main__':
    import ledger, time
    L = ledger.generate(0)
    t = time.time(); D = run_detectors(L, 0, verbose=True); print('time', time.time() - t)
    r = D['risk']
    print('risk lowrisk mules', np.median(r[L.lowrisk == 1]), 'fresh illicit', np.median(r[(L.label == 1) & (L.sybil == 0)]),
          'sybil', np.median(r[L.sybil == 1]), 'benign', np.median(r[(L.label == 0) & (L.kind == 0)]))

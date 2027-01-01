"""Calibration and finite-sample guaranteed selective release of fallible-source claims.
A separate calibration ledger (seed 500, 600 incidents) supplies annotated claims produced by the same pipeline as
the test claims (TRG over an indexer cache with 10% inconsistent records, repair-or-truncate, budgeted context,
scripted claim generator with p_h = 0.1).  Half of the calibration incidents fits the confidence model (Platt scaling +
isotonic regression), the other half selects the release threshold by fixed-sequence testing with
Clopper-Pearson bounds, over candidate thresholds ordered by the fitting half alone (starting where the fitting
half's own bound is smallest, which does not depend on eps).  The rule is then applied to
the test claims of the evaluation seeds (exp_main)."""
import time, pickle, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import common as C, trg, evr

CAL_SEED, N_INC = C.CAL_SEED, 600
EPS, DELTA = 0.05, 0.10
TEST_SEEDS = C.EVAL_SEEDS
warnings.filterwarnings('ignore', category=FutureWarning)   # scikit-learn's C -> alpha rename
N_SPLITS = 500


def claims_of(L, ctx, w, incs, seed, D, p_h=0.1, cr=0.1):
    """Claims of the incidents `incs`, generated exactly as the test claims of exp_main.py."""
    X, y, det, gid, raw = [], [], [], [], []
    Cc = evr.make_cache(L, cr, np.random.default_rng(seed * 100 + int(round(cr * 100))), [i['seed_eid'] for i in L.incidents])
    ctx_c = C.make_ctx(Cc, D)
    for inc in incs:
        PP = evr.validate_chains(L, Cc.fault, trg.trg_search(ctx_c, inc['seed_eid'], w=tuple(w), k=C.K), 'repair')
        rg = np.random.default_rng(seed * 1000 + inc['id'] * 7 + 2)
        atoms, _ = evr.select_context(L, PP, 2000, 'greedy')
        ps = {e: max([p.score for p in PP if e in p.eset] + [0]) for e in atoms}
        for c in evr.make_claims(L, PP, atoms, None, rg, p_h=p_h):
            if c['type'] == 'intent':
                continue
            d = evr.verify(L, c, 2)
            if d not in ('release', 'uncertain'):
                continue
            s = ps.get(c.get('e'), 0.0)
            X.append(evr.claim_features(L, c, s)); y.append(evr.claim_truth(L, c) == 'sup')
            det.append(d == 'release'); gid.append(inc['id'])
            raw.append((0.95 if c.get('tier', 1) else 0.75) * (0.6 + 0.4 * s))
    return np.array(X), np.array(y), np.array(det), np.array(gid), np.array(raw)


def fit_cal(X, y):
    platt = LogisticRegression(C=10, max_iter=5000).fit(X, y)
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(platt.predict_proba(X)[:, 1], y)
    return lambda Z: iso.predict(platt.predict_proba(Z)[:, 1]), lambda Z: platt.predict_proba(Z)[:, 1]


def naive_threshold(conf, y, target=1 - EPS, n_min=5):
    for th in np.unique(conf):                        # lowest threshold whose empirical precision meets target
        m = conf >= th
        if m.sum() >= n_min and y[m].mean() >= target:
            return float(th)
    return None


def ece(p, y, M=10):
    bins = np.linspace(0, 1, M + 1); e = 0; rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.sum():
            e += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
            rel.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return float(e), rel


def run():
    t0 = time.time()
    L, D = C.build(CAL_SEED, n_incidents=N_INC)
    tr, va, te = C.splits(L, D)
    ctx = C.make_ctx(L, D)
    w, _ = C.learn(ctx, tr, CAL_SEED)
    X, y, det, gid, raw = claims_of(L, ctx, w, L.incidents, CAL_SEED, D)
    print('calibration claims', len(y), 'fallible', int((~det).sum()), 'fallible acc', y[~det].mean(), round(time.time() - t0), flush=True)
    rng = np.random.default_rng(0)
    ids = np.array(sorted(set(gid.tolist())))
    R = dict(n_cal=len(y), n_cal_fallible=int((~det).sum()), cal_fallible_acc=float(y[~det].mean()))

    # test claims of the evaluation seeds
    T = [pickle.load(open(f'{C.RES}/main_seed{s}.pkl', 'rb'))['release_claims'] for s in TEST_SEEDS]

    def evaluate(cal_a, cal_b, eps=EPS, delta=DELTA):
        g, gp = fit_cal(X[cal_a], y[cal_a])
        fa = ~det[cal_a]
        seq = evr.threshold_sequence(g(X[cal_a])[fa], y[cal_a][fa], delta)   # order fixed by the fitting half only
        cb = g(X[cal_b]); u = ~det[cal_b]
        thr = evr.fixed_sequence_threshold(cb[u], y[cal_b][u], eps, delta, grid=seq)
        thr_n = naive_threshold(cb[u], y[cal_b][u], 1 - eps)
        out = []
        for Ts in T:
            conf = g(Ts['X']); unc = ~Ts['det']
            r = {}
            for nm, th in [('guaranteed', thr), ('naive', thr_n)]:
                m = unc & (conf >= th) if th is not None else np.zeros_like(unc)
                r[nm] = dict(n_rel=int(m.sum()), err=float(1 - Ts['y'][m].mean()) if m.sum() else np.nan,
                             n_unc=int(unc.sum()), unc_acc=float(Ts['y'][unc].mean()) if unc.sum() else np.nan,
                             final_prec=float(Ts['y'][Ts['det'] | m].mean()), final_cov=float((Ts['det'] | m)[Ts['y']].mean()))
            out.append(r)
        return thr, thr_n, out, g, gp

    half = rng.permutation(ids); A = np.isin(gid, half[: len(ids) // 2]); B = ~A
    thr, thr_n, per_seed, g, gp = evaluate(A, B)
    R.update(thr=thr, thr_naive=thr_n, per_seed=per_seed)
    print('thr', thr, 'naive', thr_n, [(r['guaranteed']['n_rel'], r['guaranteed']['err']) for r in per_seed], flush=True)

    # calibration quality on pooled test claims
    Xt = np.concatenate([Ts['X'] for Ts in T]); yt = np.concatenate([Ts['y'] for Ts in T]).astype(float)
    dt = np.concatenate([Ts['det'] for Ts in T])
    rawt = np.array([(0.95 if x[6] else 0.75) * (0.6 + 0.4 * x[7]) for x in Xt])
    conf = dict(raw=rawt, platt=gp(Xt), isotonic=g(Xt))
    R['calib'] = {}
    for k, p in conf.items():
        e, rel = ece(p, yt)
        o = np.argsort(-p); cum = np.cumsum(yt[o]) / np.arange(1, len(o) + 1)
        idx = np.linspace(0, len(o) - 1, 60).astype(int)
        R['calib'][k] = dict(ece=e, brier=float(np.mean((p - yt) ** 2)), rel=rel,
                             rc_cov=(np.arange(1, len(o) + 1) / len(o))[idx].tolist(), rc_acc=cum[idx].tolist())
        # fallible claims only
        pu = p[~dt]; yu = yt[~dt]; e2, rel2 = ece(pu, yu)
        o = np.argsort(-pu); cum = np.cumsum(yu[o]) / np.arange(1, len(o) + 1)
        idx = np.linspace(0, len(o) - 1, 60).astype(int)
        R['calib'][k + '_fallible'] = dict(ece=e2, brier=float(np.mean((pu - yu) ** 2)), rel=rel2,
                                           rc_cov=(np.arange(1, len(o) + 1) / len(o))[idx].tolist(), rc_acc=cum[idx].tolist())
    R['n_test_claims'] = int(len(yt)); R['n_test_fallible'] = int((~dt).sum()); R['test_fallible_acc'] = float(yt[~dt].mean())

    # empirical validity of the guarantee over random calibration splits (and calibration-set sizes)
    R['validity'] = {}
    for frac in [0.25, 0.5, 1.0]:
        trials = []
        for rep in range(N_SPLITS):
            perm = rng.permutation(ids)
            sub = perm[: max(4, int(len(ids) * frac))]
            a_ids, b_ids = sub[: len(sub) // 2], sub[len(sub) // 2:]
            thr_r, thr_nr, ps, _, _ = evaluate(np.isin(gid, a_ids), np.isin(gid, b_ids))
            rel = sum(r['guaranteed']['n_rel'] for r in ps)
            errn = sum(r['guaranteed']['n_rel'] * (r['guaranteed']['err'] if r['guaranteed']['n_rel'] else 0) for r in ps)
            reln = sum(r['naive']['n_rel'] for r in ps)
            errnn = sum(r['naive']['n_rel'] * (r['naive']['err'] if r['naive']['n_rel'] else 0) for r in ps)
            trials.append(dict(thr=thr_r, n_rel=rel, err=errn / rel if rel else 0.0, thr_naive=thr_nr, n_rel_naive=reln,
                               err_naive=errnn / reln if reln else 0.0))
        R['validity'][frac] = trials
        g_ok = np.mean([t['err'] <= EPS for t in trials]); n_ok = np.mean([t['err_naive'] <= EPS for t in trials])
        print('frac', frac, 'guaranteed ok', g_ok, 'naive ok', n_ok, 'avg rel', np.mean([t['n_rel'] for t in trials]),
              np.mean([t['n_rel_naive'] for t in trials]), flush=True)
    # sensitivity to epsilon
    R['eps_sweep'] = {}
    for eps in [0.02, 0.05, 0.10, 0.20]:
        thr_e, _, ps, _, _ = evaluate(A, B, eps=eps)
        R['eps_sweep'][eps] = dict(thr=thr_e, n_rel=sum(r['guaranteed']['n_rel'] for r in ps),
                                   n_unc=sum(r['guaranteed']['n_unc'] for r in ps),
                                   err=float(np.nansum([r['guaranteed']['n_rel'] * r['guaranteed']['err'] for r in ps if r['guaranteed']['n_rel']]) /
                                             max(sum(r['guaranteed']['n_rel'] for r in ps), 1)))
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/release.pkl')


if __name__ == '__main__':
    run()

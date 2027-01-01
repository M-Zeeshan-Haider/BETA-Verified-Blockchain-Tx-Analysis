"""Development check of where the fixed-sequence release test starts (RQ6), on exactly the calibration splits of
exp_release.py (same random stream): the previous start, the first threshold at which the fitting half's own
Clopper-Pearson bound reaches eps, against the current one, the threshold at which that bound is smallest
(evr.threshold_sequence), for several eps.  The paper reports only the current rule; CHANGES.md reports this check.
Usage: python exp_dev_release.py   ->  results/dev_release.pkl"""
import time, pickle
import numpy as np
import common as C, evr, exp_release as ER

EPSS = [0.02, 0.05, 0.10, 0.20]
FRACS = [0.25, 0.5, 1.0]


def previous_sequence(s, c, eps, delta, n_min=30):
    """The start used before this check: the first value at which the fitting half's bound is at most eps (if there
    is none, the first value reached by n_min of its claims)."""
    ts = np.unique(s)[::-1]
    for i, t in enumerate(ts):
        m = s >= t
        if evr.cp_upper(int((~c[m]).sum()), int(m.sum()), delta) <= eps:
            return [float(x) for x in ts[i:]]
    return [float(t) for t in ts if int((s >= t).sum()) >= n_min]


RULES = {'previous': previous_sequence,
         'current': lambda s, c, eps, delta: evr.threshold_sequence(s, c, delta)}


def run():
    t0 = time.time()
    L, D = C.build(ER.CAL_SEED, n_incidents=ER.N_INC)
    tr, va, te = C.splits(L, D)
    ctx = C.make_ctx(L, D)
    w, _ = C.learn(ctx, tr, ER.CAL_SEED)
    X, y, det, gid, raw = ER.claims_of(L, ctx, w, L.incidents, ER.CAL_SEED, D)
    T = [pickle.load(open(f'{C.RES}/main_seed{s}.pkl', 'rb'))['release_claims'] for s in ER.TEST_SEEDS]
    Xt = np.concatenate([Ts['X'] for Ts in T])
    yt = np.concatenate([Ts['y'] for Ts in T]).astype(bool)
    ut = ~np.concatenate([Ts['det'] for Ts in T])          # fallible test claims, pooled over the evaluation seeds

    def split(a, b):
        g, _ = ER.fit_cal(X[a], y[a])
        sA, cA = g(X[a])[~det[a]], y[a][~det[a]]
        sB, cB = g(X[b])[~det[b]], y[b][~det[b]]
        conf = g(Xt)
        out = {}
        for rn, rule in RULES.items():
            for eps in EPSS:
                thr = evr.fixed_sequence_threshold(sB, cB, eps, ER.DELTA, grid=rule(sA, cA, eps, ER.DELTA))
                m = ut & (conf >= thr) if thr is not None else np.zeros_like(ut)
                out[rn, eps] = dict(thr=thr, n_rel=int(m.sum()), err=float((~yt[m]).mean()) if m.sum() else 0.0)
        return out

    rng = np.random.default_rng(0)                         # the random stream of exp_release.run()
    ids = np.array(sorted(set(gid.tolist())))
    half = rng.permutation(ids)
    A = np.isin(gid, half[: len(ids) // 2])
    R = dict(main=split(A, ~A), splits={})
    for frac in FRACS:
        trials = []
        for rep in range(ER.N_SPLITS):
            perm = rng.permutation(ids)
            sub = perm[: max(4, int(len(ids) * frac))]
            trials.append(split(np.isin(gid, sub[: len(sub) // 2]), np.isin(gid, sub[len(sub) // 2:])))
        R['splits'][frac] = trials
    R['summary'] = {}
    for frac in FRACS:
        for rn in RULES:
            tr_ = R['splits'][frac]
            viol = np.mean([any(t[rn, EPSS[i + 1]]['n_rel'] < t[rn, EPSS[i]]['n_rel'] for i in range(len(EPSS) - 1))
                            for t in tr_])
            for eps in EPSS:
                x = [t[rn, eps] for t in tr_]
                R['summary'][frac, rn, eps] = dict(none=float(np.mean([v['thr'] is None for v in x])),
                                                   n_rel=float(np.mean([v['n_rel'] for v in x])),
                                                   valid=float(np.mean([v['err'] <= eps for v in x])), viol=float(viol))
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/dev_release.pkl')
    print('fixed split, released claims per eps', EPSS)
    for rn in RULES:
        print(f'  {rn:9s}', [R['main'][rn, e]['n_rel'] for e in EPSS])
    print('splits: release nothing % / mean released / error within eps %; non-monotone in eps %')
    for frac in FRACS:
        for rn in RULES:
            cells = ' | '.join(f"{e}: {100 * R['summary'][frac, rn, e]['none']:5.1f} {R['summary'][frac, rn, e]['n_rel']:7.1f} "
                               f"{100 * R['summary'][frac, rn, e]['valid']:5.1f}" for e in EPSS)
            print(f'  frac {frac:<4} {rn:9s} {cells} || {100 * R["summary"][frac, rn, EPSS[0]]["viol"]:.1f}')
    print(f'done {R["runtime_s"]:.0f} s', flush=True)


if __name__ == '__main__':
    run()

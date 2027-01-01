"""Scalability with ledger size (timing only; detectors are not evaluated here).  Usage: python exp_scale.py"""
import sys, time, pickle, tracemalloc
import numpy as np
import xgboost as xgb
import common as C, ledger, detect, trg, evr, baselines

SIZES = [5000, 10000, 20000, 40000, 80000, 160000]
W = (0.0, 0.40, 0.45, 0.0, 0.15)


def run(sizes):
    res = {}
    for N in sizes:
        r = {}
        t = time.perf_counter()
        L = ledger.generate(3, n_accounts=N, n_incidents=max(40, int(200 * N / 20000)))
        r['gen_s'] = time.perf_counter() - t
        r['M'] = int(L.M); r['N'] = int(L.N)
        t = time.perf_counter(); ledger.build_index(L); r['index_s'] = time.perf_counter() - t
        t = time.perf_counter(); F = detect.features(L); r['feat_s'] = time.perf_counter() - t
        X = (F - F.mean(0)) / (F.std(0) + 1e-6); y = L.label
        m = xgb.XGBClassifier(n_estimators=200, max_depth=6, n_jobs=2).fit(X, y)
        t = time.perf_counter(); risk = m.predict_proba(X)[:, 1]; r['xgb_inf_s'] = time.perf_counter() - t
        A = detect.norm_adj(L); g = detect.GraphSAGE(X.shape[1])
        t = time.perf_counter(); g.predict(X, A); r['sage_inf_s'] = time.perf_counter() - t
        ctx = trg.Ctx(L, risk, g.emb, **C.TRG_CFG)
        t = time.perf_counter(); Cc = evr.make_cache(L, .1, np.random.default_rng(0), [i['seed_eid'] for i in L.incidents])
        r['cache_s'] = time.perf_counter() - t
        ctxc = trg.Ctx(L, risk, g.emb, scan='chrono', kappa=1.0)
        incs = L.incidents[:40]
        tt, tc, th, tf, ttr, te, win = [], [], [], [], [], [], []
        for inc in incs:
            s = inc['seed_eid']
            t = time.perf_counter(); P = trg.trg_search(ctx, s, w=W, k=C.K); trg.rank_terminals(ctx, P, C.TRG_GAMMA); tt.append(time.perf_counter() - t)
            t = time.perf_counter(); trg.trg_search(ctxc, s, w=W, k=C.K); tc.append(time.perf_counter() - t)
            nb = C.union_size(P, s)
            t = time.perf_counter(); _, _, nwin = baselines.haircut(ctx, s, nb); th.append(time.perf_counter() - t); win.append(nwin)
            t = time.perf_counter(); baselines.fifo(ctx, s, nb); tf.append(time.perf_counter() - t)
            t = time.perf_counter(); baselines.ttr(ctx, s, nb); ttr.append(time.perf_counter() - t)
            t = time.perf_counter()
            PP = evr.validate_chains(L, Cc.fault, P, 'repair'); atoms, _ = evr.select_context(L, PP, 2000, 'greedy')
            Cl = evr.make_claims(L, PP, atoms, None, np.random.default_rng(1)); [evr.verify(L, c, 2) for c in Cl]
            te.append(time.perf_counter() - t)
        tracemalloc.start(); trg.trg_search(ctx, incs[0]['seed_eid'], w=W, k=C.K); _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        q = lambda a: (float(np.median(a) * 1e3), float(np.percentile(a, 95) * 1e3))
        r.update(trg=q(tt), trg_chrono=q(tc), haircut=q(th), fifo=q(tf), ttr=q(ttr), evr=q(te), window_records=float(np.mean(win)),
                 trg_peak_kb=peak / 1024,
                 index_mb=(L.out_eids.nbytes + L.out_ptr.nbytes + L.out_ord.nbytes + L.b_eids.nbytes + L.b_ord.nbytes
                           + L.tout_eids.nbytes + L.tout_ptr.nbytes + L.tout_ord.nbytes) / 2 ** 20)
        res[N] = r
        print(N, {k: (tuple(round(x, 2) for x in v) if isinstance(v, tuple) else round(v, 3)) for k, v in r.items()}, flush=True)
        C.dump_atomic(res, f'{C.RES}/scale.pkl')
        del L, ctx, ctxc, F, X, A, Cc


if __name__ == '__main__':
    run(SIZES if len(sys.argv) < 2 else [int(x) for x in sys.argv[1:]])

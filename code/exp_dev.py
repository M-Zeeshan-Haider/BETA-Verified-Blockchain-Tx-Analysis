"""Design study on development seeds (98, 99), which are never used for reported results.
Chooses the scan mode, the retention saturation kappa and the material threshold delta."""
import sys, pickle, time
import numpy as np
import common as C, trg

SEEDS = C.DEV_SEEDS
out = {}
for seed in SEEDS:
    L0, D0 = C.build(seed)
    tr0, va0, te0 = C.splits(L0, D0)
    evalset = va0 + te0
    for scan in ['chrono', 'material']:
        for kappa in [0.25, 0.5, 1.0]:
            for delta in ([0.01] if scan == 'chrono' else [0.003, 0.01, 0.03]):
                ctx = C.make_ctx(L0, D0, scan=scan, kappa=kappa, delta=delta)
                w, _ = C.learn(ctx, tr0, seed)          # learn on the train split of the dev ledger
                rng = np.random.default_rng(0)
                rows = [C.run_method(ctx, L0, i, 'TRG-L', w, rng) for i in evalset]
                out[(seed, 'clean', scan, kappa, delta)] = dict(m=C.agg(rows), w=w.tolist())
                print(seed, 'clean', scan, kappa, delta, np.round(w, 2),
                      {k: round(v, 3) for k, v in C.agg(rows).items() if k in ('rec', 'f1', 'final_hit', 'top3', 'scanned')},
                      flush=True)
                for atk, kw in [('zeta0.3', dict(zeta=0.3)), ('dust64', dict(n_dust=64))]:
                    L1, D1, _, _ = C.build_attacked(seed, **kw)
                    tr1, va1, te1 = C.splits(L1, D1)
                    ctx1 = C.make_ctx(L1, D1, scan=scan, kappa=kappa, delta=delta)
                    rows = [C.run_method(ctx1, L1, i, 'TRG-L', w, rng) for i in va1 + te1]
                    out[(seed, atk, scan, kappa, delta)] = dict(m=C.agg(rows))
                    print('   ', atk, {k: round(v, 3) for k, v in C.agg(rows).items() if k in ('rec', 'f1', 'final_hit', 'top3', 'diverted', 'scanned')}, flush=True)
C.dump_atomic(out, f'{C.RES}/dev.pkl')

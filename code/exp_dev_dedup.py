"""Development study of the answer rule (development seeds 98, 99 only): TRG-L with and without route-level
de-duplication of the answer set (at most one chain per route: the account sequence, plus the last record if it is a
cash-out), on clean ledgers and under the value-split mimicry and scan-budget exhaustion attacks."""
import numpy as np
import common as C, trg

KEYS = ('prec', 'rec', 'f1', 'final_hit', 'top3', 'exit_rec', 'diverted', 'scanned', 'n_edges')
out = {}
for seed in C.DEV_SEEDS:
    L0, D0 = C.build(seed)
    tr0, va0, te0 = C.splits(L0, D0)
    ctx0 = C.make_ctx(L0, D0)
    w, _ = C.learn(ctx0, tr0, seed)
    for atk, kw in [('clean', None), ('zeta0.3', dict(zeta=0.3)), ('dust64', dict(n_dust=64))]:
        if kw is None:
            L, D, ctx = L0, D0, ctx0
        else:
            L, D, _, _ = C.build_attacked(seed, **kw)
            ctx = C.make_ctx(L, D)
        _, va, te = C.splits(L, D)
        for dd in [False, True]:
            rows = []
            for inc in va + te:
                sc = ctx.scanned
                P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w), dedup=dd)
                m = trg.path_metrics(L, inc, P, ctx=ctx, gamma=C.TRG_GAMMA)
                m['scanned'] = ctx.scanned - sc
                rows.append(m)
            out[(seed, atk, dd)] = C.agg(rows)
            print(seed, atk, 'dedup' if dd else 'plain', {k: round(out[(seed, atk, dd)][k], 3) for k in KEYS}, flush=True)
C.dump_atomic(out, f'{C.RES}/dev_dedup.pkl')

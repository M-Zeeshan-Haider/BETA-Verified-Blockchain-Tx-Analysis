"""Development study of the value guard (development seeds 98, 99 only): attribution accuracy with
flow-attributed guard gamma on clean ledgers and under value-split mimicry."""
import pickle
import numpy as np
import common as C, trg

out = {}
for seed in C.DEV_SEEDS:
    L0, D0 = C.build(seed)
    tr0, va0, te0 = C.splits(L0, D0)
    ctx0 = C.make_ctx(L0, D0)
    w, _ = C.learn(ctx0, tr0, seed)
    for z in [0.0, 0.2, 0.3, 0.4]:
        if z == 0:
            L, D = L0, D0
        else:
            L, D, _, _ = C.build_attacked(seed, zeta=z)
        _, va, te = C.splits(L, D)
        ctx = C.make_ctx(L, D)
        rows = {}
        for inc in va + te:
            P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w))
            for g in [0.0, 0.5, 0.8, 1.0]:
                rows.setdefault(g, []).append(trg.path_metrics(L, inc, P, ctx=ctx, gamma=g))
        out[(seed, z)] = {g: C.agg(r) for g, r in rows.items()}
        print(seed, z, {g: (round(v['final_hit'], 3), round(v['top3'], 3), round(v['diverted'], 3)) for g, v in out[(seed, z)].items()}, flush=True)
C.dump_atomic(out, f'{C.RES}/dev_guard.pkl')

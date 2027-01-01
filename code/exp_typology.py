"""Held-out typology generalization of the learned TRG weights.  Usage: python exp_typology.py
Weights are learned on validation incidents of the four base typologies only, of the three new
typologies only, or of all seven, and evaluated on test incidents grouped by base / new typology."""
import time, pickle
import numpy as np
import common as C, trg, ledger

SEEDS = C.EVAL_SEEDS


def run():
    out = {}
    for seed in SEEDS:
        t0 = time.time()
        L, D = C.build(seed)
        _, val, test = C.splits(L, D)
        ctx = C.make_ctx(L, D); rng = np.random.default_rng(seed)
        vb = [i for i in val if i['typology'] in ledger.BASE_TYPOLOGIES]
        vn = [i for i in val if i['typology'] in ledger.NEW_TYPOLOGIES]
        W = {'all': C.learn(ctx, val, seed)[0], 'base': C.learn(ctx, vb, seed)[0],
             'uniform': np.full(5, .2)}
        if len(vn) >= 2:
            W['new'] = C.learn(ctx, vn, seed)[0]
        res = {}
        for wn, w in W.items():
            for grp, typs in [('base', ledger.BASE_TYPOLOGIES), ('new', ledger.NEW_TYPOLOGIES)]:
                inc = [i for i in test if i['typology'] in typs]
                rows = [C.run_method(ctx, L, i, 'TRG-L', w, rng) for i in inc]
                res[(wn, grp)] = dict(C.agg(rows), n=len(rows))
        res['n_val'] = dict(base=len(vb), new=len(vn))
        res['w'] = {k: np.asarray(v).tolist() for k, v in W.items()}
        out[seed] = res
        print(seed, round(time.time() - t0, 1), {f'{k[0]}>{k[1]}': (round(v['f1'], 3), round(v['final_hit'], 3))
                                                for k, v in res.items() if isinstance(k, tuple)}, flush=True)
    C.dump_atomic(out, f'{C.RES}/typology.pkl')


if __name__ == '__main__':
    run()

"""Robustness sweeps over the generator's adversarial and data-quality knobs.
Usage: python exp_sweeps.py KNOB   (one of omega, n_decoys, p_lowrisk, ev_per_acct, undecoded_swap_rate)
Datasets and detectors are regenerated and retrained for every point; four seeds per point (common.SWEEP_SEEDS),
disjoint from the evaluation seeds."""
import sys, time
import numpy as np
import common as C, trg

KNOBS = {'omega': [0, .25, .5, .75, 1.0], 'n_decoys': [0, 5, 10, 20, 40],
         'p_lowrisk': [0, .25, .5, .75], 'ev_per_acct': [5, 10, 15, 30, 45],
         'undecoded_swap_rate': [0, .2, .4, .6, .8]}
METH = ['BFS', 'Haircut', 'FIFO', 'TTR', 'Risk-guided beam', 'Value-guided beam', 'TRG-U', 'TRG-L']


def run(knob):
    res = {}
    for v in KNOBS[knob]:
        res[v] = {}
        for seed in C.SWEEP_SEEDS:
            t0 = time.time()
            L, D = C.build(seed, **{knob: v})
            _, val, test = C.splits(L, D)
            ctx = C.make_ctx(L, D); rng = np.random.default_rng(seed)
            w, _ = C.learn(ctx, val, seed)
            rows = {m: [] for m in METH}
            for inc in test:
                P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w))
                nb = C.union_size(P, inc['seed_eid'])
                for m in METH:
                    rows[m].append(C.run_method(ctx, L, inc, m, w, rng, nb=nb))
            res[v][seed] = dict(m={m: C.agg(r) for m, r in rows.items()}, w=w.tolist(), det=D['res']['Ensemble'],
                                n_test=len(test), M=int(L.M))
            print(knob, v, seed, round(time.time() - t0, 1),
                  {m: round(x['f1'], 3) for m, x in res[v][seed]['m'].items()}, flush=True)
        C.dump_atomic(res, f'{C.RES}/sweep_{knob}.pkl')


if __name__ == '__main__':
    run(sys.argv[1])

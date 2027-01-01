"""Slow laundering with a 30-day window: does re-fitting the chain-score weights help?
Usage: python exp_slow.py SEED
For delay multipliers 1, 8 and 16 and a 30-day window (temporal scale eta = W/7), compares on held-out incidents:
  TRG (clean, W=7 weights)   weights learned on the clean ledger with the default 7-day configuration (as in exp_attacks)
  TRG (clean, W=30 weights)  weights re-learned on the clean ledger in the 30-day configuration (static defender)
  TRG-R                      weights re-learned on the attacked ledger's validation incidents (adaptive defender)
  Haircut, TTR               as in exp_attacks."""
import sys, time, pickle
import numpy as np
import common as C, trg
from ledger import DAY

DELAYS = [1, 8, 16]
W = 30


def run(seed):
    t0 = time.time()
    R = {'seed': seed, 'slow': {}}
    L0, D0 = C.build(seed)
    _, va0, _ = C.splits(L0, D0)
    w7, _ = C.learn(C.make_ctx(L0, D0), va0, seed)
    w30, _ = C.learn(C.make_ctx(L0, D0, window=W * DAY, eta=W * DAY / 7), va0, seed)
    R['w'] = dict(w7=w7.tolist(), w30=w30.tolist())
    rng = np.random.default_rng(seed)
    for dm in DELAYS:
        L, D, _, _ = C.build_attacked(seed, delay_mult=float(dm))
        _, va, te = C.splits(L, D)
        ctx = C.make_ctx(L, D, window=W * DAY, eta=W * DAY / 7)
        wr, _ = C.learn(ctx, va, seed)
        rows = {}
        for inc in te:
            P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w7))
            nb = C.union_size(P, inc['seed_eid'])
            res = {'TRG (W=7 weights)': C.run_method(ctx, L, inc, 'TRG-L', w7, rng),
                   'TRG (W=30 weights)': C.run_method(ctx, L, inc, 'TRG-L', w30, rng),
                   'TRG-R': C.run_method(ctx, L, inc, 'TRG-L', wr, rng),
                   'Haircut': C.run_method(ctx, L, inc, 'Haircut', w7, rng, nb=nb),
                   'TTR': C.run_method(ctx, L, inc, 'TTR', w7, rng, nb=nb)}
            for m, x in res.items():
                rows.setdefault(m, []).append(x)
        R['slow'][dm] = {m: C.agg(v) for m, v in rows.items()}
        R['slow'][dm]['w_r'] = wr.tolist()
        R['slow'][dm]['n'] = len(te)
        print('slow', dm, round(time.time() - t0), {m: round(v['rec'], 3) for m, v in R['slow'][dm].items() if isinstance(v, dict)},
              'w_r', np.round(wr, 2).tolist(), flush=True)
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/slow_seed{seed}.pkl')


if __name__ == '__main__':
    run(int(sys.argv[1]))

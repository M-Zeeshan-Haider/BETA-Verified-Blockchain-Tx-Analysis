"""Adaptive attacks against evidence recovery.  Usage: python exp_attacks.py SEED
A1 value-split mimicry diversion (zeta), A2 scan-budget exhaustion with dust (n_dust),
A3 slow laundering against the analysis window (delay_mult).  The detector and the TRG weights are those
of the clean ledger of the same seed (static defender); TRG-R re-learns the weights on the attacked
ledger's validation incidents (adaptive defender)."""
import sys, time, pickle
import numpy as np
import common as C, trg
from ledger import DAY

ZETAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45]
DUSTS = [0, 16, 32, 64, 128, 256]
DELAYS = [1, 2, 4, 8, 16]


def run(seed):
    t0 = time.time()
    R = {'seed': seed}
    L0, D0 = C.build(seed)
    tr0, va0, te0 = C.splits(L0, D0)
    ctx0 = C.make_ctx(L0, D0)
    w, _ = C.learn(ctx0, va0, seed)
    ctx0s = C.make_ctx(L0, D0, kappa=0.25)
    w_sat, _ = C.learn(ctx0s, va0, seed)
    ctx0c = C.make_ctx(L0, D0, scan='chrono')
    w_chr, _ = C.learn(ctx0c, va0, seed)
    R['w'] = dict(learned=w.tolist(), saturating=w_sat.tolist(), chrono=w_chr.tolist())
    rng = np.random.default_rng(seed)

    # ---------------- A1: value-split mimicry diversion
    R['diversion'] = {}
    for z in ZETAS:
        L, D, _, _ = C.build_attacked(seed, zeta=z)
        _, va, te = C.splits(L, D)
        ctx = C.make_ctx(L, D)
        ctxs = C.make_ctx(L, D, kappa=0.25)
        w_rob, _ = C.learn(ctx, va, seed)                     # adaptive defender re-learns on attacked data
        rows = {}
        for inc in te:
            P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w))
            nb = C.union_size(P, inc['seed_eid'])
            res = {
                'TRG-L': trg.path_metrics(L, inc, P, ctx=ctx),
                'TRG-L guard 0.5': trg.path_metrics(L, inc, P, ctx=ctx, gamma=0.5),
                'TRG-L guard 1.0': trg.path_metrics(L, inc, P, ctx=ctx, gamma=1.0),
                'TRG-L saturating': trg.path_metrics(L, inc, trg.trg_search(ctxs, inc['seed_eid'], w=tuple(w_sat)), ctx=ctxs),
                'TRG-R': trg.path_metrics(L, inc, trg.trg_search(ctx, inc['seed_eid'], w=tuple(w_rob)), ctx=ctx),
            }
            for m in ['Haircut', 'FIFO', 'TTR', 'Value-guided beam']:
                res[m] = C.run_method(ctx, L, inc, m, w, rng, nb=nb)
            # certified mimicry threshold of the chain that reaches the primary cash-out (if returned)
            Pp = [p for p in P if p.eids[-1] == inc['primary']]
            res['cert'] = dict(zstar=trg.mimicry_threshold(ctx, w, Pp[0]) if Pp else np.nan,
                               zstar_value=trg.mimicry_threshold(ctx, (0, 0, 1, 0, 0), Pp[0]) if Pp else np.nan,
                               primary_is_mimic=float(inc['primary'] == inc.get('mimic_term')))
            for m, x in res.items():
                rows.setdefault(m, []).append(x)
        R['diversion'][z] = {m: C.agg(v) for m, v in rows.items()}
        R['diversion'][z]['w_rob'] = w_rob.tolist()
        R['diversion'][z]['n'] = len(te)
        print('zeta', z, round(time.time() - t0), {m: round(v['final_hit'], 3) for m, v in R['diversion'][z].items()
                                                  if isinstance(v, dict) and 'final_hit' in v}, flush=True)

    # ---------------- A2: scan-budget exhaustion (dust)
    R['dust'] = {}
    for nd in DUSTS:
        L, D, _, _ = C.build_attacked(seed, n_dust=nd)
        _, va, te = C.splits(L, D)
        ctxm = C.make_ctx(L, D)
        ctxc = C.make_ctx(L, D, scan='chrono')
        rows = {}
        for inc in te:
            P = trg.trg_search(ctxm, inc['seed_eid'], w=tuple(w))
            nb = C.union_size(P, inc['seed_eid'])
            res = {'TRG-L (material scan)': C.run_method(ctxm, L, inc, 'TRG-L', w, rng),
                   'TRG-L (chronological scan)': C.run_method(ctxc, L, inc, 'TRG-L', w_chr, rng),
                   'BFS': C.run_method(ctxc, L, inc, 'BFS', w, rng),
                   'Haircut': C.run_method(ctxm, L, inc, 'Haircut', w, rng, nb=nb),
                   'TTR': C.run_method(ctxm, L, inc, 'TTR', w, rng, nb=nb)}
            for m, x in res.items():
                rows.setdefault(m, []).append(x)
        R['dust'][nd] = {m: C.agg(v) for m, v in rows.items()}
        print('dust', nd, round(time.time() - t0), {m: (round(v['rec'], 3), round(v['scanned'])) for m, v in R['dust'][nd].items()}, flush=True)

    # ---------------- A3: slow laundering vs the analysis window
    R['slow'] = {}
    for dm in DELAYS:
        L, D, _, _ = C.build_attacked(seed, delay_mult=float(dm))
        _, va, te = C.splits(L, D)
        rows = {}
        for W in [7, 30]:
            ctx = C.make_ctx(L, D, window=W * DAY, eta=W * DAY / 7)   # temporal scale follows the window
            for inc in te:
                P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w))
                nb = C.union_size(P, inc['seed_eid'])
                res = {f'TRG-L W={W}d': C.run_method(ctx, L, inc, 'TRG-L', w, rng),
                       f'Haircut W={W}d': C.run_method(ctx, L, inc, 'Haircut', w, rng, nb=nb),
                       f'TTR W={W}d': C.run_method(ctx, L, inc, 'TTR', w, rng, nb=nb)}
                for m, x in res.items():
                    rows.setdefault(m, []).append(x)
        span = [(max(L.t[e] for e in i['gt']) - L.t[i['seed_eid']]) / DAY for i in te]
        R['slow'][dm] = {m: C.agg(v) for m, v in rows.items()}
        R['slow'][dm]['span_days'] = dict(mean=float(np.mean(span)), p90=float(np.percentile(span, 90)),
                                          frac_over7=float(np.mean(np.array(span) > 7)))
        print('slow', dm, round(time.time() - t0), {m: round(v['rec'], 3) for m, v in R['slow'][dm].items() if 'rec' in v}, flush=True)
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/attacks_seed{seed}.pkl')


if __name__ == '__main__':
    run(int(sys.argv[1]))

"""R3: the adaptive attacks of RQ3 on the incidents that R1 injects into real Ethereum traffic (Section VI-I).
Usage: python exp_real_attacks.py SEED [mimicry|dust|slow]        (default: all three)

Ledger, split, weights and metrics are those of 'exp_real.py inject SEED'.  An attack acts on every injected incident;
it changes neither the real records nor the incident skeletons (real_data.inject).  The static defender keeps the
weights fitted on the clean validation incidents, TRG-R fits them again on the attacked ones.  The real window covers
nine days, so slow laundering is tested with W = 7 days only.  Per-incident values are stored for paired tests."""
import os, sys, time
import numpy as np
import common as C, trg, real_data as RD, real_lean as RL
from exp_attacks import ZETAS, DUSTS, DELAYS
from exp_real import N_INC, N_VAL
from ledger import DAY

C.RANKERS.update(RL.RANKERS)                                     # same scores as baselines.py, fewer records touched
KEYS = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'exit_rec', 'decoy', 'diverted', 'n_edges', 'scanned', 'touched']


def clean(B, seed):
    """Clean ledger of the run, its split and the weights fitted on its validation incidents, as in exp_real.py."""
    L = RD.inject(B, seed, n_incidents=N_INC, merge=RL.merge)
    perm = np.random.default_rng(seed).permutation(N_INC)
    n = int(os.environ.get('BETA_REAL_NTEST', 0)) or N_INC                   # smoke tests only
    return L, perm[:N_VAL], perm[N_VAL:][:n]


def run(seed, part):
    t0 = time.time()
    B = RL.load()
    L, iv, it = clean(B, seed)
    val = [L.incidents[i] for i in iv]
    fit = lambda **kw: C.learn(RL.Ctx(L, **{**C.TRG_CFG, **kw}), val, seed)[0]
    w = fit()
    R = dict(seed=seed, part=part, w=w.tolist(), n_test=len(it), typology=[L.incidents[i]['typology'] for i in it], levels={})
    if part == 'mimicry':
        w_sat = fit(kappa=0.25); R['w_sat'] = w_sat.tolist()
    if part == 'dust':
        w_chr = fit(scan='chrono'); R['w_chrono'] = w_chr.tolist()
    rng = np.random.default_rng(seed)
    knob, levels = dict(mimicry=('zeta', ZETAS), dust=('n_dust', DUSTS), slow=('delay_mult', DELAYS))[part]
    clean_level = levels[0]                                      # zeta = 0, no dust, delays x1: the clean ledger
    for x in levels:
        if x != clean_level:
            L = None                                             # free the previous ledger first
            L = RD.inject(B, seed, n_incidents=N_INC, merge=RL.merge, **{knob: x})
        ctx = RL.Ctx(L, **C.TRG_CFG)
        rows, extra = {}, dict(injected=int((~L.real).sum()))
        if part in ('mimicry', 'slow'):
            w_rob = C.learn(ctx, [L.incidents[i] for i in iv], seed)[0]          # adaptive defender
            extra['w_rob'] = w_rob.tolist()
        if part == 'mimicry':
            ctx_sat = RL.Ctx(L, **{**C.TRG_CFG, 'kappa': 0.25})
        if part == 'dust':
            ctx_chr = RL.Ctx(L, **{**C.TRG_CFG, 'scan': 'chrono'})
        for i in it:
            inc = L.incidents[i]; s = inc['seed_eid']
            P = trg.trg_search(ctx, s, w=tuple(w))
            nb = C.union_size(P, s)

            def rank(m):
                n0 = ctx.touched; r = C.run_method(ctx, L, inc, m, w, rng, nb=nb)
                r['touched'] = ctx.touched - n0 if m in ('Haircut', 'FIFO') else r['scanned']
                return r
            if part == 'mimicry':
                res = {'TRG-L': trg.path_metrics(L, inc, P, ctx=ctx),
                       'TRG-L guard 0.5': trg.path_metrics(L, inc, P, ctx=ctx, gamma=0.5),
                       'TRG-L guard 1.0': trg.path_metrics(L, inc, P, ctx=ctx, gamma=1.0),
                       'TRG-L saturating': trg.path_metrics(L, inc, trg.trg_search(ctx_sat, s, w=tuple(w_sat)), ctx=ctx_sat),
                       'TRG-R': trg.path_metrics(L, inc, trg.trg_search(ctx, s, w=tuple(w_rob)), ctx=ctx)}
                res.update({m: rank(m) for m in ['Haircut', 'FIFO', 'TTR', 'Value-guided beam']})
                extra.setdefault('primary_is_mimic', []).append(float(inc['primary'] == inc['mimic_term']))
            elif part == 'dust':
                res = {'TRG-L (material scan)': rank('TRG-L'),
                       'TRG-L (chronological scan)': C.run_method(ctx_chr, L, inc, 'TRG-L', w_chr, rng),
                       'BFS': C.run_method(ctx_chr, L, inc, 'BFS', w, rng), 'Haircut': rank('Haircut'), 'TTR': rank('TTR')}
            else:
                res = {'TRG-L': rank('TRG-L'), 'TRG-R': C.run_method(ctx, L, inc, 'TRG-L', w_rob, rng),
                       'Haircut': rank('Haircut'), 'TTR': rank('TTR')}
                extra.setdefault('span_days', []).append(float((max(L.t[e] for e in inc['gt']) - L.t[s]) / DAY))
            for m, r in res.items():
                d = rows.setdefault(m, {k: [] for k in KEYS})
                for k in KEYS:
                    d[k].append(float(r.get(k, np.nan)))
        R['levels'][x] = dict(rows=rows, **extra)
        print(part, x, f'{time.time() - t0:.0f} s', {m: (round(np.mean(v['final_hit']), 3), round(np.mean(v['rec']), 3),
                                                        round(np.nanmean(v['touched'])) if not np.isnan(v['touched']).all() else None)
                                                    for m, v in rows.items()}, flush=True)
        R['runtime_s'] = time.time() - t0
        C.dump_atomic(R, f'{C.RES}/real_attack_{part}_seed{seed}.pkl')


if __name__ == '__main__':
    for p in sys.argv[2:] or ['mimicry', 'dust', 'slow']:
        run(int(sys.argv[1]), p)

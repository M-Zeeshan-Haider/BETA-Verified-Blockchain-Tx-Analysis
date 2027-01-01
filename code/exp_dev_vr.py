"""Development of Value Reconciliation (vr.py) on a window of real Ethereum that no result of the paper uses.
Usage: python exp_dev_vr.py fetch | python exp_dev_vr.py SEED       (its cache is BETA_CACHE/dev_vr; seeds 100-102)

Window: 24 May to 1 June 2022 (the paper's experiments use 22 to 30 March 2022 and other seeds).  For six conditions, 160 injected
incidents per seed are split into 40 for TRG's weights and 120 for the comparison of the settings: the splitting rule (LIFO, haircut or
the larger of the two), the guard gamma and the evidence cut tau.  The settings of vr.py were fixed from these results."""
import datetime as dt, os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ['BETA_CACHE'] = os.path.join(os.environ.get('BETA_CACHE', os.path.join(_ROOT, 'cache')), 'dev_vr')
import numpy as np
import baselines, common as C, trg, vr, real_data as RD, real_lean as RL

DAYS = [(dt.date(2022, 5, 24) + dt.timedelta(days=i)).isoformat() for i in range(9)]
CONDS = [('clean', {}), ('mimicry 0.3', dict(zeta=.3)), ('mimicry 0.45', dict(zeta=.45)), ('dust 256', dict(n_dust=256)),
         ('slow 2', dict(delay_mult=2)), ('slow 4', dict(delay_mult=4))]


def run(seed):
    if not os.path.exists(f'{RL.FLAT}/meta.json'):
        RL.build_flat(DAYS)
    B = RL.load(); perm = np.random.default_rng(seed).permutation(160); w = None; R = {}
    for name, atk in CONDS:
        L = None; L = RD.inject(B, seed, n_incidents=160, merge=RL.merge, **atk); ctx = RL.Ctx(L, **C.TRG_CFG); acc = {}
        if w is None:
            w = tuple(C.learn(ctx, [L.incidents[i] for i in perm[:40]], seed)[0])
        for i in perm[40:]:
            inc = L.incidents[i]; s = inc['seed_eid']; P = trg.trg_search(ctx, s, w=w); n = C.union_size(P, s)
            res = {'TRG': trg.path_metrics(L, inc, P, ctx=ctx, gamma=1.0)}
            E, t, _ = RL.haircut(ctx, s, n); res['Haircut'] = trg.path_metrics(L, inc, edges=E, terms=t)
            for tag, rules in (('lifo', ('lifo',)), ('haircut', ('haircut',)), ('max', vr.RULES)):
                A = vr.attribute(ctx, s, rules=rules)
                for g in (0.9, 0.95, 1.0):
                    res[f'{tag} gamma={g}'] = trg.path_metrics(L, inc, edges=vr.evidence(A, n=n), terms=vr.rank_cashouts(ctx, P, A, g))
                for tau in (0.01, 0.03, 0.05):
                    res[f'{tag} tau={tau}'] = trg.path_metrics(L, inc, edges=vr.evidence(A, tau=tau), terms=vr.rank_cashouts(ctx, P, A))
            for m, x in res.items():
                acc.setdefault(m, []).append([x[k] for k in ('prec', 'rec', 'f1', 'final_hit')])
        R[name] = {m: np.mean(v, 0).tolist() for m, v in acc.items()}
        print(seed, name, {m: np.round(v, 3).tolist() for m, v in R[name].items() if m in ('TRG', 'Haircut', 'max gamma=0.95', 'max tau=0.03')}, flush=True)
    C.dump_atomic(R, f'{C.RES}/dev_vr_seed{seed}.pkl')


if __name__ == '__main__':
    RD.fetch_all(DAYS) if sys.argv[1] == 'fetch' else run(int(sys.argv[1]))

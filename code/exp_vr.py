"""Value Reconciliation (vr.py) on SynLedger: the test incidents of RQ2 and the attacks of RQ3 (Sections VI-C and VI-D).
Usage: python exp_vr.py SEED

Ledgers, detectors, splits, weights and metrics are those of exp_main.py, exp_attacks.py and exp_slow.py, whose TRG and haircut rows
must come out again.  The settings of VR were fixed on real Ethereum (exp_dev_vr.py); nothing is tuned on SynLedger."""
import sys, time
import numpy as np
import common as C, trg, vr
from exp_attacks import ZETAS, DUSTS, DELAYS
from ledger import DAY

KEYS = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'lr_rec', 'decoy', 'n_edges', 'scanned', 'time_ms']


def rows_of(ctx, L, te, w):
    out = {}
    for inc in te:
        s = inc['seed_eid']; tic = time.perf_counter
        t = tic(); n0 = ctx.scanned
        P = trg.trg_search(ctx, s, w=tuple(w)); T = trg.rank_terminals(ctx, P, C.TRG_GAMMA)
        t1, r1 = (tic() - t) * 1e3, ctx.scanned - n0
        n = C.union_size(P, s); res = {}

        def row(name, E, terms, scanned, ms):
            m = trg.path_metrics(L, inc, edges=E, terms=terms); m.update(scanned=scanned, time_ms=ms); res[name] = m
        row('TRG-L', set().union(*[set(p.eids) for p in P]) if P else set(), T, r1, t1)
        t = tic(); A = vr.attribute(ctx, s); O = vr.rank_cashouts(ctx, P, A); t2 = (tic() - t) * 1e3
        row('BETA', vr.evidence(A), O, r1 + A.reads, t1 + t2)
        row('BETA (same n)', vr.evidence(A, n=n), O, r1 + A.reads, t1 + t2)
        row('VR', vr.evidence(A), vr.rank_cashouts(ctx, [], A), A.reads, t2)
        t = tic(); E, terms, sc = C.RANKERS['Haircut'](ctx, s, n); row('Haircut', E, terms, sc, (tic() - t) * 1e3)
        for m, x in res.items():
            d = out.setdefault(m, {})
            for k in KEYS:
                d.setdefault(k, []).append(float(x[k]))
        t = tic(); b = vr.bounds(ctx, A)
        d = out.setdefault('bounds', {})
        for k, v in dict(cert=b['cert'] is not None, right=b['cert'] == inc['primary'], visible=inc['primary'] < vr._span(ctx, s)[1], ms=(tic() - t) * 1e3, reads=A.reads).items():
            d.setdefault(k, []).append(float(v))
    return out


def run(seed):
    t0 = time.time(); R = dict(seed=seed)
    L0, D0 = C.build(seed); _, va, te = C.splits(L0, D0); ctx = C.make_ctx(L0, D0)
    w = C.learn(ctx, va, seed)[0]; R['w'] = list(map(float, w)); R['clean'] = rows_of(ctx, L0, te, w)
    show = lambda tag, r: print(tag, f'{time.time() - t0:.0f} s', {m: (round(np.mean(v['final_hit']), 3), round(np.mean(v['rec']), 3), round(np.mean(v['f1']), 3))
                                                                  for m, v in r.items() if m != 'bounds'},
                                'cert', sum(r['bounds']['cert']), 'right', sum(r['bounds']['right']), flush=True)
    show('clean', R['clean'])
    if seed in C.ATTACK_SEEDS:
        for name, knob, levels in (('diversion', 'zeta', ZETAS[1:]), ('dust', 'n_dust', DUSTS[1:]), ('slow', 'delay_mult', DELAYS)):
            R[name] = {}
            for x in levels:
                L, D, _, _ = C.build_attacked(seed, **{knob: float(x) if name == 'slow' else x})
                te = C.splits(L, D)[2]
                for W in ([7, 30] if name == 'slow' else [7]):
                    r = rows_of(C.make_ctx(L, D, window=W * DAY, eta=W * DAY / 7), L, te, w)
                    R[name][(x, W) if name == 'slow' else x] = r; show(f'{name} {x} W={W}', r)
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/vr_seed{seed}.pkl')


if __name__ == '__main__':
    run(int(sys.argv[1]))

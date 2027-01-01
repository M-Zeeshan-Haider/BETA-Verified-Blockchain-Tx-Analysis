"""R6: Value Reconciliation (vr.py) on the incidents of R1 and under the attacks of R3 (Section VI-I).
Usage: python exp_real_vr.py SEED [mimicry|dust|slow ...]        (default: all three; level 1 of each is the clean ledger)

Ledgers, split, weights, attack levels and metrics are those of exp_real_attacks.py, whose TRG and haircut rows must come out again.
Rows: BETA (TRG chains and VR values, evidence of at least TAU of the stolen value), BETA with as many records as TRG
returns, VR alone and with one splitting rule, TRG, haircut taint, and haircut taint with BETA's evidence cut (control).
The settings of VR were fixed on another window (exp_dev_vr.py) before this script was first run."""
import sys, time
import numpy as np
import baselines, common as C, trg, vr, real_data as RD, real_lean as RL
from exp_attacks import ZETAS, DUSTS, DELAYS
from exp_real import N_INC
from exp_real_attacks import clean

C.RANKERS.update(RL.RANKERS)
KEYS = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'exit_rec', 'decoy', 'diverted', 'n_edges', 'scanned', 'time_ms', 'real']


def true_value(ctx, inc):
    """Stolen value that reaches each true cash-out when only the evidence records move it (a few incidents of the generator pay
    out up to 10% more than their collector received, so a record's amount can exceed the stolen value it carries)."""
    have = {ctx.dst[inc['seed_eid']]: ctx.usd[inc['seed_eid']]}; out = {}
    for e in sorted(set(inc['gt']) - {inc['seed_eid']}):
        s, d = ctx.src[e], ctx.dst[e]
        x = min(ctx.usd[e], have.get(s, 0.0)); have[s] = have.get(s, 0.0) - x; have[d] = have.get(d, 0.0) + x
        if ctx.term[e]:
            out[e] = x
    return out


def haircut_cut(ctx, s, tau=vr.TAU):
    """Haircut taint with the evidence cut of BETA: every record with taint of at least tau of the stolen value."""
    cap = {}; fin = baselines._finish

    def keep(sc, c, n):
        cap['s'] = sc
        return fin(sc, c, n)
    baselines._finish = keep
    try:
        _, terms, scanned = RL.haircut(ctx, s, 1)
    finally:
        baselines._finish = fin
    return {e for x, e in cap['s'] if x >= tau * ctx.usd[s]}, terms, scanned


def case(ctx, L, inc, w):
    s = inc['seed_eid']; out = {}

    def row(name, E, terms, scanned, ms):
        m = trg.path_metrics(L, inc, edges=E, terms=terms); E = set(E) - {s}
        m.update(scanned=scanned, time_ms=ms, real=sum(1 for e in E if L.real[e]) / max(len(E), 1))
        out[name] = {k: float(m[k]) for k in KEYS}
    tic = time.perf_counter
    t = tic(); n0 = ctx.scanned
    P = trg.trg_search(ctx, s, w=w); T = trg.rank_terminals(ctx, P, C.TRG_GAMMA)
    t_trg, r_trg = (tic() - t) * 1e3, ctx.scanned - n0
    n = C.union_size(P, s)
    row('TRG-L', set().union(*[set(p.eids) for p in P]) if P else set(), T, r_trg, t_trg)
    t = tic(); A = vr.attribute(ctx, s); R = vr.rank_cashouts(ctx, P, A); ms = (tic() - t) * 1e3
    row('BETA', vr.evidence(A), R, A.reads + r_trg, ms + t_trg)
    row('BETA (same n)', vr.evidence(A, n=n), R, A.reads + r_trg, ms + t_trg)
    row('VR', vr.evidence(A), vr.rank_cashouts(ctx, [], A), A.reads, ms)
    for r in vr.RULES:
        A1 = vr.attribute(ctx, s, rules=(r,)); row(f'VR ({r})', vr.evidence(A1), vr.rank_cashouts(ctx, [], A1), A1.reads, np.nan)
    t = tic(); E, terms, sc = RL.haircut(ctx, s, n); row('Haircut', E, terms, sc, (tic() - t) * 1e3)
    E, terms, sc = haircut_cut(ctx, s); row('Haircut (cut)', E, terms, sc, np.nan)
    t = tic(); b = vr.bounds(ctx, A); tb = (tic() - t) * 1e3
    hi = baselines._window(ctx, s)[1]; tv = true_value(ctx, inc); tol = 1e-3 * A.V
    chk = [(b['low'][e] <= tv[e] + tol, tv[e] <= b['up'][e] + tol) for e in b['low'] if e in tv]
    out['bounds'] = dict(n=len(chk), low_ok=sum(x for x, _ in chk), up_ok=sum(y for _, y in chk), visible=inc['primary'] < hi,
                         cert=b['cert'] is not None, cert_right=b['cert'] == inc['primary'],
                         width=float(np.mean([b['up'][e] - b['low'][e] for e in b['up']]) / A.V) if b['up'] else np.nan,
                         unresolved=b['unresolved'] / A.V, ms=tb, nodes=b['n_nodes'], opened=len(A.opened))
    return out


def run(seed, part):
    t0 = time.time()
    B = RL.load(); L, iv, it = clean(B, seed)
    w = tuple(C.learn(RL.Ctx(L, **C.TRG_CFG), [L.incidents[i] for i in iv], seed)[0])
    knob, levels = dict(mimicry=('zeta', ZETAS), dust=('n_dust', DUSTS), slow=('delay_mult', DELAYS))[part]
    R = dict(seed=seed, part=part, w=list(w), levels={}, typology=[L.incidents[i]['typology'] for i in it],
             config=dict(eps=vr.EPS, r_max=vr.R_MAX, m_max=vr.M_MAX, tau=vr.TAU, gamma=vr.GAMMA_V))
    for x in levels:
        if x != levels[0]:
            L = None; L = RD.inject(B, seed, n_incidents=N_INC, merge=RL.merge, **{knob: x})
        elif part != 'mimicry':
            continue                                                 # the clean ledger is stored once, with mimicry
        ctx = RL.Ctx(L, **C.TRG_CFG)
        rows = {}
        for i in it:
            for m, r in case(ctx, L, L.incidents[i], w).items():
                d = rows.setdefault(m, {})
                for k, v in r.items():
                    d.setdefault(k, []).append(v)
        R['levels'][x] = rows
        print(part, x, f'{time.time() - t0:.0f} s', {m: (round(np.mean(v['final_hit']), 3), round(np.mean(v['rec']), 3), round(np.mean(v['f1']), 3))
                                                     for m, v in rows.items() if m != 'bounds'}, flush=True)
        b = rows['bounds']
        print('   bounds: lower ok', sum(b['low_ok']), 'upper ok', sum(b['up_ok']), 'of', sum(b['n']), '| certified', sum(b['cert']), 'wrong',
              sum(c and not r and v for c, r, v in zip(b['cert'], b['cert_right'], b['visible'])), flush=True)
        R['runtime_s'] = time.time() - t0
        C.dump_atomic(R, f'{C.RES}/real_vr_{part}_seed{seed}.pkl')


if __name__ == '__main__':
    for p in sys.argv[2:] or ['mimicry', 'dust', 'slow']:
        run(int(sys.argv[1]), p)

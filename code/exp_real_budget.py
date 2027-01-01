"""R4: RQ4 to RQ6 on the incidents that R1 injects into real Ethereum traffic (Section VI-I): search budgets, score
components, missing records, evidence context, snapshot validation and claim verification.
Usage: python exp_real_budget.py SEED

Ledger, split, weights and metrics are those of 'exp_real.py inject SEED'; the settings are those of exp_main.py.  The R
and C components are constant on this ledger, so they are not ablated.  The label source of this ledger is one public
snapshot of Etherscan labels, treated as curated; it holds no swaps, hence no decoder outputs."""
import sys, time
import numpy as np
import common as C, evr, trg, real_lean as RL
from exp_real_attacks import clean
from ledger import ACCOUNT

evr.build_index = RL.index                                       # evr.make_cache re-indexes its faulty copy of the ledger
KEYS = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'scanned', 'n_edges']
BUDGETS = [250, 500, 1000, 2000, 4000, 8000]


def neighborhood(L, seed, t_max, hops=3):
    """Records of the forward neighborhood that evr.select_context('dump') collects, one array operation per hop."""
    hi = int(np.searchsorted(L.t, t_max, side='right'))
    fr, seen, out = np.array([L.dst[seed]]), np.zeros(L.N, bool), [np.array([seed])]
    for _ in range(hops):
        fr = fr[(L.kind[fr] == ACCOUNT) & ~seen[fr]]
        seen[fr] = True
        a, n = L.out_ptr[fr], L.out_ptr[fr + 1] - L.out_ptr[fr]
        e = L.out_eids[np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())]
        e = e[(e > seed) & (e < hi)]
        out.append(e); fr = np.unique(L.dst[e])
    return np.concatenate(out)


def fill(L, order, budget):
    used, atoms = 0, set()
    for e in order:
        c = evr.ntok(evr.ser_event(L, int(e)))
        if used + c > budget:
            break
        used += c; atoms.add(int(e))
    return atoms, used


def main(seed):
    t0 = time.time()
    B = RL.load()
    L, iv, it = clean(B, seed)
    ctx = RL.Ctx(L, **C.TRG_CFG)
    w = C.learn(ctx, [L.incidents[i] for i in iv], seed)[0]
    test = [L.incidents[i] for i in it]
    rng = np.random.default_rng(seed)
    R = dict(seed=seed, w=w.tolist(), n_test=len(test), typology=[i['typology'] for i in test])
    col = lambda rows, keys=KEYS: {k: [float(r[k]) for r in rows] for k in keys}
    q = lambda c, ww=w, **kw: col([C.run_method(c, L, i, 'TRG-L', ww, rng, **kw) for i in test])
    log = lambda what: print(what, f'{time.time() - t0:.0f} s', flush=True)

    # ---- RQ4: budgets and components
    R['beam'] = {b: q(ctx, b=b) for b in [1, 2, 4, 8, 16, 32, 64]}
    R['depth'] = {h: q(ctx, H=h) for h in [3, 4, 6, 8, 10, 12]}
    R['scanbudget'] = {d: q(ctx, d=d) for d in [4, 8, 16, 32, 64, 128]}
    R['ablation'] = {}
    for base, ww in (('learned', np.asarray(w)), ('uniform', np.full(5, .2))):
        for j, c in enumerate(['none', 'I', 'T', 'B']):
            x = ww.copy()
            if j:
                x[j - 1] = 0
            R['ablation'][f'{base}-{c}'] = q(ctx, x / x.sum())
    log('budgets')

    # ---- RQ5: context selection
    L.out_ptr, L.out_eids = RL._by_node(L.src, np.arange(L.M, dtype=np.int32), L.N)
    cand = {i['id']: trg.trg_search(ctx, i['seed_eid'], w=tuple(w), k=C.K) for i in test}
    R['context'], R['hood'] = {}, []
    hood = {}
    for i in test:
        s = i['seed_eid']; tm = ctx.t[s] + ctx.window
        e = neighborhood(L, s, tm)
        R['hood'].append(len(e))
        d = np.abs(L.t[e] - L.t[s]) / (1 + np.log1p(L.usd[e]))
        hood[i['id']] = dict(dump=np.sort(e)[:600], proximity=e[np.argsort(d, kind='stable')[:600]])
    for m in ['greedy', 'topk', 'random', 'dump', 'proximity']:
        R['context'][m] = {}
        for bd in BUDGETS:
            rows = []
            for i in test:
                atoms, used = fill(L, hood[i['id']][m], bd) if m in ('dump', 'proximity') else \
                    evr.select_context(L, cand[i['id']], bd, m, rng=rng)
                gt = i['gt'] - {i['seed_eid']}; ra = set(atoms) - {i['seed_eid']}
                rows.append(dict(rec=len(ra & gt) / len(gt), prec=len(ra & gt) / max(len(ra), 1), tokens=used))
            R['context'][m][bd] = col(rows, ['rec', 'prec', 'tokens'])
    del L.out_ptr, L.out_eids, hood
    log('context')

    # ---- RQ5: snapshot validation; RQ6: scripted and adversarial claims on the validated contexts
    R['evr'], chains10 = {}, {}
    protect = [i['seed_eid'] for i in L.incidents]
    for cr in [0, .05, .1, .2, .3]:
        Cc = evr.make_cache(L, cr, np.random.default_rng(seed * 100 + int(round(cr * 100))), protect)
        cc = RL.Ctx(Cc, **C.TRG_CFG)
        rows = {m: [] for m in ['snapshot', 'without', 'discard', 'with']}
        for i in test:
            gt = i['gt'] - {i['seed_eid']}
            Pc = trg.trg_search(cc, i['seed_eid'], w=tuple(w), k=C.K)
            if cr == 0.1:
                chains10[i['id']] = evr.validate_chains(L, Cc.fault, Pc, 'repair')
            for mode in rows:
                bad, vv = set(), None
                if mode == 'snapshot':
                    PP = cand[i['id']]
                elif mode == 'without':
                    PP = Pc; vv = evr.cache_view(Cc, set().union(*[set(p.eids) for p in Pc])); bad = set(vv)
                else:
                    PP = evr.validate_chains(L, Cc.fault, Pc, 'repair' if mode == 'with' else 'discard')
                atoms, used = evr.select_context(L, PP, 2000, 'greedy', view=vv)
                good = atoms - bad
                rows[mode].append(dict(contra=len(atoms & bad) / max(len(atoms), 1), rec=len(good & gt) / len(gt),
                                       prim=float(i['primary'] in good), tokens=used, n_chains=len(PP)))
        R['evr'][cr] = {m: col(v, ['contra', 'rec', 'prim', 'tokens', 'n_chains']) for m, v in rows.items()}
        del Cc, cc
        log(f'validation {cr}')
    R['claims'] = {}
    for name, kw in (('scripted', dict(p_h=0.1)), ('adversarial', dict(p_h=1.0, adversarial=True))):
        n = dict(claims=0, false=0, by_id=0, released_false=0, released=0, supported=0)
        for i in test:
            PP = chains10[i['id']]
            atoms, _ = evr.select_context(L, PP, 2000, 'greedy')
            if not atoms:
                continue
            for c in evr.make_claims(L, PP, atoms, None, np.random.default_rng(seed * 1000 + i['id'] * 7), p_dec_err=0,
                                     p_label_err=0, **kw):
                if c['type'] == 'intent':
                    continue
                c['tier'] = 1                                    # one curated label source
                bad = evr.claim_truth(L, c) == 'con'; rel = evr.verify(L, c, 2) == 'release'
                n['claims'] += 1; n['false'] += bad; n['supported'] += not bad
                n['by_id'] += bad and evr.verify(L, c, 1) == 'release'
                n['released_false'] += bad and rel; n['released'] += rel
        R['claims'][name] = {k: int(v) for k, v in n.items()}
    print(R['claims'], flush=True)

    # ---- RQ4: missing records
    R['missing'] = {}
    keep = np.zeros(L.M, bool); keep[[i['seed_eid'] for i in test]] = True
    for mr in [0, .1, .2, .3]:
        RL.index(L, drop=(np.random.default_rng(seed + 9).random(L.M) < mr) & ~keep)
        c2 = RL.Ctx(L, **C.TRG_CFG)
        rows = {m: [] for m in ['TRG-L', 'TTR', 'Haircut']}
        for i in test:
            nb = C.union_size(trg.trg_search(c2, i['seed_eid'], w=tuple(w)), i['seed_eid'])
            for m in rows:
                rows[m].append(C.run_method(c2, L, i, m, w, rng, nb=nb))
        R['missing'][mr] = {m: col(v) for m, v in rows.items()}
        log(f'missing {mr}')
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/real_budget_seed{seed}.pkl')


if __name__ == '__main__':
    main(int(sys.argv[1]))

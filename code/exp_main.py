"""Main experiments (RQ1, RQ2, RQ4-RQ6) for one dataset seed.  Usage: python exp_main.py SEED"""
import sys, time, pickle
import numpy as np
import common as C, ledger, trg, evr

METHODS = ['BFS', 'Random walk', 'Poison', 'FIFO', 'Haircut', 'APPR', 'TTR', 'Risk-guided beam',
           'Embedding-guided beam', 'Value-guided beam', 'TRG-U', 'TRG-L']
RAW_KEYS = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'exit_rec', 'acc_rec', 'scanned', 'time_ms']


def main(seed):
    R = {'seed': seed}
    t0 = time.time()
    L, D = C.build(seed, fast=False)
    R['data'] = dict(M=int(L.M), N=int(L.N), n_inc=len(L.incidents), illicit=int(L.label.sum()),
                     lowrisk=int(L.lowrisk.sum()), sybil=int(L.sybil.sum()),
                     gt_mean=float(np.mean([len(i['gt']) for i in L.incidents])),
                     typ=[i['typology'] for i in L.incidents])
    R['det'] = D['res']; R['imp'] = D['imp']
    r = D['risk']; part = D['part']
    if seed == 0:
        R['curves'] = {k: {kk: vv[::max(1, len(vv) // 400)].tolist() for kk, vv in v.items()} for k, v in D['curves'].items()}
        acc = L.kind == 0
        R['char'] = dict(outdeg=np.bincount(L.outdeg[acc]).tolist(), usd=np.log10(L.usd[L.usd > 0][::7] + 1e-9).tolist(),
                         hop_delay=[], gt_len={t: [] for t in ledger.TYPOLOGIES})
        for inc in L.incidents:
            g = sorted(inc['gt'])
            R['char']['hop_delay'] += (np.diff(L.t[g]) / 3600).tolist()
            R['char']['gt_len'][inc['typology']].append(len(inc['gt']))
    roles = dict(benign=(L.label == 0) & (L.kind == 0) & (L.lowrisk == 0) & (part == 2),
                 attacker=(L.label == 1) & (L.sybil == 0) & (part == 2), sybil=(L.sybil == 1) & (part == 2),
                 lowrisk_mule=(L.lowrisk == 1))
    R['risk_roles'] = {k: np.quantile(r[m], [.05, .25, .5, .75, .95]).tolist() for k, m in roles.items()}
    R['risk_samples'] = {k: r[m][:3000].tolist() for k, m in roles.items()}
    print('detect done', round(time.time() - t0, 1), flush=True)

    train, val, test = C.splits(L, D)
    ctx = C.make_ctx(L, D)
    rng = np.random.default_rng(seed)
    w, npairs = C.learn(ctx, val, seed)
    R['w_learn'] = w.tolist(); R['n_pairs'] = npairs; R['n_test'] = len(test); R['n_val'] = len(val)

    # ---- RQ2: main comparison
    rows = {m: [] for m in METHODS}; per_typ = {m: {} for m in METHODS}
    for inc in test:
        P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w))
        nb = C.union_size(P, inc['seed_eid'])
        for m in METHODS:
            x = C.run_method(ctx, L, inc, m, w, rng, nb=nb)
            x['typology'] = inc['typology']
            rows[m].append(x)
            per_typ[m].setdefault(inc['typology'], []).append(x)
    R['paths'] = {m: C.agg([{k: v for k, v in x.items() if k != 'typology'} for x in v]) for m, v in rows.items()}
    R['paths_time_p95'] = {m: float(np.percentile([x['time_ms'] for x in v], 95)) for m, v in rows.items()}
    R['paths_raw'] = {m: {k: [x[k] for x in v] for k in RAW_KEYS} for m, v in rows.items()}
    R['paths_typ'] = {m: {t: dict(f1=float(np.mean([x['f1'] for x in xs])), final=float(np.mean([x['final_hit'] for x in xs])),
                              rec=float(np.mean([x['rec'] for x in xs])), n=len(xs))
                          for t, xs in d.items()} for m, d in per_typ.items()}
    # original design for reference: chronological scan, saturating retention (kappa = 0.25)
    ctx1 = C.make_ctx(L, D, scan='chrono', kappa=0.25)
    w1, _ = C.learn(ctx1, val, seed)
    R['w_v1'] = w1.tolist()
    R['v1'] = C.agg([C.run_method(ctx1, L, i, 'TRG-L', w1, rng, gamma=0.0) for i in test])
    R['noguard'] = C.agg([C.run_method(ctx, L, i, 'TRG-L', w, rng, gamma=0.0) for i in test])
    print('paths done', round(time.time() - t0, 1), flush=True)

    # ---- budgets
    R['beam'] = {b: C.agg([C.run_method(ctx, L, i, 'TRG-L', w, rng, b=b) for i in test]) for b in [1, 2, 4, 8, 16, 32, 64, 128]}
    R['depth'] = {Hh: C.agg([C.run_method(ctx, L, i, 'TRG-L', w, rng, H=Hh) for i in test]) for Hh in [3, 4, 6, 8, 10, 12]}
    R['scanbudget'] = {d: C.agg([C.run_method(ctx, L, i, 'TRG-L', w, rng, d=d) for i in test]) for d in [4, 8, 16, 32, 64, 128]}

    # ---- exact enumeration oracle (bounded H = 6, d = 16)
    if seed <= 4:
        orc = []
        for inc in test:
            O = trg.exhaustive(ctx, inc['seed_eid'], tuple(w), H=6, d=16, k=10)
            if O is None:
                continue
            okeys = {p.eids for p in O}
            row = dict(f1_oracle=trg.path_metrics(L, inc, O, ctx=ctx)['f1'])
            for b in [2, 8, 32]:
                Bp = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w), H=6, d=16, b=b)
                row[f'overlap_b{b}'] = len(okeys & {p.eids for p in Bp}) / max(len(okeys), 1)
                row[f'f1_b{b}'] = trg.path_metrics(L, inc, Bp, ctx=ctx)['f1']
                row[f'score_ratio_b{b}'] = sum(p.score for p in Bp) / max(sum(p.score for p in O), 1e-9)
            orc.append(row)
        R['oracle'] = C.agg(orc) if orc else None; R['oracle_n'] = len(orc)

    # ---- component ablation
    R['ablation'] = {}
    for base_name, base in [('learned', np.asarray(w)), ('uniform', np.full(5, .2))]:
        for j, cname in enumerate(['none'] + trg.COMP):
            ww = base.copy()
            if cname != 'none':
                ww[j - 1] = 0
                if ww.sum() == 0:
                    ww = np.full(5, .25); ww[j - 1] = 0
                ww = ww / ww.sum()
            R['ablation'][f'{base_name}-{cname}'] = C.agg([C.run_method(ctx, L, i, 'TRG-L', ww, rng) for i in test])

    # ---- detector noise
    R['risknoise'] = {}
    for sig in [0, .1, .2, .3, .5, .8]:
        rn = np.clip(r + np.random.default_rng(seed + 7).normal(0, sig, len(r)), 0, 1)
        c2 = C.make_ctx(L, D, risk=rn)
        R['risknoise'][sig] = {'Risk-guided beam': C.agg([C.run_method(c2, L, i, 'Risk-guided beam', w, rng) for i in test]),
                               'TRG-U': C.agg([C.run_method(c2, L, i, 'TRG-U', w, rng) for i in test]),
                               'TRG-L': C.agg([C.run_method(c2, L, i, 'TRG-L', w, rng) for i in test])}

    # ---- missing records
    R['missing'] = {}
    trav0 = L.traversable.copy()
    keep_seed = np.zeros(L.M, bool); keep_seed[[i['seed_eid'] for i in test]] = True
    for mr in [0, .05, .1, .2, .3]:
        drop = np.random.default_rng(seed + 9).random(L.M) < mr
        L.traversable = trav0 & (~drop | keep_seed)
        ledger.build_band_index(L)
        c2 = C.make_ctx(L, D)
        res = {}
        for m in ['Haircut', 'TTR', 'Value-guided beam', 'TRG-U', 'TRG-L', 'BFS']:
            rr = []
            for inc in test:
                P = trg.trg_search(c2, inc['seed_eid'], w=tuple(w))
                rr.append(C.run_method(c2, L, inc, m, w, rng, nb=C.union_size(P, inc['seed_eid'])))
            res[m] = C.agg(rr)
        R['missing'][mr] = res
    L.traversable = trav0
    ledger.build_band_index(L)
    print('robust done', round(time.time() - t0, 1), flush=True)

    # ---- RQ5: context selection under token budgets
    budgets = [250, 500, 1000, 2000, 4000, 8000]
    R['context'] = {}
    cand = {inc['id']: trg.trg_search(ctx, inc['seed_eid'], w=tuple(w), k=C.K) for inc in test + val}   # TRG's k chains
    for meth in ['greedy', 'topk', 'random', 'dump', 'proximity']:
        R['context'][meth] = {}
        for Bd in budgets:
            rr = []
            for inc in test:
                atoms, used = evr.select_context(L, cand[inc['id']], Bd, meth, ctx=ctx, seed=inc['seed_eid'], rng=rng)
                gt = set(inc['gt']) - {inc['seed_eid']}          # the seed is given, as in event recall
                ra = set(atoms) - {inc['seed_eid']}
                rr.append(dict(rec=len(ra & gt) / len(gt), prec=len(ra & gt) / max(len(ra), 1), tokens=used,
                               decoy=sum(1 for e in atoms if L.inc[e] <= -2) / max(len(atoms), 1)))
            R['context'][meth][Bd] = C.agg(rr)
    ft = [evr.select_context(L, [], 10 ** 9, 'dump', ctx=ctx, seed=i['seed_eid'])[1] for i in test]
    R['full_tokens'] = float(np.mean(ft)); R['full_tokens_p95'] = float(np.percentile(ft, 95))

    # ---- RQ5: evidence validation.  TRG searches an indexer cache in which a fraction of the records is stale or
    #      wrong; EVR validates the chains against the canonical snapshot.  'snapshot' searches the snapshot itself.
    R['evr'] = {}
    protect = [i['seed_eid'] for i in L.incidents]
    chains10 = {}
    for cr in [0, .05, .1, .2, .3]:
        Cc = evr.make_cache(L, cr, np.random.default_rng(seed * 100 + int(round(cr * 100))), protect)
        ctx_c = C.make_ctx(Cc, D)
        rr = {m: [] for m in ['snapshot', 'without', 'discard', 'with']}
        for inc in test:
            gt = set(inc['gt']) - {inc['seed_eid']}; prim = inc['primary']      # the seed is given, as in event recall
            Pc = trg.trg_search(ctx_c, inc['seed_eid'], w=tuple(w), k=C.K)
            if cr == 0.1:
                chains10[inc['id']] = evr.validate_chains(L, Cc.fault, Pc, 'repair')
            for mode in rr:
                bad = set()
                if mode == 'snapshot':
                    PP, vv = cand[inc['id']], None
                elif mode == 'without':
                    PP = Pc; vv = evr.cache_view(Cc, set().union(*[set(p.eids) for p in Pc])); bad = set(vv)
                else:
                    PP, vv = evr.validate_chains(L, Cc.fault, Pc, 'repair' if mode == 'with' else 'discard'), None
                atoms, used = evr.select_context(L, PP, 2000, 'greedy', view=vv)
                good = atoms - bad                          # records whose content agrees with the snapshot
                rr[mode].append(dict(contra=len(atoms & bad) / max(len(atoms), 1), rec=len(good & gt) / len(gt),
                                     prim=float(prim in good), tokens=used, n_chains=len(PP)))
        R['evr'][cr] = {k: C.agg(v) for k, v in rr.items()}
        R['evr'][cr]['fault_rate_records'] = float((Cc.fault >= 0).mean())
        del Cc, ctx_c

    # ---- RQ6: claim verification on EVR contexts (search over the cache at 10% inconsistency, repair-or-truncate)
    def claims_for(incs, p_h, sd=0, adversarial=False):
        out = []
        for inc in incs:
            PP = chains10[inc['id']]
            rg = np.random.default_rng(seed * 1000 + inc['id'] * 7 + sd)
            atoms, _ = evr.select_context(L, PP, 2000, 'greedy')
            pscore = {e: max([p.score for p in PP if e in p.eset] + [0]) for e in atoms}
            for c in evr.make_claims(L, PP, atoms, None, rg, p_h=p_h, adversarial=adversarial):
                c['truth'] = evr.claim_truth(L, c)
                c['ps'] = pscore.get(c.get('e'), 0.0) if c.get('e') is not None else 0.0
                c['inc'] = inc['id']
                out.append(c)
        return out

    def rates(Cl, decide):
        tr = [c for c in Cl if c['truth'] == 'sup']; fa = [c for c in Cl if c['truth'] != 'sup']
        rel = [c for c in Cl if decide(c) == 'release']
        return dict(far=sum(1 for c in fa if decide(c) == 'release') / max(len(fa), 1),
                    frr=sum(1 for c in tr if decide(c) != 'release') / max(len(tr), 1),
                    prec=sum(1 for c in rel if c['truth'] == 'sup') / max(len(rel), 1),
                    cov=sum(1 for c in tr if decide(c) == 'release') / max(len(tr), 1),
                    n=len(Cl), n_unsup=len(fa), n_rel=len(rel),
                    n_rel_false=sum(1 for c in rel if c['truth'] != 'sup'))

    R['verify'] = {}
    for p_h in [0, .05, .1, .2, .3]:
        Cl = claims_for(test, p_h)
        for lv, nm in [(0, 'none'), (1, 'reference'), (2, 'predicate')]:
            R['verify'][f'{p_h}|evr|{nm}'] = rates(Cl, lambda c, lv=lv: evr.verify(L, c, lv))
    # adversarial (compromised / prompt-injected) generator; sd=0 as in the scripted runs above, so it faces the same contexts
    # and the same decoder and label outputs (source errors are drawn before any generator fault)
    Ca = claims_for(test, 1.0, adversarial=True, sd=0)
    dec = [evr.verify(L, c, 2) for c in Ca]
    R['adversarial'] = dict(
        n=len(Ca), n_false=sum(1 for c in Ca if c['truth'] != 'sup'),
        released_false=sum(1 for c, d in zip(Ca, dec) if d == 'release' and c['truth'] != 'sup'),
        trusted_src_errors=sum(1 for c in Ca if c['type'] in evr.FALLIBLE and c['err_src'] and c['tier'] == 1),
        by_type={t: dict(n=sum(1 for c in Ca if c['type'] == t),
                         released_false=sum(1 for c, d in zip(Ca, dec) if c['type'] == t and d == 'release' and c['truth'] != 'sup'))
                 for t in evr.CLAIM_TYPES},
        reference_released_false=sum(1 for c in Ca if evr.verify(L, c, 1) == 'release' and c['truth'] != 'sup'))
    # claims for calibration / guaranteed release (scored later against a separate calibration ledger)
    keep = lambda c: c['type'] != 'intent' and evr.verify(L, c, 2) in ('release', 'uncertain')
    Ct = [c for c in claims_for(test, .1, sd=2) if keep(c)]
    R['release_claims'] = dict(X=np.array([evr.claim_features(L, c, c['ps']) for c in Ct]).reshape(-1, 10),
                               y=np.array([c['truth'] == 'sup' for c in Ct], bool),
                               det=np.array([evr.verify(L, c, 2) == 'release' for c in Ct], bool),
                               typ=[c['type'] for c in Ct], tier=[c['tier'] for c in Ct])
    Cb = claims_for(test, .1)
    R['claim_breakdown'] = {t: dict(n=sum(1 for c in Cb if c['type'] == t),
                                    unsup=sum(1 for c in Cb if c['type'] == t and c['truth'] != 'sup'),
                                    released_unsup=sum(1 for c in Cb if c['type'] == t and c['truth'] != 'sup' and evr.verify(L, c, 2) == 'release'),
                                    qualified=sum(1 for c in Cb if c['type'] == t and evr.verify(L, c, 2) == 'uncertain'))
                            for t in evr.CLAIM_TYPES}
    print('verify done', round(time.time() - t0, 1), flush=True)
    R['runtime_total_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/main_seed{seed}.pkl')


if __name__ == '__main__':
    main(int(sys.argv[1]))

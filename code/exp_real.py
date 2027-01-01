"""Real-data evaluation (Section VI-I) on nine days of Ethereum mainnet, 2022-03-22 to 2022-03-30 (native ETH).

  python exp_real.py inject SEED   R1: laundering incidents injected into the real window (exact ground truth)
  python exp_real.py ronin         R2: the Ronin bridge theft of 2022-03-23, traced on the unmodified real ledger
  python exp_real.py trailcheck    R2: do the trail's accounts hold funds other than the stolen ETH? (after ronin)
  python exp_real.py diag [SEED]   R1 diagnostic on the test incidents of one run (after inject SEED; default 0)

No detector is trained on real data (there are no labels to train it on), so the risk is 0 and the embedding is the
same for every node: the R and C components carry no information, and the risk- and embedding-guided beams are left
out.  TRG-L uses the weights fitted on the validation incidents of the run (R1) or, as 'TRG-L (sim)', the mean weights
learned on SynLedger (Section VI-D), without any re-fitting.  'TRG-L (no dedup)' is TRG-L without route
de-duplication of the answer set (diagnostic).

Timing.  The real ledger is held in large Python lists (Ctx); they are static, so they are frozen out of the garbage
collector once built: otherwise every full collection traverses ~10^8 list references (0.4 s for six lists of the
window's length on our CPU) and the cost lands on whichever query happens to trigger it."""
import sys, time, pickle, glob, os, gc
import numpy as np
import common as C, trg, baselines, real_data as RD
from ledger import ACCOUNT, EXCHANGE, BRIDGE_N, CONTRACT, DEPOSIT, BRIDGE, DAY

METHODS = ['BFS', 'Random walk', 'Poison', 'FIFO', 'Haircut', 'APPR', 'TTR', 'Value-guided beam', 'TRG-U', 'TRG-L']
N_INC, N_VAL = 160, 40
KEYS = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'term_hit', 'exit_rec', 'acc_rec', 'lr_rec', 'decoy', 'real',
        'n_edges', 'scanned', 'time_ms']
EXPLOITER = '0x098b716b8aaf21512996dc57eb0615e2383e2f96'      # "Ronin Bridge Exploiter" (OFAC SDN, 2022-04-14)
WIDE = dict(b=256, k=50)                                          # R2 budget variant of TRG


def sim_weights():
    Ws = [pickle.load(open(f, 'rb'))['w_learn'] for f in sorted(glob.glob(f'{C.RES}/main_seed*.pkl'))]
    return np.mean(Ws, axis=0)


def real_ctx(L):
    ctx = trg.Ctx(L, np.zeros(L.N), np.ones((L.N, 1)), **C.TRG_CFG)
    gc.collect(); gc.freeze()
    return ctx


def search(ctx, s, name, w, rng, **kw):
    if name == 'BFS':
        return trg.bfs_search(ctx, s)
    if name == 'Random walk':
        return trg.random_walks(ctx, s, rng)
    if name in C.BEAMS:
        return trg.trg_search(ctx, s, w=C.BEAMS[name])
    return trg.trg_search(ctx, s, w=tuple(w), **kw)


def run(ctx, L, inc, name, w, rng, nb, **kw):
    """common.run_method, plus the share of the returned records that are real background records."""
    s = inc['seed_eid']
    t = time.perf_counter(); sc0 = ctx.scanned
    if name in C.RANKERS:
        E, terms, scanned = C.RANKERS[name](ctx, s, nb)
        m = trg.path_metrics(L, inc, edges=E, terms=terms)
    else:
        P = search(ctx, s, name, w, rng, **kw)
        m = trg.path_metrics(L, inc, P, ctx=ctx, gamma=C.TRG_GAMMA if name.startswith('TRG') else 0.0)
        E = set().union(*[set(p.eids) for p in P]) if P else set()
        scanned = ctx.scanned - sc0
    m['time_ms'] = (time.perf_counter() - t) * 1e3
    m['scanned'] = scanned
    E = set(E) - {s}
    m['real'] = sum(1 for e in E if L.real[e]) / len(E) if E else 0.0
    return m


# ------------------------------------------------------------------------------------------------- R1
def inject_main(seed):
    t0 = time.time()
    B = RD.build_real()
    kinds = {k: int(np.sum(B.kind == v)) for k, v in [('account', ACCOUNT), ('exchange', EXCHANGE),
                                                       ('bridge', BRIDGE_N), ('contract', CONTRACT)]}
    data = dict(M_real=int(B.M), N_real=int(B.N), kinds=kinds, failed=int(np.sum(B.status == 0)),
                deposits=int(np.sum(B.typ == DEPOSIT)), bridges=int(np.sum(B.typ == BRIDGE)),
                trav=int(B.traversable.sum()), days=B.days)
    L = RD.inject(B, seed, n_incidents=N_INC)
    del B
    data.update(M=int(L.M), N=int(L.N), injected=int((~L.real).sum()),
                gt=int(sum(len(i['gt']) for i in L.incidents)),
                typ=[i['typology'] for i in L.incidents], mules=int(L.lowrisk.sum()))
    # real activity of the low-risk mules that carry stolen funds (commingling with real business)
    mules = sorted({int(v) for i in L.incidents for e in i['gt'] for v in (L.src[e], L.dst[e])
                    if v < L.n_real and L.lowrisk[v]})
    rout = np.bincount(L.src[L.real], minlength=L.N)
    data['mule_real_out'] = rout[mules].tolist()
    print('data', data['M'], data['N'], round(time.time() - t0), 's', flush=True)
    R = dict(seed=seed, data=data)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N_INC)
    val = [L.incidents[i] for i in perm[:N_VAL]]
    test = [L.incidents[i] for i in perm[N_VAL:]]
    test = test[:int(os.environ.get('BETA_REAL_NTEST', 0)) or len(test)]      # smoke tests only
    ctx = real_ctx(L)
    w, npairs = C.learn(ctx, val, seed)
    ws = sim_weights()
    R.update(w=w.tolist(), w_sim=ws.tolist(), n_pairs=npairs, n_val=len(val), n_test=len(test))
    print('weights', np.round(w, 3), 'sim', np.round(ws, 3), round(time.time() - t0), 's', flush=True)
    # variants of TRG-L: (method, weights, search options)
    var = {m: (m, w, {}) for m in METHODS}
    var['TRG-L (sim)'] = ('TRG-L', ws, {})
    var['TRG-L (no dedup)'] = ('TRG-L', w, dict(dedup=False))
    names = list(var)
    rows = {m: [] for m in names}
    win = []
    for j, inc in enumerate(test):
        P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w))
        nb = C.union_size(P, inc['seed_eid'])
        for m in names:
            name, wm, kw = var[m]
            x = run(ctx, L, inc, name, wm, rng, nb, **kw)
            x['typology'] = inc['typology']
            rows[m].append(x)
        lo, hi = baselines._window(ctx, inc['seed_eid'])
        win.append(baselines._n_processed(ctx, lo, hi))
        if j % 10 == 0:
            print(j, inc['typology'], {m: round(rows[m][-1]['f1'], 2) for m in ['TRG-L', 'Haircut', 'TTR']},
                  round(time.time() - t0), 's', flush=True)
    R['rows'] = {m: {k: [x[k] for x in v] for k in KEYS + ['typology']} for m, v in rows.items()}
    R['paths'] = {m: {k: float(np.nanmean([x[k] for x in v])) for k in KEYS} for m, v in rows.items()}
    R['window'] = win
    R['gt_len'] = [len(i['gt']) for i in test]
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/real_inject_seed{seed}.pkl')
    print('done', round(time.time() - t0), 's', flush=True)


# ------------------------------------------------------------------------------------------------- R2
def describe(L, e):
    s, d = int(L.src[e]), int(L.dst[e])
    nm = lambda v: L.names.get(v, '') if v < L.n_real else 'injected'
    return dict(eid=int(e), t=float(L.t[e]), utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime(L.T0 + L.t[e])),
                src=L.addr[s].as_py(), dst=L.addr[d].as_py(), src_name=nm(s), dst_name=nm(d),
                dst_kind=int(L.kind[d]), eth=float(L.amt[e]), typ=int(L.typ[e]), status=int(L.status[e]),
                tx=L.tx[e].as_py() if hasattr(L, 'tx') else None, block=int(L.block[e]))


def trail(L, seed, W=7 * DAY, min_eth=1.0, hops=8):
    """Reference trail of the stolen ETH, built from the raw ledger independently of every method: each committed
    record of at least min_eth that an address holding stolen funds sends after it first received them, within W of
    the theft, followed until a non-account node or an address that does not move the funds on.  Records back into
    the theft's recipient carry the counterparties' own funds and are left out."""
    t_max = L.t[seed] + W
    v0 = int(L.dst[seed])
    first = {v0: int(seed)}; frontier = [v0]; out = []
    for h in range(1, hops + 1):
        nxt = []
        for v in frontier:
            a, b = L.tout_ptr[v], L.tout_ptr[v + 1]
            for e in L.tout_eids[a:b].tolist():
                d = int(L.dst[e])
                if e <= first[v] or L.t[e] > t_max or L.amt[e] < min_eth or d == v0:
                    continue
                out.append((h, e))
                if L.kind[d] == ACCOUNT and d not in first:
                    first[d] = e; nxt.append(d)
        frontier = nxt
    return out


def real_weights():
    fs = sorted(glob.glob(f'{C.RES}/real_inject_seed*.pkl'))
    return np.mean([pickle.load(open(f, 'rb'))['w'] for f in fs], axis=0) if fs else None


def _ronin_query(ctx, s, name, w, rng, nb, **kw):
    """One query of the case study: (returned records, ranked cash-outs, records read, ms, chains or None)."""
    t = time.perf_counter(); sc0 = ctx.scanned
    if name in C.RANKERS:
        E, terms, scanned = C.RANKERS[name](ctx, s, nb)
        chains = None
    else:
        Pm = search(ctx, s, name, w, rng, **kw)
        E = set().union(*[set(p.eids) for p in Pm]) if Pm else set()
        terms = trg.rank_terminals(ctx, Pm, C.TRG_GAMMA if name.startswith('TRG') else 0.0)
        scanned = ctx.scanned - sc0
        chains = [[int(e) for e in p.eids] for p in Pm]
    ms = (time.perf_counter() - t) * 1e3
    return set(E) - {s}, list(terms), int(scanned), ms, chains


def ronin_main():
    t0 = time.time()
    L = RD.build_real(with_tx=True)
    L.real = np.ones(L.M, bool)
    ex = RD.pc.index_in(RD.pa.array([EXPLOITER]), value_set=L.addr).to_pylist()[0]
    cand = np.flatnonzero((L.dst == ex) & L.traversable)
    seed = int(cand[np.argmax(L.amt[cand])])
    R = dict(seed=describe(L, seed), M=int(L.M), N=int(L.N))
    print('seed', R['seed'], flush=True)
    tr = trail(L, seed)
    R['trail'] = [dict(hop=h, **describe(L, e)) for h, e in tr]
    gt = {e for _, e in tr}
    outs = [e for e in gt if L.terminal_type[e]]                    # cash-outs on the trail
    R['trail_n'] = len(gt); R['trail_eth_out'] = float(sum(L.amt[e] for e in outs)); R['trail_outs'] = len(outs)
    R['hop1_eth'] = float(sum(L.amt[e] for h, e in tr if h == 1))
    print('trail', len(gt), 'records,', len(outs), 'cash-outs,', R['trail_eth_out'], 'ETH', flush=True)
    ctx = real_ctx(L)
    lo, hi = baselines._window(ctx, seed)
    R['window_records'] = baselines._n_processed(ctx, lo, hi)
    ws, wr = sim_weights(), real_weights()
    rng = np.random.default_rng(0)
    P = trg.trg_search(ctx, seed, w=tuple(ws))
    nb = C.union_size(P, seed)
    # (row, method, weights, search options, ranker budget); the TRG rows use the SynLedger weights unless stated.
    # Rankers return as many records as TRG (nb).  'TRG-L (wide)' widens the beam and the answer set (b=256, k=50);
    # the '(wide)' rankers return as many records as it does.
    Pw = trg.trg_search(ctx, seed, w=tuple(ws), **WIDE)
    nbw = C.union_size(Pw, seed)
    runs = [(m, m, ws, {}, nb) for m in METHODS]
    if wr is not None:
        runs.append(('TRG-L (real)', 'TRG-L', wr, {}, nb))
    runs += [('TRG-L (no dedup)', 'TRG-L', ws, dict(dedup=False), nb), ('TRG-L (wide)', 'TRG-L', ws, WIDE, nb)]
    runs += [(f'{m} (wide)', m, ws, {}, nbw) for m in ['Haircut', 'TTR', 'APPR']]
    R['nb'], R['nb_wide'] = nb, nbw
    for m, name, w, kw, b in runs:                                   # warm-up pass, untimed
        _ronin_query(ctx, seed, name, w, rng, b, **kw)
    R['methods'] = {}
    for m, name, w, kw, b in runs:
        E, terms, scanned, ms, chains = _ronin_query(ctx, seed, name, w, rng, b, **kw)
        on = E & gt
        r = dict(n=len(E), on_trail=len(on), prec=len(on) / max(len(E), 1), rec=len(on) / len(gt),
                 eth_on_trail=float(sum(L.amt[e] for e in on)),
                 out_rec=float(sum(L.amt[e] for e in outs if e in E)) / R['trail_eth_out'],
                 outs_found=sum(1 for e in outs if e in E),
                 top_out=bool(terms) and terms[0] in gt, top3_out=sum(1 for e in terms[:3] if e in gt),
                 terms=[describe(L, e) for e in terms[:10]], scanned=scanned, time_ms=ms,
                 chains=chains, edges=sorted(int(e) for e in E))
        R['methods'][m] = r
        print(f"{m:18s} n={r['n']:4d} on_trail={r['on_trail']:3d} prec={r['prec']:.2f} rec={r['rec']:.3f} "
              f"out_rec={r['out_rec']:.2f} outs={r['outs_found']:2d} top_out={r['top_out']} scanned={r['scanned']:9d} "
              f"ms={ms:9.1f} top={[(round(x['eth'], 1), x['dst_name']) for x in r['terms'][:3]]}", flush=True)
    R['w_sim'] = ws.tolist(); R['w_real'] = None if wr is None else wr.tolist()
    R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/real_ronin.pkl')
    print('done', round(time.time() - t0), 's', flush=True)


def trail_check():
    """Does any address of the Ronin reference trail hold funds other than the stolen ETH?  For every account on the
    trail: committed inflows of at least 0.01 ETH in the window from addresses that are not on the trail, and its ETH
    inflow over the 28 days before the window.  Reads results/real_ronin.pkl and the cached day files only."""
    R = pickle.load(open(f'{C.RES}/real_ronin.pkl', 'rb'))
    tr, ex = R['trail'], R['seed']['dst']
    accts = sorted({x['dst'] for x in tr if x['dst_kind'] == ACCOUNT} | {ex})
    on_trail = {x['src'] for x in tr} | {R['seed']['src']}
    other = {a: [] for a in accts}
    for d in RD.REAL_DAYS:
        t = RD.pq.read_table(f'{RD.RCACHE}/eth_{d}.parquet', columns=['src', 'dst', 'eth', 'status'])
        t = t.filter(RD.pc.is_in(t['dst'], value_set=RD.pa.array(accts)))
        for s_, d_, e, st in zip(*(t[c].to_pylist() for c in ['src', 'dst', 'eth', 'status'])):
            if st == 1 and s_ not in on_trail and e >= 0.01:
                other[d_].append((s_, float(e)))
    pr = RD.pq.read_table(f'{RD.RCACHE}/prior_{RD.REAL_DAYS[0]}_{RD.PRIOR_DAYS}.parquet')
    pr = pr.filter(RD.pc.is_in(pr['address'], value_set=RD.pa.array(accts)))
    prior = dict(zip(pr['address'].to_pylist(), pr['eth'].to_pylist()))
    # the senders that fund the exploiter from outside the trail, and where their own ETH comes from
    senders = sorted({s_ for s_, _ in other[ex]})
    src_of = {}
    for d in RD.REAL_DAYS:
        t = RD.pq.read_table(f'{RD.RCACHE}/eth_{d}.parquet', columns=['src', 'dst', 'eth', 'status'])
        t = t.filter(RD.pc.is_in(t['dst'], value_set=RD.pa.array(senders)))
        for s_, d_, e, st in zip(*(t[c].to_pylist() for c in ['src', 'dst', 'eth', 'status'])):
            if st == 1 and e >= 0.01:
                src_of.setdefault(d_, []).append((s_, float(e)))
    out = dict(accounts=accts, other={a: v for a, v in other.items()}, prior={a: float(prior.get(a, 0.0)) for a in accts},
               exploiter=ex, ex_other_eth=float(sum(e for _, e in other[ex])), ex_other_n=len(other[ex]),
               clean=[a for a in accts if a != ex and not other[a] and prior.get(a, 0.0) == 0.0],
               senders=senders, sender_sources=src_of)
    C.dump_atomic(out, f'{C.RES}/real_trail_check.pkl')
    print(len(accts) - 1, 'trail accounts besides the exploiter;', len(out['clean']), 'received nothing else;',
          'exploiter received', round(out['ex_other_eth'], 1), 'ETH in', out['ex_other_n'], 'other records', flush=True)


# ------------------------------------------------------------------------------------------------- R1 diagnostic
DIAG = {'TRG-L': {}, 'TRG-L (b=64)': dict(b=64), 'TRG-L (k=20)': dict(k=20)}


def _cut(ranker, ctx, s, ns):
    """Run a taint ranker once and cut its ranking at each output size in ns (its score list is captured from
    baselines._finish, which sorts it in place); returns {n: (records, ranked cash-outs)}."""
    cap = {}
    fin = baselines._finish

    def keep(scores, ctx_, n):
        cap['scores'] = scores
        return fin(scores, ctx_, n)
    baselines._finish = keep
    try:
        _, terms, _ = ranker(ctx, s, max(ns))
    finally:
        baselines._finish = fin
    sc = cap['scores']
    return {n: ({e for _, e in sc[:n]}, terms) for n in ns}


def diag_main(seed=0):
    """R1 diagnostic on the test incidents of run SEED (after 'inject SEED'): (a) where the real background records that
    TRG returns leave the laundering route, and (b) whether TRG's evidence recovery is limited by its budget: TRG with a
    four times wider beam (b=64) or a doubled answer set (k=20), each against haircut taint and TTR with the same number
    of returned records."""
    t0 = time.time()
    R0 = pickle.load(open(f'{C.RES}/real_inject_seed{seed}.pkl', 'rb'))
    B = RD.build_real()
    L = RD.inject(B, seed, n_incidents=N_INC)
    del B
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N_INC)
    test = [L.incidents[i] for i in perm[N_VAL:]][:R0['n_test']]
    ctx = real_ctx(L)
    w = tuple(R0['w'])
    origin = dict(route=0, beyond=0)
    rows = {v: {m: [] for m in ['TRG', 'Haircut', 'TTR']} for v in DIAG}
    for j, inc in enumerate(test):
        s = inc['seed_eid']
        acc = trg.gt_accounts(L, inc)
        nb = {}
        for v, kw in DIAG.items():
            sc0 = ctx.scanned
            P = trg.trg_search(ctx, s, w=w, **kw)
            m = trg.path_metrics(L, inc, P, ctx=ctx, gamma=C.TRG_GAMMA)
            E = set().union(*[set(p.eids) for p in P]) - {s} if P else set()
            m['scanned'] = ctx.scanned - sc0
            m['real'] = sum(1 for e in E if L.real[e]) / len(E) if E else 0.0
            rows[v]['TRG'].append(m)
            nb[v] = C.union_size(P, s)
            if v == 'TRG-L':        # a real record sent by an account of the route is that mule's own business
                for e in E:
                    if L.real[e]:
                        origin['route' if int(L.src[e]) in acc else 'beyond'] += 1
        cut = _cut(baselines.haircut, ctx, s, sorted(set(nb.values())))
        for v in DIAG:
            Eh, th = cut[nb[v]]
            m = trg.path_metrics(L, inc, edges=Eh, terms=th)
            m['real'] = sum(1 for e in Eh - {s} if L.real[e]) / max(len(Eh - {s}), 1)
            rows[v]['Haircut'].append(m)
            Et, tt, _ = baselines.ttr(ctx, s, nb[v])
            m = trg.path_metrics(L, inc, edges=Et, terms=tt)
            m['real'] = sum(1 for e in set(Et) - {s} if L.real[e]) / max(len(set(Et) - {s}), 1)
            rows[v]['TTR'].append(m)
        if j % 20 == 0:
            print(j, {v: round(rows[v]['TRG'][-1]['f1'], 2) for v in DIAG}, round(time.time() - t0), 's', flush=True)
    keys = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'real', 'n_edges']
    out = dict(seed=seed, n_test=len(test), origin=origin, variants=DIAG,
               rows={v: {m: {k: [x[k] for x in r] for k in keys + (['scanned'] if m == 'TRG' else [])}
                         for m, r in d.items()} for v, d in rows.items()},
               runtime_s=time.time() - t0)
    C.dump_atomic(out, f'{C.RES}/real_diag_seed{seed}.pkl')
    for v in DIAG:
        print(v, {m: (round(np.mean(out['rows'][v][m]['f1']), 3), round(np.mean(out['rows'][v][m]['final_hit']), 3),
                      round(np.mean(out['rows'][v][m]['n_edges']), 1)) for m in rows[v]}, flush=True)
    print('origin of TRG real records', origin, 'done', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'inject':
        inject_main(int(sys.argv[2]))
    elif sys.argv[1] == 'trailcheck':
        trail_check()
    elif sys.argv[1] == 'diag':
        diag_main(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        ronin_main()

"""R2 (continued): eight documented thefts; five of them on their own unmodified windows of nine days (Section VI-I, supplement).
Usage: python exp_real_cases.py fetch|run KEY      (one case; its window is cached in BETA_CACHE/cases/KEY)
       python exp_real_cases.py                    (all cases)

The cases were fixed before any of them was traced: thefts of 2019 to 2022 whose thief address is published and whose stolen funds were
held or swapped into native ETH.  The query, the reference trail and the TRG weights follow exp_real_thefts.py: the seed is the
largest ETH inflow of the thief's address in the window, the trail follows every transfer of at least 1 ETH for seven days.
A second query ('all parts') names every theft record, because thieves swap stolen tokens for ETH in many parts: all inflows of
at least 1 ETH of that address, unless the sender had already received as much from the trail (money coming back).  It was added after the Harmony theft had shown the need (its
largest part is 30 ETH), and it runs for all eight thefts, so also for the three of exp_real_thefts.py.
'reported' lists further addresses that the cited report assigns to the thief; they check the trail and the methods independently of our rule."""
import datetime as dt, os, pickle, subprocess, sys, time
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get('BETA_CACHE', os.path.join(_ROOT, 'cache'))
CASES = {
    'upbit': dict(name='Upbit', day='2019-11-27', addr='0xa09871aeadf4994ca12f5c0b6056bbd1d343c029',
                  reported=['0xe5fe638a211cfb45c2067f353e471f44de9571c0', '0xad00f59e4105b5cb3b849c286bc0399eeabf183a',
                            '0x82f4d449973001c3a3a2c5cc432ee31407a4e862']),
    'cream': dict(name='Cream Finance', day='2021-10-27', addr='0x24354d31bc9d90f62fe5f2454709c32049cf866b', reported=[]),
    'lcx': dict(name='LCX', day='2022-01-08', addr='0x165402279f2c081c54b00f0e08812f3fd4560a05',
                reported=['0x5c41b35dd45e951222c5e61a34fdf0a3bd53ed72', '0x2d0699a972fd4cb1fa78b31574bd73eb53b615b3']),
    'harmony': dict(name='Harmony bridge', day='2022-06-23', addr='0x0d043128146654c7683fbf30ac98d7b2285ded00',
                    reported=['0x9e91ae672e7f7330fc6b9bab9c259bd94cd08715', '0x58f4baccb411acef70a5f6dd174af7854fc48fa9',
                              '0x1ec6f83b55c3f4cefc630442716872ba15f16430', '0x4507ac1bdf4ae5e61ffcec3a9aeda312e2505970',
                              '0x432a9cb4353bed67ec5351734d4a44c0826847ae', '0x8a0858888beeb5d1435ecd3657831699f169c3f4',
                              '0x89f89d61644c6e606efb25a01210159f102fbd8b', '0x40efc580e5cb5701797a762990d9e690108dadfd',
                              '0x20dbccd46eef96a1b78383cf0d26bb575ec00201']),
    'deribit': dict(name='Deribit', day='2022-11-01', addr='0xb0606f433496bf66338b8ad6b6d51fc4d84a44cd',
                    reported=['0x8d08aad4b2bac2bb761ac4781cf62468c9ec47b4']),
    'ronin': dict(name='Ronin bridge', day=None, addr='0x098b716b8aaf21512996dc57eb0615e2383e2f96', reported=[]),
    'arthur': dict(name='Arthur_0x wallet', day=None, addr='0xe47e8cd58c8e95f765e642d7dcb898f622cefa83', reported=[]),
    'revest': dict(name='Revest Finance', day=None, addr='0xef967ece5322c0d7d26dab41778acb55ce5bd58b', reported=[])}


def days(key):
    d0 = dt.date.fromisoformat(CASES[key]['day'])
    return [(d0 + dt.timedelta(days=i)).isoformat() for i in range(9)]


def parts(L, trail, addr):
    """Theft records of the 'all parts' query and the trail that starts at the first of them."""
    v = int(np.flatnonzero(L.addr == addr.encode())[0])
    inn = np.flatnonzero((L.dst == v) & L.traversable & (L.amt >= 1.0))
    S = [int(inn[0])]
    for _ in range(5):                                                # the trail depends on its first record: repeat until stable
        gt = {e for _, e in trail(L, S[0])}
        got, back = {}, []
        for e in sorted(gt | set(map(int, inn))):
            a, b, x = int(L.src[e]), int(L.dst[e]), float(L.amt[e])
            if b == v and x >= 1.0 and x <= got.get(a, 0.0):
                back.append(e); got[a] -= x
            elif e in gt:
                got[b] = got.get(b, 0.0) + x
        new = [int(e) for e in inn if int(e) not in back and L.t[e] <= L.t[S[0]] + 7 * 86400]
        if new == S:
            break
        S = new
    return S, gt


def run(key):
    import baselines, common as C, trg, vr, exp_real as XR, real_lean as RL
    from exp_real_thefts import case_seed, describe
    from exp_real_vr import haircut_cut
    C.RANKERS.update(RL.RANKERS)
    if CASES[key]['day'] and not os.path.exists(f'{RL.FLAT}/meta.json'):
        RL.build_flat(days(key))
    c = CASES[key]; L = RL.plain(RL.load()); ctx = RL.Ctx(L, **C.TRG_CFG); ws = tuple(XR.sim_weights())
    s = case_seed(L, c['addr']); tr = XR.trail(L, s); gt = {e for _, e in tr}
    outs = [e for e in gt if L.terminal_type[e]]; eth_out = float(sum(L.amt[e] for e in outs))
    rep = {int(v) for a in c['reported'] for v in np.flatnonzero(L.addr == a.encode())}
    on_acc = lambda E: {int(L.src[e]) for e in E} | {int(L.dst[e]) for e in E}
    r = dict(c, key=key, M=int(L.M), N=int(L.N), seed=describe(L, s), trail=[dict(hop=h, **describe(L, e)) for h, e in tr],
             trail_n=len(gt), trail_outs=len(outs), trail_eth_out=eth_out, reported_seen=len(rep), reported_trail=len(rep & on_acc(gt)),
             window_records=baselines._n_processed(ctx, *baselines._window(ctx, s)), methods={})
    P = trg.trg_search(ctx, s, w=ws); Pw = trg.trg_search(ctx, s, w=ws, **XR.WIDE)
    nb, nbw = C.union_size(P, s), C.union_size(Pw, s); r['nb'], r['nb_wide'] = nb, nbw
    un = lambda P: set().union(*[set(p.eids) for p in P]) if P else set()
    one = 1.0 / float(L.amt[s])                                        # the trail's 1 ETH as a share of the stolen value
    def full():
        A = vr.attribute(ctx, s, eps=one); return vr.evidence(A, tau=one), vr.rank_cashouts(ctx, P, A), A.reads
    def beta(n=None):
        A = vr.attribute(ctx, s); return vr.evidence(A, n=n), vr.rank_cashouts(ctx, P, A), A.reads
    n0 = ctx.scanned; trg.trg_search(ctx, s, w=ws); trg_reads = ctx.scanned - n0
    runs = {'TRG-L': lambda: (un(trg.trg_search(ctx, s, w=ws)), trg.rank_terminals(ctx, P, 1.0), trg_reads),
            'BETA': beta, 'BETA (same n)': lambda: beta(nb), 'Haircut': lambda: RL.haircut(ctx, s, nb), 'TTR': lambda: baselines.ttr(ctx, s, nb),
            'TRG-L (wide)': lambda: (un(Pw), trg.rank_terminals(ctx, Pw, 1.0), -1), 'BETA (wide)': lambda: beta(nbw),
            'Haircut (wide)': lambda: RL.haircut(ctx, s, nbw), 'TTR (wide)': lambda: baselines.ttr(ctx, s, nbw),
            'BETA (1 ETH)': full, 'Haircut (1 ETH)': lambda: haircut_cut(ctx, s, one)}
    for m, f in runs.items():
        t = time.perf_counter(); E, terms, reads = f(); ms = (time.perf_counter() - t) * 1e3
        E = set(E) - {s}; on = E & gt
        r['methods'][m] = dict(n=len(E), on_trail=len(on), prec=len(on) / max(len(E), 1), rec=len(on) / max(len(gt), 1), reads=int(reads), ms=ms,
                               out_rec=float(sum(L.amt[e] for e in outs if e in E)) / max(eth_out, 1e-9), outs_found=sum(e in E for e in outs),
                               top_out=bool(terms) and terms[0] in gt, reported=len(rep & on_acc(E)), top=[describe(L, e) for e in terms[:3]])
    S, gt2 = parts(L, XR.trail, c['addr']); V = float(L.amt[S].sum()); one2 = 1.0 / V
    outs2 = [e for e in gt2 if L.terminal_type[e]]; eth2 = float(sum(L.amt[e] for e in outs2))
    def cut(T):
        return {e for e, x in T.val.items() if x >= one2 * float(ctx.usd[S].sum() if hasattr(ctx.usd, 'sum') else sum(ctx.usd[e] for e in S))}
    inf = 1 << 60
    t = time.perf_counter(); A2 = vr.attribute(ctx, S, eps=one2); E2 = vr.evidence(A2, tau=one2); ms = (time.perf_counter() - t) * 1e3
    hc = vr.trace(ctx, S, 'haircut', eps=0.0, r_max=inf, m_max=inf)     # haircut taint without VR's limits
    h1 = vr.trace(ctx, s, 'haircut', eps=0.0, r_max=inf, m_max=inf)     # one record: must rank as the haircut baseline does
    top = {e for e, _ in sorted(h1.val.items(), key=lambda z: -z[1])[:nb]}
    r['haircut_same'] = len(top & (set(RL.haircut(ctx, s, nb)[0]) - {s})) / max(len(top), 1)
    r['parts'] = dict(n=len(S), eth=V, trail_n=len(gt2), trail_outs=len(outs2), trail_eth_out=eth2, reported_trail=len(rep & on_acc(gt2)), methods={})
    for m, E, reads in (('BETA', E2, A2.reads), ('Haircut', cut(hc), hc.reads)):
        on = E & gt2
        r['parts']['methods'][m] = dict(n=len(E), on_trail=len(on), prec=len(on) / max(len(E), 1), rec=len(on) / max(len(gt2), 1), reads=int(reads), ms=ms if m == 'BETA' else None,
                                        out_rec=float(sum(L.amt[e] for e in outs2 if e in E)) / max(eth2, 1e-9), outs_found=sum(e in E for e in outs2), reported=len(rep & on_acc(E)))
    r['parts']['unresolved'] = A2.unresolved / A2.V; r['parts']['opened'] = len(A2.opened)
    A = vr.attribute(ctx, s, eps=one); r['unresolved'] = A.unresolved / A.V; r['vr_opened'] = len(A.opened)
    print(f"\n{c['name']}: seed {r['seed']['utc']} {r['seed']['eth']:.1f} ETH from {r['seed']['src']}, trail {len(gt)} records, {len(outs)} cash-outs, {eth_out:.1f} ETH; "
          f"reported addresses seen {len(rep)}, on trail {r['reported_trail']}", flush=True)
    for m, x in r['methods'].items():
        print(f"  {m:16s} n={x['n']:4d} on={x['on_trail']:4d} P={x['prec']:.2f} R={x['rec']:.3f} out={x['out_rec']:.3f} outs={x['outs_found']:3d} rep={x['reported']} top={x['top_out']} reads={x['reads']} ms={x['ms']:.1f}", flush=True)
    p = r['parts']
    print(f"  all parts: {p['n']} records, {p['eth']:.0f} ETH; trail {p['trail_n']}, {p['trail_outs']} cash-outs, {p['trail_eth_out']:.0f} ETH; unresolved {p['unresolved']:.3f}; haircut same {r['haircut_same']:.2f}")
    for m, x in p['methods'].items():
        print(f"    {m:10s} n={x['n']} on={x['on_trail']} P={x['prec']:.3f} R={x['rec']:.3f} out={x['out_rec']:.3f} outs={x['outs_found']} rep={x['reported']} reads={x['reads']} ms={x['ms']}", flush=True)
    C.dump_atomic(r, f'{C.RES}/real_case_{key}.pkl')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        os.environ.setdefault('BETA_OUT', os.path.join(_ROOT, 'results'))
        if CASES[sys.argv[2]]['day']:                              # the others lie in the window of exp_real.py
            os.environ['BETA_CACHE'] = os.path.join(BASE, 'cases', sys.argv[2])
        if sys.argv[1] == 'fetch':
            import real_data as RD
            RD.fetch_all(days(sys.argv[2]))
        else:
            run(sys.argv[2])
    else:
        for k in CASES:
            for step in ('fetch', 'run') if CASES[k]['day'] else ('run',):
                subprocess.run([sys.executable, os.path.abspath(__file__), step, k], check=True)

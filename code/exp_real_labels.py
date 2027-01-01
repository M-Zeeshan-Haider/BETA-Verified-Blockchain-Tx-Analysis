"""R8: tracing against labels that others made.  Etherscan's analysts label addresses of large thefts ("Bybit Exploiter 12").  These labels
are independent of our trail rule and of every method, and no tracer reads them.
Usage: python exp_real_labels.py fetch|run KEY

Cases, fixed before any of them was downloaded: every theft with at least four labelled addresses on Ethereum in the two public label
snapshots (brianleect/etherscan-labels, 2 Oct 2023, and dawsbot/eth-labels, branch v1, commit d9b21ae).  The window is the nine days that start on the day on
which, by public reports, the thief first holds stolen value on Ethereum.  A case without 100 ETH at the labelled addresses in its window is reported but not scored."""
CASES = {
    'bzx': dict(name='bZx', day='2021-11-05', label='bZx PrivKey Exploiter'),
    'wazirx': dict(name='WazirX', day='2024-07-18', label='WazirX Exploiter'),
    'bingx': dict(name='BingX', day='2024-09-19', label='BingX Exploiter'),
    'unibtc': dict(name='uniBTC', day='2024-09-26', label='uniBTC Exploiter'),
    'radiant': dict(name='Radiant Capital', day='2024-10-24', label='Radiant Capital Exploiter'),
    'bybit': dict(name='Bybit', day='2025-02-21', label='Bybit Exploiter'),
    'zkswap': dict(name='ZKSwap', day='2025-07-09', label='ZKSwap Exploiter'),
    'truebit': dict(name='Truebit', day='2026-01-08', label='Truebit Exploiter')}
import datetime as dt, os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get('BETA_CACHE', os.path.join(_ROOT, 'cache'))


def days(key):
    d0 = dt.date.fromisoformat(CASES[key]['day'])
    return [(d0 + dt.timedelta(days=i)).isoformat() for i in range(9)]


def truth(L, key):
    """Ledger ids of the labelled addresses of a theft (data/thief_labels.csv) that occur in the window."""
    import csv
    import numpy as np
    a = sorted({r['address'] for r in csv.DictReader(open(os.path.join(_ROOT, 'data', 'thief_labels.csv'), encoding='utf-8')) if r['theft'] == CASES[key]['label']})
    sid = {x: np.flatnonzero(L.addr == x.encode()) for x in a}
    return a, {x: int(v[0]) for x, v in sid.items() if len(v)}


def run(key):
    """Query: the labelled address with the largest ETH inflow from outside the labelled set; all its theft records ('all parts'), and for the methods
    that take one record the largest of them.  Truth: the other labelled addresses that receive at least 1 ETH within seven days after the first theft
    record.  Every method returns accounts; BETA's number of accounts is the budget of the others."""
    import time
    import numpy as np
    import baselines, common as C, trg, vr, exp_real as XR, real_lean as RL
    from exp_real_cases import parts
    from exp_real_thefts import describe
    from ledger import ACCOUNT, DAY
    C.RANKERS.update(RL.RANKERS)
    if not os.path.exists(f'{RL.FLAT}/meta.json'):
        RL.build_flat(days(key))
    L = RL.plain(RL.load()); ws = tuple(XR.sim_weights())
    listed, lab = truth(L, key); T = np.array(sorted(lab.values()), np.int64)
    r = dict(CASES[key], key=key, M=int(L.M), N=int(L.N), listed=len(listed), seen=len(T), scored=False)
    to = np.flatnonzero(np.isin(L.dst, T) & ~np.isin(L.src, T) & L.traversable)
    inflow = {int(v): float(L.amt[to[L.dst[to] == v]].sum()) for v in T}
    r['eth_at_labels'] = sum(inflow.values())
    if r['eth_at_labels'] < 100:
        print(CASES[key]['name'], 'not scored:', len(listed), 'listed,', len(T), 'seen,', round(r['eth_at_labels'], 1), 'ETH', flush=True)
        return C.dump_atomic(r, f'{C.RES}/real_labels_{key}.pkl')
    hub = max(inflow, key=inflow.get); addr = L.addr[hub].decode()
    L.kind = np.array(L.kind); r['hub_kind'] = int(L.kind[hub]); L.kind[hub] = ACCOUNT      # a wallet with code can look like a contract; the query says it is the thief's
    ctx = RL.Ctx(L, **C.TRG_CFG)
    S, gt = parts(L, XR.trail, addr); s = max(S, key=lambda e: L.amt[e]); V = float(L.amt[S].sum())
    rec = np.flatnonzero(np.isin(L.dst, T) & L.traversable & (L.amt >= 1) & (L.t > L.t[S[0]]) & (L.t <= L.t[S[0]] + 7 * DAY))
    goal = {int(v) for v in L.dst[rec]} - {hub}
    accs = lambda E: {int(L.dst[e]) for e in E if L.kind[L.dst[e]] == ACCOUNT} - {hub}
    reach = accs(gt)
    r.update(scored=True, hub=addr, seed=describe(L, s), first=describe(L, S[0]), n_parts=len(S), eth=V, goal=len(goal), reach=len(goal & reach), trail_accounts=len(reach),
             trail_n=len(gt), goal_kinds=sorted(int(L.kind[v]) for v in goal), methods={})

    def add(name, query, E, reads=-1, ms=float('nan'), budget=None):
        A = accs(E)
        r['methods'][name] = dict(query=query, accounts=len(A), records=len(set(E)), found=len(A & goal), labelled=len(A & goal) / max(len(A), 1), hits=sorted(A & goal), reads=int(reads), ms=ms, budget=budget)

    def by_value(val, k):
        """Records by attributed value, until they name k accounts."""
        out, got = [], set()
        for e, x in sorted(val.items(), key=lambda z: (-z[1], z[0])):
            d = int(L.dst[e])
            if L.kind[d] == ACCOUNT and d != hub and d not in got:
                if len(got) == k:
                    break
                got.add(d)
            out.append(e)
        return out

    def grow(f, k):
        """Largest output of a ranker f(n) that names at most k accounts."""
        lo, hi = 0, max(k, 1)
        while len(accs(f(hi))) <= k and hi < 1 << 16:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (m, hi) if len(accs(f(m))) <= k else (lo, m)
        return f(lo) if lo else []
    inf = 1 << 60; usd = lambda Q: float(sum(ctx.usd[e] for e in Q)); tic = time.perf_counter
    P = trg.trg_search(ctx, s, w=ws); Pw = trg.trg_search(ctx, s, w=ws, **XR.WIDE)
    un = lambda P: set().union(*[set(p.eids) for p in P]) - {s} if P else set()
    for q, Q in (('all', S), ('one', [s])):
        v = float(L.amt[Q].sum()); one = 1.0 / v
        t = tic(); A = vr.attribute(ctx, Q if len(Q) > 1 else s, eps=one); E = vr.evidence(A, tau=one); ms = (tic() - t) * 1e3
        add('BETA (1 ETH)', q, E, A.reads, ms); k = len(accs(E)); r[f'unresolved_{q}'] = A.unresolved / A.V; r[f'opened_{q}'] = len(A.opened)
        r['methods'][f'BETA (1 ETH) {q}'] = r['methods'].pop('BETA (1 ETH)')
        A3 = vr.attribute(ctx, Q if len(Q) > 1 else s); add(f'BETA (3%) {q}', q, vr.evidence(A3), A3.reads)
        t = tic(); h = vr.trace(ctx, Q if len(Q) > 1 else s, 'haircut', eps=0.0, r_max=inf, m_max=inf); ms = (tic() - t) * 1e3
        add(f'Haircut {q}', q, by_value(h.val, k), h.reads, ms, k)
        add(f'Haircut (1 ETH) {q}', q, {e for e, x in h.val.items() if x >= one * usd(Q)}, h.reads)
        for m in (25, 50, 100, 200):                                   # the first m accounts of the two value rankings
            add(f'BETA top {m} {q}', q, by_value(A.val, m)); add(f'Haircut top {m} {q}', q, by_value(h.val, m))
        if q == 'one':
            add('TTR one', q, grow(lambda n: baselines.ttr(ctx, s, n)[0], k), budget=k)
            add('TRG one', q, un(P)); add('TRG (wide) one', q, un(Pw))
    add('Trail', 'all', gt)
    C.dump_atomic(r, f'{C.RES}/real_labels_{key}.pkl')
    print(f"\n{r['name']}: {len(listed)} listed, {len(T)} seen, {len(goal)} to find, {r['reach']} on the trail of {len(reach)} accounts; hub {addr}, {len(S)} parts, {V:.0f} ETH, "
          f"first {r['first']['utc']}, largest {r['seed']['eth']:.0f} ETH; kinds {r['goal_kinds']}; unresolved {r['unresolved_all']:.3f} / {r['unresolved_one']:.3f}", flush=True)
    for m, x in r['methods'].items():
        print(f"  {m:22s} found {x['found']:3d}  accounts {x['accounts']:5d}  records {x['records']:5d}  labelled {x['labelled']:.3f}  reads {x['reads']}  ms {x['ms']:.1f}", flush=True)


if __name__ == '__main__':
    key = sys.argv[2]
    os.environ['BETA_CACHE'] = os.path.join(BASE, 'cases', key)
    os.environ.setdefault('BETA_OUT', os.path.join(_ROOT, 'results'))
    os.environ.setdefault('BETA_LABELS', os.path.join(_ROOT, 'data', 'eth_labels_2026.csv'))
    if sys.argv[1] == 'fetch':
        import real_data as RD
        RD.fetch_all(days(key))
    else:
        run(key)

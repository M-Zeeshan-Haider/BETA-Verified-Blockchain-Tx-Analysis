"""R2: three documented thefts of the real window, traced on the unmodified Ethereum ledger (Section VI-I).
Usage: python exp_real_thefts.py

Each case starts from the thief's address as published by at least two independent reports.  One rule fixes the query for
all cases: the seed is the largest ETH inflow of that address in the window (for Ronin the theft itself; in the other two
cases the stolen tokens and NFTs are invisible in an ETH ledger, and the seed is the swap that turns them into ETH).
The reference trail follows exp_real.trail (every transfer of at least 1 ETH that an address sends after it first received
stolen funds, for seven days).  TRG uses the weights learned on SynLedger; rankers return as many records as TRG.
The Ronin rows repeat 'exp_real.py ronin' and must agree with it.  The script also stores the distributions of the real
window that Fig. S1 compares with SynLedger."""
import pickle, time
import numpy as np
import baselines, common as C, trg, exp_real as XR, real_lean as RL
from ledger import ACCOUNT

CASES = [dict(key='ronin', name='Ronin bridge', addr='0x098b716b8aaf21512996dc57eb0615e2383e2f96'),
         dict(key='arthur', name='Arthur_0x wallet', addr='0xe47e8cd58c8e95f765e642d7dcb898f622cefa83'),
         dict(key='revest', name='Revest Finance', addr='0xef967ece5322c0d7d26dab41778acb55ce5bd58b')]
C.RANKERS.update(RL.RANKERS)


def describe(L, e):
    a = lambda v: L.addr[v].decode() if v < L.n_real else None
    s, d = int(L.src[e]), int(L.dst[e])
    return dict(eid=int(e), t=float(L.t[e]), utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime(L.T0 + L.t[e])), src=a(s), dst=a(d),
                src_name=L.names.get(s, ''), dst_name=L.names.get(d, ''), dst_kind=int(L.kind[d]), eth=float(L.amt[e]),
                typ=int(L.typ[e]), block=int(L.block[e]))


def case_seed(L, addr):
    v = np.flatnonzero(L.addr == addr.encode())
    e = np.flatnonzero((L.dst == int(v[0])) & L.traversable)
    return int(e[np.argmax(L.amt[e])])


def main():
    t0 = time.time()
    L = RL.plain(RL.load())
    ctx = RL.Ctx(L, **C.TRG_CFG)
    ws, wr = XR.sim_weights(), XR.real_weights()
    R = dict(w_sim=ws.tolist(), w_real=wr.tolist(), cases={})
    deg, n = np.unique(L.outdeg[L.kind == ACCOUNT], return_counts=True)
    edges = np.linspace(-6, 9, 61)
    R['char'] = dict(outdeg=deg.tolist(), outdeg_n=n.tolist(), usd_edges=edges.tolist(),
                     usd_n=np.histogram(np.log10(L.usd[L.usd > 0]), edges)[0].tolist(), delay_h=[])
    for case in CASES:
        s = case_seed(L, case['addr'])
        tr = XR.trail(L, s)
        gt = {e for _, e in tr}
        outs = [e for e in gt if L.terminal_type[e]]
        eth_out = float(sum(L.amt[e] for e in outs))
        lo, hi = baselines._window(ctx, s)
        r = dict(case, seed=describe(L, s), trail=[dict(hop=h, **describe(L, e)) for h, e in tr], trail_n=len(gt),
                 trail_outs=len(outs), trail_eth_out=eth_out, window_records=baselines._n_processed(ctx, lo, hi), methods={})
        inn = np.flatnonzero((L.dst == L.dst[s]) & L.traversable)
        r['inflow_eth'], r['inflow_n'] = float(L.amt[inn].sum()), len(inn)
        r['hop1_eth'] = float(sum(L.amt[e] for h, e in tr if h == 1))
        R['char']['delay_h'] += (np.diff(L.t[sorted(gt | {s})]) / 3600).tolist()
        nb = C.union_size(trg.trg_search(ctx, s, w=tuple(ws)), s)
        nbw = C.union_size(trg.trg_search(ctx, s, w=tuple(ws), **XR.WIDE), s)
        r['nb'], r['nb_wide'] = nb, nbw
        rng = np.random.default_rng(0)
        runs = [(m, m, ws, {}, nb) for m in XR.METHODS]
        runs += [('TRG-L (real)', 'TRG-L', wr, {}, nb), ('TRG-L (no dedup)', 'TRG-L', ws, dict(dedup=False), nb),
                 ('TRG-L (wide)', 'TRG-L', ws, XR.WIDE, nbw)] + [(f'{m} (wide)', m, ws, {}, nbw) for m in ['Haircut', 'TTR', 'APPR']]
        for m, name, w, kw, n in runs:
            E, terms, scanned, ms, chains = XR._ronin_query(ctx, s, name, w, rng, n, **kw)
            on = E & gt
            r['methods'][m] = dict(n=len(E), on_trail=len(on), prec=len(on) / max(len(E), 1), rec=len(on) / max(len(gt), 1),
                                   out_rec=float(sum(L.amt[e] for e in outs if e in E)) / max(eth_out, 1e-9),
                                   outs_found=sum(1 for e in outs if e in E), top_out=bool(terms) and terms[0] in gt,
                                   top3_out=sum(1 for e in terms[:3] if e in gt), terms=[describe(L, e) for e in terms[:10]],
                                   scanned=scanned, time_ms=ms, chains=chains, edges=sorted(int(e) for e in E))
        R['cases'][case['key']] = r
        print(f"\n{case['name']}: seed {r['seed']['utc']} {r['seed']['eth']:.1f} ETH, trail {len(gt)} records, {len(outs)} cash-outs, "
              f"{eth_out:.1f} ETH, window {r['window_records']:,} records", flush=True)
        for m, x in r['methods'].items():
            print(f"  {m:18s} n={x['n']:4d} on trail={x['on_trail']:3d} cash-out value={x['out_rec']:.3f} outs={x['outs_found']:3d} "
                  f"top={x['top_out']} top3={x['top3_out']} read={x['scanned']:8d} ms={x['time_ms']:9.1f}", flush=True)
    R0 = pickle.load(open(f'{C.RES}/real_ronin.pkl', 'rb'))
    same = all(R0['methods'][m]['edges'] == R['cases']['ronin']['methods'][m]['edges'] for m in R0['methods'] if m != 'Random walk')
    print('Ronin rows equal to real_ronin.pkl:', same, f'| {time.time() - t0:.0f} s', flush=True)
    R['ronin_same'] = bool(same); R['runtime_s'] = time.time() - t0
    C.dump_atomic(R, f'{C.RES}/real_thefts.pkl')


if __name__ == '__main__':
    main()

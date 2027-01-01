"""The real Ethereum window of real_data.py in little memory (Section VI-I, experiments R2 to R5).

real_data.build_real and trg.Ctx keep the window in Python lists and need about 9 GB per job.  This module stores the
same ledger once as flat arrays, which every job maps from disk, and gives trg.Ctx's interface on typed arrays (a
memoryview returns Python numbers, as a list does), so a job needs about 1 GB.  The segments of the value-band index
are computed when an account is first visited.

haircut and fifo give the same scores as the full passes of baselines.py, but they are event-driven: they read only the
records of accounts that hold taint, and they replay an account's own records when it first receives taint
(Ctx.touched counts the records they read; prior balances are taken as given).

  python real_lean.py flat    build the flat arrays (after real_data.py)
  python real_lean.py check   repeat R1 run 0 and R2 with this module and compare every number with results/real_*.pkl
"""
import bisect, heapq, json, os, sys, time
from collections import deque
import numpy as np
import baselines, trg, real_data as RD
from ledger import (Ledger, TRANSFER, BRIDGE, DEPOSIT, CALL, WITHDRAW, ACCOUNT, EXCHANGE, BRIDGE_N, CONTRACT, DAY)

FLAT = os.path.join(RD.RCACHE, 'flat')
ARRAYS = ['src', 'dst', 'typ', 'amt', 't', 'status', 'block', 'kind', 'ofac', 'prior0', 'addr']


# ------------------------------------------------------------------------------------------------- flat ledger
def build_flat(days=RD.REAL_DAYS):
    """Flat arrays of real_data.build_real's ledger: same node ids, same record order, one day in memory at a time."""
    pa, pc, pq = RD.pa, RD.pc, RD.pq
    os.makedirs(FLAT, exist_ok=True)
    t0 = time.time()
    side = lambda d, c: pc.fill_null(pq.read_table(RD.fetch_day(d), columns=[c])[c], '0x0')
    # ids in order of first appearance: all senders, then all recipients (the unique values of a concatenation are the
    # unique values of the concatenated per-day unique values)
    addr = pc.unique(pa.concat_arrays([pc.unique(side(d, c)) for c in ('src', 'dst') for d in days]))
    N = len(addr)
    con = pa.concat_arrays([pq.read_table(f'{RD.RCACHE}/contracts_{d}.parquet')['address'].combine_chunks() for d in days]
                           + [pq.read_table(f'{RD.RCACHE}/prior_contracts_{days[0]}_{RD.PRIOR_DAYS}.parquet')['address'].combine_chunks()])
    kind = np.full(N, ACCOUNT, np.int8)
    kind[pc.is_in(addr, value_set=pc.unique(con)).to_numpy(zero_copy_only=False)] = CONTRACT
    del con
    names, ofac = {}, np.zeros(N, np.int8)
    lab = RD.load_labels(); lab_a = list(lab)
    pos = pc.index_in(pa.array(lab_a, pa.string()), value_set=addr).fill_null(-1).to_numpy(zero_copy_only=False)
    for a, i in zip(lab_a, pos.tolist()):
        if i < 0:
            continue
        ks = lab[a]['kinds'].split(';')
        names[i] = lab[a]['name']
        if 'exchange' in ks:
            kind[i] = EXCHANGE
        elif 'mixer' in ks or 'bridge' in ks:
            kind[i] = BRIDGE_N
        if 'ofac' in ks:
            ofac[i] = 1
    ids = {c: np.concatenate([pc.index_in(side(d, c), value_set=addr).to_numpy().astype(np.int32) for d in days])
           for c in ('src', 'dst')}
    rest = pa.concat_tables([pq.read_table(RD.fetch_day(d), columns=['eth', 'ts', 'status', 'block']) for d in days])
    ks, kd = kind[ids['src']], kind[ids['dst']]
    typ = np.full(len(ks), TRANSFER, np.int8)
    typ[(kd == EXCHANGE) & (ks != EXCHANGE)] = DEPOSIT
    typ[(ks == EXCHANGE) & (kd != EXCHANGE)] = WITHDRAW
    typ[kd == BRIDGE_N] = BRIDGE
    T0 = int(RD.dt.datetime.fromisoformat(days[0]).replace(tzinfo=RD.dt.timezone.utc).timestamp())
    pr = pq.read_table(f'{RD.RCACHE}/prior_{days[0]}_{RD.PRIOR_DAYS}.parquet')
    idx = pc.index_in(pr['address'].combine_chunks(), value_set=addr).fill_null(-1).to_numpy(zero_copy_only=False)
    ok = idx >= 0
    prior0 = np.zeros(N)
    np.add.at(prior0, idx[ok].astype(np.int64), pr['eth'].to_numpy()[ok] * RD.PRICE)
    out = dict(src=ids['src'], dst=ids['dst'], typ=typ, amt=np.maximum(rest['eth'].to_numpy(), 0),
               t=(rest['ts'].to_numpy() - T0).astype(np.float64), status=rest['status'].to_numpy().astype(np.int8),
               block=rest['block'].to_numpy().astype(np.int32), kind=kind, ofac=ofac, prior0=prior0,
               addr=np.asarray(addr.to_pylist(), dtype='S42'))
    for k in ARRAYS:
        np.save(f'{FLAT}/{k}.tmp.npy', out[k]); os.replace(f'{FLAT}/{k}.tmp.npy', f'{FLAT}/{k}.npy')
    json.dump(dict(names={str(i): n for i, n in sorted(names.items())}, T0=T0, days=list(days)),
              open(f'{FLAT}/meta.json', 'w', encoding='utf-8'), indent=0)
    print(f'flat ledger: {len(typ):,} records, {N:,} addresses, {time.time() - t0:.0f} s', flush=True)


def load():
    """The real window without its indexes, mapped from disk (attributes as in real_data.build_real)."""
    if not os.path.exists(f'{FLAT}/meta.json'):
        build_flat()
    B = Ledger()
    for k in ARRAYS:
        setattr(B, k, np.load(f'{FLAT}/{k}.npy', mmap_mode='r'))
    m = json.load(open(f'{FLAT}/meta.json', encoding='utf-8'))
    B.names = {int(i): n for i, n in m['names'].items()}
    B.days, B.T0 = m['days'], m['T0']
    B.M, B.N = len(B.src), len(B.kind)
    B.T = float(B.t.max()) + 1.0
    B.n_static = B.n_real = B.N
    B.incidents = []
    return B


# ------------------------------------------------------------------------------------------------- indexes
class Bands:
    """L.bseg of ledger.build_band_index, computed per account on first use: get(v) lists (band, start, end), highest
    band first."""

    def __init__(self, ptr, band):
        self.ptr, self.band, self.seen = ptr, band, {}

    def get(self, v):
        s = self.seen.get(v)
        if s is None:
            a, b = int(self.ptr[v]), int(self.ptr[v + 1])
            if a == b:
                s = ()
            else:
                x = self.band[a:b]
                st = [a] + (np.flatnonzero(x[1:] != x[:-1]) + a + 1).tolist()
                s = [(int(self.band[i]), i, j) for i, j in zip(st, st[1:] + [b])]
            self.seen[v] = s
        return s


def _by_node(node, eids, N):
    """Records `eids` (in execution order) grouped by node[e]: (pointer array, grouped records)."""
    k = node[eids]
    ptr = np.zeros(N + 1, np.int64)
    np.cumsum(np.bincount(k, minlength=N), out=ptr[1:])
    return ptr, eids[np.argsort(k, kind='stable')]


def index(L, drop=None):
    """The indexes of ledger.build_index that the search and the baselines read, and an in-record index.  Records of the
    mask `drop` are left out of every index (missing records)."""
    L.traversable = (L.status == 1) & (L.typ != CALL) & (L.amt > 0)
    if drop is not None:
        L.traversable &= ~drop
    L.decoded = np.ones(L.M, np.int8)
    L.terminal_type = (L.typ == DEPOSIT) | (L.typ == BRIDGE)
    L.outdeg = np.bincount(L.src, minlength=L.N)
    tr = np.flatnonzero(L.traversable).astype(np.int32)
    L.tout_ptr, L.tout_eids = _by_node(L.src, tr, L.N)
    L.tin_ptr, L.tin_eids = _by_node(L.dst, tr, L.N)
    band = np.floor(np.log2(np.maximum(L.usd[tr], 1e-12))).astype(np.int64)
    o = np.argsort((L.src[tr].astype(np.int64) << 12) + (2048 - band), kind='stable')
    L.b_eids = tr[o]
    L.bseg = Bands(L.tout_ptr, band[o].astype(np.int16))
    return L


def plain(B):
    """The unmodified real ledger with its indexes (R2)."""
    B.a_in = B.a_out = np.zeros(B.M, np.int8)
    B.usd = B.amt * RD.PRICE
    B.inc = np.full(B.M, -1, np.int32)
    B.lowrisk = np.zeros(B.N, np.int8)
    B.real = np.ones(B.M, bool)
    return index(B)


def merge(B, ev, node_kind, label, lowrisk, sybil, lowrisk_real, incidents):
    """real_data._merge on the flat arrays: a real record precedes an injected record of the same second, and injected
    records of the same second keep their order."""
    t_inj = np.asarray(ev['t'], np.float64)
    n_new = len(t_inj)
    o = np.argsort(t_inj, kind='stable')
    at = np.searchsorted(B.t, t_inj[o], side='right') + np.arange(n_new)        # places of the injected records
    where = np.empty(n_new, np.int64); where[o] = at
    M = B.M + n_new
    real = np.ones(M, bool); real[at] = False

    def cat(a, b, dtp):
        x = np.empty(M, dtp); x[real] = a; x[at] = np.asarray(b)[o]
        return x
    L = Ledger()
    L.M, L.N = M, B.N + len(node_kind)
    L.src, L.dst = cat(B.src, ev['src'], np.int32), cat(B.dst, ev['dst'], np.int32)
    L.typ, L.status = cat(B.typ, ev['typ'], np.int8), cat(B.status, ev['status'], np.int8)
    L.a_in = cat(0, np.where(np.asarray(ev['typ']) == CALL, -1, 0), np.int8); L.a_out = L.a_in
    L.amt = cat(B.amt, np.maximum(ev['amt'], 0), np.float64)
    L.t = cat(B.t, t_inj, np.float64)
    L.inc = cat(-1, ev['inc'], np.int32)
    L.block = cat(B.block, B.block[np.clip(np.searchsorted(B.t, t_inj, side='right') - 1, 0, B.M - 1)], np.int32)
    L.usd = np.where(L.a_in >= 0, L.amt * RD.PRICE, 0.0)
    L.real = real
    ext = lambda a, b, dtp: np.r_[np.asarray(a), np.asarray(b, dtp)].astype(dtp)
    zero = np.zeros(B.N, np.int8)
    L.kind = ext(B.kind, node_kind, np.int8)
    L.label, L.sybil = ext(zero, label, np.int8), ext(zero, sybil, np.int8)
    L.lowrisk = ext(zero, lowrisk, np.int8); L.lowrisk[list(lowrisk_real)] = 1
    L.prior0 = np.r_[B.prior0, np.zeros(len(node_kind))]
    L.n_static = L.n_real = B.N
    L.T0, L.T, L.addr, L.names, L.ofac, L.days = B.T0, B.T, B.addr, B.names, B.ofac, B.days
    gt = {}
    for e in np.flatnonzero(L.inc >= 0).tolist():
        gt.setdefault(int(L.inc[e]), set()).add(e)
    for i in incidents:
        i['seed_eid'] = int(where[i['seed_eid']])
        for k in ('terms', 'mimic_eids'):
            i[k] = [int(where[e]) for e in i[k]]
        i['mimic_term'] = None if i['mimic_term'] is None else int(where[i['mimic_term']])
        i['gt'] = gt[i['id']]
        i['t_seed'] = float(L.t[i['seed_eid']])
        i['primary'] = int(max(i['terms'], key=lambda e: L.usd[e]))
        i['final'] = int(max(i['terms']))
        i['term_usd'] = {int(e): float(L.usd[e]) for e in i['terms']}
    L.incidents = incidents
    return index(L)


class _Const:
    """A constant sequence (detector risk 0 and one embedding for all accounts: no detector is trained on real data)."""

    def __init__(self, x): self.x = x

    def __getitem__(self, v): return self.x


class Ctx(trg.Ctx):
    """trg.Ctx over the flat arrays, with risk 0 and constant embeddings as in exp_real.real_ctx."""

    def __init__(self, L, eta=DAY, window=7 * DAY, scan='material', delta=0.01, kappa=1.0, rho0=0.25, rho_max=20.0):
        mv = memoryview
        self.L = L
        self.src, self.dst, self.typ, self.usd, self.t = mv(L.src), mv(L.dst), mv(L.typ), mv(L.usd), mv(L.t)
        self.a_in, self.a_out = mv(L.a_in), mv(L.a_out)
        self.dec = _Const(1)
        self.trav, self.term, self.kind = mv(L.traversable), mv(L.terminal_type), mv(L.kind)
        self.tout_ptr, self.tout_eids, self.tout_ord = mv(L.tout_ptr), mv(L.tout_eids), L.tout_eids    # ord = record id
        self.tin_ptr, self.tin_eids = mv(L.tin_ptr), mv(L.tin_eids)
        self.spec = mv(1.0 / np.log2(2 + L.outdeg))
        self.risk = _Const(0.0)
        self.emb = _Const(np.ones(1) / (np.linalg.norm(np.ones(1)) + 1e-9))
        self.eta, self.window, self.scan, self.delta, self.kappa = eta, window, scan, delta, kappa
        self.rho0, self.rho_max = rho0, rho_max
        self.scanned = self.touched = 0
        if scan == 'material':
            self.b_eids = self.b_ord = mv(L.b_eids); self.bseg = L.bseg


# ------------------------------------------------------------------------------------------------- taint, event-driven
def _enter(ctx, d, e, lo, b, clip):
    """Balance b of account d after its own records in [lo, e): returns (balance, next in-record, next out-record).
    Inflows after the last outflow stay pending (they are added when the account next pays)."""
    ie, oe, usd = ctx.tin_eids, ctx.tout_eids, ctx.usd
    iend, jend = ctx.tin_ptr[d + 1], ctx.tout_ptr[d + 1]
    i = i0 = bisect.bisect_left(ie, lo, ctx.tin_ptr[d], iend)
    j = j0 = bisect.bisect_left(oe, lo, ctx.tout_ptr[d], jend)
    while j < jend:
        y = oe[j]
        if y >= e:
            break
        while i < iend and ie[i] < y:
            b += usd[ie[i]]; i += 1
        b -= usd[y]
        if clip and b < 0.0:
            b = 0.0
        j += 1
    ctx.touched += i - i0 + j - j0
    return b, i, j


def haircut(ctx, seed, n_edges):
    """baselines.haircut, reading only the records of accounts that hold taint."""
    lo, hi = baselines._window(ctx, seed)
    pm = memoryview(baselines._prior(ctx, seed))
    dst, usd, kind = ctx.dst, ctx.usd, ctx.kind
    op, oe, ip, ie = ctx.tout_ptr, ctx.tout_eids, ctx.tin_ptr, ctx.tin_eids
    v0 = dst[seed]
    tb = {v0: usd[seed]}; bal = {v0: pm[v0] + usd[seed]}
    cin = {v0: bisect.bisect_right(ie, seed, ip[v0], ip[v0 + 1])}
    cout = {v0: bisect.bisect_right(oe, seed, op[v0], op[v0 + 1])}
    heap, out = [], []
    if cout[v0] < op[v0 + 1] and oe[cout[v0]] < hi:
        heap.append((oe[cout[v0]], v0))
    while heap:
        e, s = heap[0]
        j = cout[s] + 1; cout[s] = j
        if j < op[s + 1] and oe[j] < hi:
            heapq.heapreplace(heap, (oe[j], s))
        else:
            heapq.heappop(heap)
        b, i, iend = bal[s], cin[s], ip[s + 1]
        while i < iend and ie[i] < e:                                        # inflows since the last outflow
            b += usd[ie[i]]; i += 1
        ctx.touched += i - cin[s] + 1
        cin[s] = i
        u, d, tnt = usd[e], dst[e], tb[s]
        m = max(b, u)
        a = u * (min(1.0, tnt / m) if m > 1e-9 else 1.0)
        tb[s] = max(tnt - a, 0.0)
        bal[s] = max(b - u, 0.0)
        if a > 1e-6:
            out.append((a, e))
            if kind[d] == ACCOUNT:
                if d in tb:
                    tb[d] += a
                else:
                    tb[d] = a
                    bal[d], cin[d], j = _enter(ctx, d, e, lo, pm[d], True)
                    cout[d] = j
                    if j < op[d + 1] and oe[j] < hi:
                        heapq.heappush(heap, (oe[j], d))
    edges, terms = baselines._finish(out, ctx, n_edges)
    return edges, terms, baselines._n_processed(ctx, lo, hi)


def fifo(ctx, seed, n_edges):
    """baselines.fifo, reading only the records of accounts that hold taint."""
    lo, hi = baselines._window(ctx, seed)
    pm = memoryview(baselines._prior(ctx, seed))
    dst, usd, kind = ctx.dst, ctx.usd, ctx.kind
    op, oe, ip, ie = ctx.tout_ptr, ctx.tout_eids, ctx.tin_ptr, ctx.tin_eids
    v0 = dst[seed]
    Q = {v0: deque([[pm[v0], 0.0], [usd[seed], 1.0]])}
    cin = {v0: bisect.bisect_right(ie, seed, ip[v0], ip[v0 + 1])}
    cout = {v0: bisect.bisect_right(oe, seed, op[v0], op[v0 + 1])}
    part = {}                                                               # tainted value of a record into an account of Q
    heap, out = [], []
    if cout[v0] < op[v0 + 1] and oe[cout[v0]] < hi:
        heap.append((oe[cout[v0]], v0))
    while heap:
        e, s = heap[0]
        j = cout[s] + 1; cout[s] = j
        if j < op[s + 1] and oe[j] < hi:
            heapq.heapreplace(heap, (oe[j], s))
        else:
            heapq.heappop(heap)
        q, i, iend = Q[s], cin[s], ip[s + 1]
        while i < iend and ie[i] < e:                                        # lots that arrived since the last outflow
            x = ie[i]; i += 1
            q.append([usd[x], part.pop(x, 0.0) / usd[x]])
        ctx.touched += i - cin[s] + 1
        cin[s] = i
        u, d = usd[e], dst[e]
        tv, rem = 0.0, u
        while rem > 1e-12 and q:
            lot = q[0]; take = min(lot[0], rem)
            tv += take * lot[1]; lot[0] -= take; rem -= take
            if lot[0] <= 1e-12:
                q.popleft()
        if tv > 1e-6:
            out.append((tv, e))
        if kind[d] == ACCOUNT:
            if d in Q:
                part[e] = tv
            elif tv > 1e-6:
                b, i, j = _enter(ctx, d, e, lo, pm[d], False)
                iend = ip[d + 1]
                while i < iend and ie[i] < e:
                    b += usd[ie[i]]; i += 1
                Q[d] = deque([[max(b, 0.0), 0.0], [u, tv / u]])
                cin[d], cout[d] = i + 1, j                                   # record e itself is the second lot
                if j < op[d + 1] and oe[j] < hi:
                    heapq.heappush(heap, (oe[j], d))
    edges, terms = baselines._finish(out, ctx, n_edges)
    return edges, terms, baselines._n_processed(ctx, lo, hi)


RANKERS = {'Haircut': haircut, 'FIFO': fifo, 'Poison': baselines.poison, 'TTR': baselines.ttr, 'APPR': baselines.appr}


# ------------------------------------------------------------------------------------------------- check
def check(n_full=3):
    """R1 run 0 and R2 again, on this module: every stored number except run times must come out the same."""
    import pickle, common as C, exp_real as XR
    XR.C.RANKERS = dict(RANKERS)                                             # exp_real.run uses this registry
    bad = 0
    t0 = time.time()
    # ---- R1, run 0
    R0 = pickle.load(open(f'{C.RES}/real_inject_seed0.pkl', 'rb'))
    B = load()
    L = RD.inject(B, 0, n_incidents=XR.N_INC, merge=merge)
    print('ledger of run 0:', L.M, L.N, f'{time.time() - t0:.0f} s', flush=True)
    bad += (L.M, L.N) != (R0['data']['M'], R0['data']['N'])
    rng = np.random.default_rng(0)
    perm = rng.permutation(XR.N_INC)
    val, test = [L.incidents[i] for i in perm[:XR.N_VAL]], [L.incidents[i] for i in perm[XR.N_VAL:]]
    ctx = Ctx(L, **C.TRG_CFG)
    w, _ = C.learn(ctx, val, 0)
    print('weights', w.tolist(), 'stored', R0['w'], flush=True)
    bad += w.tolist() != R0['w']
    for inc in test[:n_full]:                                                # the full passes of baselines.py, directly
        for f, g in ((haircut, baselines.haircut), (fifo, baselines.fifo)):
            t1 = time.time(); x = f(ctx, inc['seed_eid'], 50); t2 = time.time(); y = g(ctx, inc['seed_eid'], 50)
            same = x == y
            bad += not same
            print(f'{f.__name__:8s} incident {inc["id"]:3d} event-driven {t2 - t1:6.2f} s, full pass {time.time() - t2:6.2f} s,'
                  f' {len(x[1])} ranked cash-outs, same: {same}', flush=True)
    var = {m: (m, w, {}) for m in XR.METHODS}
    var['TRG-L (sim)'] = ('TRG-L', np.array(R0['w_sim']), {})
    var['TRG-L (no dedup)'] = ('TRG-L', w, dict(dedup=False))
    diff = {m: 0 for m in var}
    for j, inc in enumerate(test):
        nb = C.union_size(trg.trg_search(ctx, inc['seed_eid'], w=tuple(w)), inc['seed_eid'])
        for m, (name, wm, kw) in var.items():
            if m == 'Poison' and j >= n_full:                                # full pass, seconds per query
                continue
            x = XR.run(ctx, L, inc, name, wm, rng, nb, **kw)
            for k in XR.KEYS:
                y = R0['rows'][m][k][j]
                if k != 'time_ms' and not (x[k] == y or (x[k] != x[k] and y != y)):
                    diff[m] += 1
    print(f'R1 run 0, {len(test)} test incidents: values that differ from the stored run:', diff,
          f'{time.time() - t0:.0f} s', flush=True)
    bad += sum(diff.values())
    del L, ctx
    # ---- R2
    R = pickle.load(open(f'{C.RES}/real_ronin.pkl', 'rb'))
    L = plain(load()); ctx = Ctx(L, **C.TRG_CFG)
    ex = int(np.flatnonzero(L.addr == XR.EXPLOITER.encode())[0])
    cand = np.flatnonzero((L.dst == ex) & L.traversable)
    seed = int(cand[np.argmax(L.amt[cand])])
    tr = XR.trail(L, seed)
    bad += seed != R['seed']['eid'] or [e for _, e in tr] != [x['eid'] for x in R['trail']]
    ws = np.array(R['w_sim']); rng = np.random.default_rng(0)
    runs = [(m, m, ws, {}, R['nb']) for m in XR.METHODS if m not in ('Poison', 'Random walk')]
    runs += [('TRG-L (real)', 'TRG-L', np.array(R['w_real']), {}, R['nb']),
             ('TRG-L (no dedup)', 'TRG-L', ws, dict(dedup=False), R['nb']), ('TRG-L (wide)', 'TRG-L', ws, XR.WIDE, R['nb_wide'])]
    runs += [(f'{m} (wide)', m, ws, {}, R['nb_wide']) for m in ['Haircut', 'TTR', 'APPR']]
    for m, name, wm, kw, nb in runs:
        E, terms, scanned, ms, _ = XR._ronin_query(ctx, seed, name, wm, rng, nb, **kw)
        r = R['methods'][m]
        same = sorted(E) == r['edges'] and terms[:10] == [x['eid'] for x in r['terms']] and scanned == r['scanned']
        bad += not same
        print(f'R2 {m:18s} {len(E):4d} records, {scanned:8d} read, {ms:8.1f} ms, same as stored: {same}', flush=True)
    print('differences:', int(bad), f'| {time.time() - t0:.0f} s', flush=True)
    return bad


if __name__ == '__main__':
    if sys.argv[1:] == ['flat']:
        build_flat()
    else:
        sys.exit(1 if check() else 0)

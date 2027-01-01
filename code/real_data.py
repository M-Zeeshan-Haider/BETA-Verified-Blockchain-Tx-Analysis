"""Real Ethereum ledger for the real-data evaluation (Section VI-I).

Source: AWS Public Blockchain Data, s3://aws-public-blockchain/v1.0/eth/traces (Ethereum mainnet execution traces,
public, read anonymously).  Native ETH only: every value-carrying call, contract creation and self-destruct, whether
it succeeded or failed (delegate, static and code calls move no value of their own; block rewards are excluded).
Records are ordered by (block, transaction index, depth-first position of the call in its transaction), which is
the execution order.
Node kinds: custodial exchange wallets, bridges and mixers come from public Etherscan labels (data/eth_labels.csv,
built by make_eth_labels.py); contracts are recognized from the traces themselves (only a contract issues an internal
call, and a created address is a contract); every other address is an account.
Record types follow the node kinds: into an exchange wallet = DEPOSIT, into a bridge or mixer = BRIDGE (both are
cash-outs), out of an exchange = WITHDRAW, anything else = TRANSFER.  A record into a contract is a TRANSFER that
ends a chain, as a record into any non-account node does.

The second half of the module injects laundering incidents into the real background (semi-synthetic evaluation).
The injector is a port of ledger.generate's incident model restricted to ETH (no swaps): victims, low-risk mules,
counterparties, exchanges and bridges are real addresses of the window; attacker accounts are new nodes."""
import csv, datetime as dt, os, time
import numpy as np
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from ledger import (Ledger, build_index, TRANSFER, BRIDGE, DEPOSIT, CALL, WITHDRAW, ACCOUNT, EXCHANGE, BRIDGE_N,
                    CONTRACT, ASSET_PRICE, DAY)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RCACHE = os.path.join(os.environ.get('BETA_CACHE', os.path.join(_ROOT, 'cache')), 'real')
LABELS = os.environ.get('BETA_LABELS', os.path.join(_ROOT, 'data', 'eth_labels.csv'))   # R8 uses eth_labels_2026.csv
BUCKET = 'aws-public-blockchain/v1.0/eth/traces'
PRICE = float(ASSET_PRICE[0])            # internal value scale only: every real record is ETH, results are in ETH
WEI = 1e18

# the evaluation window: nine days of Ethereum mainnet around the Ronin bridge theft (2022-03-23 13:29 UTC)
REAL_DAYS = [(dt.date(2022, 3, 22) + dt.timedelta(days=i)).isoformat() for i in range(9)]
PRIOR_DAYS = 28                          # inflow history before the window, for the taint baselines' balances


# ------------------------------------------------------------------------------------------------- download
def _fs():
    import pyarrow.fs as pafs
    from urllib.parse import urlparse
    kw = dict(anonymous=True, region='us-east-2')
    px = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    if px:
        u = urlparse(px)
        kw['proxy_options'] = dict(scheme=u.scheme or 'http', host=u.hostname, port=u.port or 80)
    return pafs.S3FileSystem(**kw)


def _read_traces(fs, date, cols):
    import pyarrow.fs as pafs
    infos = fs.get_file_info(pafs.FileSelector(f'{BUCKET}/date={date}/'))
    return pa.concat_tables([pq.read_table(fi.path, filesystem=fs, columns=cols)
                             for fi in sorted(infos, key=lambda f: f.path) if fi.path.endswith('.parquet')])


def _value_mask(tb):
    """Records that move ETH: value > 0 and a plain call, a creation or a self-destruct."""
    tt, ct = tb['trace_type'], tb['call_type']
    kind_ok = pc.or_(pc.and_(pc.equal(tt, 'call'), pc.equal(ct, 'call')), pc.is_in(tt, pa.array(['create', 'suicide'])))
    return pc.and_(pc.greater(tb['value'], 0), pc.fill_null(kind_ok, False))


def _contracts(tb):
    """Addresses that issue an internal call (only contracts do) or are created."""
    internal = pc.not_equal(pc.fill_null(tb['trace_address'], 'None'), 'None')
    a = pc.unique(pc.drop_null(tb.filter(internal)['from_address']))
    b = pc.unique(pc.drop_null(tb.filter(pc.equal(tb['trace_type'], 'create'))['to_address']))
    return pc.unique(pa.concat_arrays([a.cast(pa.string()), b.cast(pa.string())]))


def fetch_day(date, fs=None):
    """Value-carrying records of one day in execution order, cached as parquet; also caches the day's contracts."""
    os.makedirs(RCACHE, exist_ok=True)
    f, fc = f'{RCACHE}/eth_{date}.parquet', f'{RCACHE}/contracts_{date}.parquet'
    if os.path.exists(f) and os.path.exists(fc):
        return f
    fs = fs or _fs()
    cols = ['block_number', 'transaction_index', 'trace_address', 'from_address', 'to_address', 'value',
            'trace_type', 'call_type', 'status', 'block_timestamp', 'transaction_hash']
    tb = _read_traces(fs, date, cols)
    pq.write_table(pa.table({'address': _contracts(tb)}), fc + '.tmp'); os.replace(fc + '.tmp', fc)
    tb = tb.filter(_value_mask(tb))
    ta = tb['trace_address'].to_pylist()
    key = [() if (s is None or s == 'None' or s == '') else tuple(int(x) for x in s.split(',')) for s in ta]
    blk = tb['block_number'].to_pylist(); txi = tb['transaction_index'].to_pylist()
    order = sorted(range(len(key)), key=lambda i: (blk[i], txi[i], key[i]))
    tb = tb.take(pa.array(order, pa.int64()))
    out = pa.table({
        'block': tb['block_number'], 'tx_index': tb['transaction_index'].cast(pa.int32()),
        'ts': pc.divide(tb['block_timestamp'].cast(pa.int64()), 10 ** 9),
        'src': tb['from_address'], 'dst': tb['to_address'],
        'eth': pc.divide(tb['value'], WEI), 'status': tb['status'].cast(pa.int8()),
        'trace_address': tb['trace_address'], 'tx': tb['transaction_hash']})
    pq.write_table(out, f + '.tmp'); os.replace(f + '.tmp', f)
    return f


def fetch_prior(first_day, n_days=PRIOR_DAYS, fs=None):
    """ETH received by every address in the n_days before the window (committed records only), and the contracts
    seen in those days."""
    f = f'{RCACHE}/prior_{first_day}_{n_days}.parquet'
    fc = f'{RCACHE}/prior_contracts_{first_day}_{n_days}.parquet'
    if os.path.exists(f) and os.path.exists(fc):
        return f
    fs = fs or _fs()
    d0 = dt.date.fromisoformat(first_day)
    parts, cons = [], []
    for i in range(n_days, 0, -1):
        date = (d0 - dt.timedelta(days=i)).isoformat()
        t = time.time()
        tb = _read_traces(fs, date, ['trace_address', 'from_address', 'to_address', 'value', 'trace_type',
                                     'call_type', 'status'])
        cons.append(_contracts(tb))
        tb = tb.filter(pc.and_(_value_mask(tb), pc.equal(tb['status'], 1)))
        g = pa.table({'address': tb['to_address'], 'eth': pc.divide(tb['value'], WEI)}).group_by('address').aggregate([('eth', 'sum')])
        parts.append(g.rename_columns(['address', 'eth']))
        print('prior', date, tb.num_rows, round(time.time() - t, 1), 's', flush=True)
    g = pa.concat_tables(parts).group_by('address').aggregate([('eth', 'sum')]).rename_columns(['address', 'eth'])
    pq.write_table(g, f + '.tmp'); os.replace(f + '.tmp', f)
    pq.write_table(pa.table({'address': pc.unique(pa.concat_arrays(cons))}), fc + '.tmp'); os.replace(fc + '.tmp', fc)
    return f


def fetch_all(days=REAL_DAYS):
    fs = _fs()
    for d in days:
        t = time.time(); fetch_day(d, fs)
        print('day', d, round(time.time() - t, 1), 's', flush=True)
    fetch_prior(days[0], fs=fs)


# ------------------------------------------------------------------------------------------------- ledger
def load_labels():
    rows = list(csv.DictReader(open(LABELS)))
    return {r['address']: r for r in rows}


def build_real(days=REAL_DAYS, with_tx=False):
    """Ledger of the real window (no injected incidents).  Nodes are the window's addresses; L.addr holds them."""
    t0 = time.time()
    tb = pa.concat_tables([pq.read_table(fetch_day(d)) for d in days])
    if not with_tx:
        tb = tb.drop_columns(['tx', 'trace_address'])
    lab = load_labels()
    con = pa.concat_arrays([pq.read_table(f'{RCACHE}/contracts_{d}.parquet')['address'].combine_chunks() for d in days]
                           + [pq.read_table(f'{RCACHE}/prior_contracts_{days[0]}_{PRIOR_DAYS}.parquet')['address'].combine_chunks()])
    src_s = pc.fill_null(tb['src'], '0x0'); dst_s = pc.fill_null(tb['dst'], '0x0')
    addr = pc.unique(pa.chunked_array(src_s.chunks + dst_s.chunks))
    src = pc.index_in(src_s, value_set=addr).to_numpy().astype(np.int64)
    dst = pc.index_in(dst_s, value_set=addr).to_numpy().astype(np.int64)
    N = len(addr)
    kind = np.full(N, ACCOUNT, np.int8)
    is_con = pc.is_in(addr, value_set=pc.unique(con)).to_numpy(zero_copy_only=False)
    kind[is_con] = CONTRACT
    names = {}
    ofac = np.zeros(N, np.int8)
    lab_a = list(lab)
    pos = pc.index_in(pa.array(lab_a, pa.string()), value_set=addr).fill_null(-1).to_numpy(zero_copy_only=False)
    for a, i in zip(lab_a, pos.tolist()):
        if i < 0:
            continue
        r = lab[a]
        ks = r['kinds'].split(';')
        names[i] = r['name']
        if 'exchange' in ks:
            kind[i] = EXCHANGE
        elif 'mixer' in ks or 'bridge' in ks:
            kind[i] = BRIDGE_N
        if 'ofac' in ks:
            ofac[i] = 1
    L = Ledger()
    M = tb.num_rows
    L.src, L.dst = src, dst
    ks, kd = kind[src], kind[dst]
    typ = np.full(M, TRANSFER, np.int64)
    typ[(kd == EXCHANGE) & (ks != EXCHANGE)] = DEPOSIT
    typ[(ks == EXCHANGE) & (kd != EXCHANGE)] = WITHDRAW
    typ[(kd == BRIDGE_N)] = BRIDGE
    L.typ = typ
    L.a_in = np.zeros(M, np.int64); L.a_out = np.zeros(M, np.int64)
    L.amt = tb['eth'].to_numpy()
    ts = tb['ts'].to_numpy()
    L.T0 = int(dt.datetime.fromisoformat(days[0]).replace(tzinfo=dt.timezone.utc).timestamp())
    L.t = (ts - L.T0).astype(np.float64)
    L.status = tb['status'].to_numpy().astype(np.int8)
    L.decoded = np.ones(M, np.int8)
    L.inc = np.full(M, -1, np.int64)
    L.block = tb['block'].to_numpy().astype(np.int64)
    if with_tx:
        L.tx = tb['tx'].combine_chunks()
    _finalize(L, kind, N)
    L.addr = addr; L.names = names; L.ofac = ofac
    L.n_static = N; L.n_real = N
    pr = pq.read_table(f'{RCACHE}/prior_{days[0]}_{PRIOR_DAYS}.parquet')
    idx = pc.index_in(pr['address'].combine_chunks(), value_set=addr).fill_null(-1).to_numpy(zero_copy_only=False)
    ok = idx >= 0
    L.prior0 = np.zeros(N)
    np.add.at(L.prior0, idx[ok].astype(np.int64), pr['eth'].to_numpy()[ok] * PRICE)
    L.days = list(days)
    L.incidents = []
    build_index(L)
    print(f'real ledger: {M:,} records, {N:,} addresses, {time.time() - t0:.0f} s', flush=True)
    return L


def _finalize(L, kind, N):
    L.amt = np.maximum(L.amt, 0)
    L.base = np.round(L.amt * 1e6).astype(np.int64)
    L.usd = L.amt * PRICE
    L.M = len(L.src); L.N = N
    L.ord = np.arange(L.M)
    L.kind = np.asarray(kind)
    L.label = np.zeros(N, np.int8); L.lowrisk = np.zeros(N, np.int8)
    L.sybil = np.zeros(N, np.int8); L.mimic = np.zeros(N, np.int8)
    L.comm = np.full(N, -1, np.int64)
    L.T = float(L.t.max()) + 1.0


def activity(L):
    """Records per node, distinct active days per node."""
    act = np.bincount(L.src, minlength=L.N) + np.bincount(L.dst, minlength=L.N)
    day = (L.t // DAY).astype(np.int64)
    nd = len(np.unique(day))
    seen = np.zeros((L.N,), np.int64)
    for k in np.unique(day):
        m = day == k
        hit = np.zeros(L.N, bool); hit[L.src[m]] = True; hit[L.dst[m]] = True
        seen += hit
    return act, seen, nd


# ------------------------------------------------------------------------------------------------- injection
INJ_MIX = {"peel": .28, "fan": .18, "mixed": .10, "cycle": .10, "stack": .10, "gather": .10}


def inject(B, seed, n_incidents=160, t_lo=0.25 * DAY, t_hi=1.75 * DAY, n_decoys=10, p_lowrisk=0.25, cover_tx=2.0,
           camo=0.5, omega=0.5, typ_mix=None, zeta=0.0, n_dust=0, delay_mult=1.0, merge=None):
    """Ledger = real background B + n_incidents laundering incidents (ETH, no swaps), ground truth recorded.
    Incident model and parameters as in ledger.generate (Section VI-A); the real addresses take the roles of the
    synthetic ones: victims and counterparties are drawn in proportion to their activity in the window, low-risk mules
    from accounts active on at least two days whose activity lies between the 50th and 90th percentile, cash-outs
    from the labeled exchange wallets and bridges in proportion to the deposits they receive in the window.
    zeta, n_dust and delay_mult are the adaptive attacks of ledger.generate (value-split mimicry, dust, slow
    laundering), here on every incident.  They draw from a generator of their own, so the clean and the attacked ledger
    of a seed share every incident skeleton."""
    rng = np.random.default_rng(seed)
    arng = np.random.default_rng(seed * 7919 + 17)          # attack randomness only
    T = B.T
    N0 = B.N
    act, ndays, _ = B._act if hasattr(B, '_act') else activity(B)
    B._act = (act, ndays, _)
    plain = (B.kind == ACCOUNT) & (act > 0)
    acc_ids = np.flatnonzero(plain)
    lam = act[acc_ids].astype(float); lam_p = lam / lam.sum()
    lam_cdf = np.cumsum(lam_p)
    ins = np.bincount(B.dst, minlength=N0)
    outs = np.bincount(B.src, minlength=N0)
    cand = plain & (ins > 0) & (outs > 0) & (ndays >= 2)
    q50, q90 = np.quantile(act[cand], [.5, .9])
    mule_pool = np.flatnonzero(cand & (act >= q50) & (act <= q90))
    ex_ids = np.flatnonzero((B.kind == EXCHANGE) & (ins > 0))
    dep = np.bincount(B.dst[B.typ == DEPOSIT], minlength=N0)[ex_ids].astype(float)
    ex_pop = dep / dep.sum(); ex_cdf = np.cumsum(ex_pop)
    br_ids = np.flatnonzero((B.kind == BRIDGE_N) & (ins > 0) & ~_mixer_mask(B))
    brp = ins[br_ids].astype(float); brp /= brp.sum()
    ct_ids = np.flatnonzero((B.kind == CONTRACT) & (ins > 0))
    ctp = ins[ct_ids].astype(float); ctp /= ctp.sum()
    t_real, blk_real = B.t, B.block

    def acct(r=rng):
        return int(acc_ids[min(np.searchsorted(lam_cdf, r.random()), len(acc_ids) - 1)])

    def exch():
        return int(ex_ids[min(np.searchsorted(ex_cdf, rng.random()), len(ex_ids) - 1)])

    def bridge():
        return int(rng.choice(br_ids, p=brp))

    def a_exch():
        return int(ex_ids[min(np.searchsorted(ex_cdf, arng.random()), len(ex_ids) - 1)])

    node_kind, label, lowrisk, sybil, node_inc, mimic = [], [], [], [], [], []
    cur_inc = [-1]
    ev = {k: [] for k in ['src', 'dst', 'typ', 'amt', 't', 'status', 'inc']}
    lowrisk_real = set()

    def new_node(lab=1, syb=0, mim=0):
        node_kind.append(ACCOUNT); label.append(lab); lowrisk.append(0); sybil.append(syb); node_inc.append(cur_inc[0])
        mimic.append(mim)
        return N0 + len(node_kind) - 1

    last_t, last_in = {}, {}

    def add(s, d, ty, a, tt, st=1, ic=-1):
        ev['src'].append(int(s)); ev['dst'].append(int(d)); ev['typ'].append(ty); ev['amt'].append(float(a))
        ev['t'].append(float(tt)); ev['status'].append(st); ev['inc'].append(ic)
        last_t[s] = tt; last_t[d] = tt
        if ic >= 0:
            last_in[(d, ic)] = (tt, a)
        return len(ev['src']) - 1

    mix = dict(INJ_MIX if typ_mix is None else typ_mix)
    typ_names = list(mix.keys()); typ_p = np.array([mix[t] for t in typ_names], float); typ_p /= typ_p.sum()
    incidents = []
    for k in range(n_incidents):
        cur_inc[0] = k
        t0 = rng.uniform(t_lo, t_hi)
        victim = acct()
        usd0 = rng.lognormal(np.log(4e5), 1.0)
        X = usd0 / PRICE
        typo = str(rng.choice(typ_names, p=typ_p))
        slow = rng.uniform(1, 1 + 7 * omega) if rng.random() < omega else 1.0
        chain_nodes = []

        def dly(mean, use_slow=True):
            return (rng.exponential(mean) + 60) * (slow if use_slow else 1.0) * delay_mult

        def mk_mid():
            if rng.random() < p_lowrisk:
                v = int(rng.choice(mule_pool)); lowrisk_real.add(v)
                return v
            v = new_node(); chain_nodes.append(v)
            return v

        A0 = new_node(); chain_nodes.append(A0)
        if rng.random() < 0.4:
            for _ in range(int(rng.integers(1, 5))):
                add(acct(), A0, TRANSFER, rng.lognormal(np.log(.2), 1), t0 - rng.uniform(1, 20) * DAY, ic=-2 - k)
        add(exch(), A0, WITHDRAW, rng.uniform(.05, .5), t0 - rng.uniform(600, 6 * 3600), ic=-2 - k)
        seed_eid = add(victim, A0, TRANSFER, X, t0, ic=k)
        path_nodes = [A0]
        gt_terms = []
        mimic_eids, mimic_term, Xm = [], None, X
        if zeta > 0:                                            # value-split mimicry: a fast, fresh branch moves first
            Xm = X * (1 - zeta)
            hD = int(arng.integers(1, 4)); tm = t0 + arng.uniform(30, 120)
            cur_, q_ = A0, X * zeta
            for _h in range(hD):
                nx = new_node(mim=1)
                mimic_eids.append(add(cur_, nx, TRANSFER, q_, tm, ic=k))
                tm += arng.uniform(30, 600); q_ *= arng.uniform(.998, 1.0); cur_ = nx
            mimic_term = add(cur_, a_exch(), DEPOSIT, q_, tm, ic=k)
            mimic_eids.append(mimic_term); gt_terms.append(mimic_term)

        def peel(start, amount, tt, Lh):
            cur = start
            for h in range(Lh):
                tt += dly(3 * 3600)
                p = rng.uniform(.02, .15)
                gt_terms.append(add(cur, exch(), DEPOSIT, amount * p, tt, ic=k))
                nxt = mk_mid(); path_nodes.append(nxt)
                tt += rng.uniform(5, 300) * delay_mult
                amount = amount * (1 - p) * rng.uniform(.995, 1.0)
                add(cur, nxt, TRANSFER, amount, tt, ic=k)
                cur = nxt
            return cur, amount, tt

        def fan(start, amount, tt):
            m = int(rng.integers(4, 11))
            col = new_node(); chain_nodes.append(col)
            arrive = []
            for j in range(m):
                mu = mk_mid(); path_nodes.append(mu)
                tj = tt + dly(1800) - 30 * slow * delay_mult
                aj = amount / m * rng.uniform(.9, 1.1)
                add(start, mu, TRANSFER, aj, tj, ic=k)
                tf = tj + dly(6 * 3600)
                add(mu, col, TRANSFER, aj * rng.uniform(.995, 1.0), tf, ic=k)
                arrive.append(tf)
            path_nodes.append(col)
            return col, amount * .997, max(arrive) + dly(2 * 3600, False)

        def cycle(start, amount, tt):
            cur = start
            for _h in range(int(rng.integers(2, 5))):
                tt += dly(2 * 3600)
                nxt = mk_mid(); path_nodes.append(nxt)
                amount *= rng.uniform(.995, 1.0)
                add(cur, nxt, TRANSFER, amount, tt, ic=k)
                cur = nxt
            tt += dly(2 * 3600); amount *= rng.uniform(.995, 1.0)
            add(cur, start, TRANSFER, amount, tt, ic=k)
            return start, amount, tt

        def stack(start, amount, tt):
            col = new_node(); chain_nodes.append(col)
            m1 = int(rng.integers(2, 4)); w1 = rng.dirichlet(np.full(m1, 3.0))
            arrive = []
            for j in range(m1):
                u = mk_mid(); path_nodes.append(u)
                tj = tt + dly(1800); aj = amount * w1[j]
                add(start, u, TRANSFER, aj, tj, ic=k)
                m2 = int(rng.integers(2, 4)); w2 = rng.dirichlet(np.full(m2, 3.0))
                for i in range(m2):
                    v = mk_mid(); path_nodes.append(v)
                    ti = tj + dly(3600); ai = aj * w2[i] * rng.uniform(.995, 1.0)
                    add(u, v, TRANSFER, ai, ti, ic=k)
                    tf = ti + dly(3 * 3600)
                    add(v, col, TRANSFER, ai * rng.uniform(.995, 1.0), tf, ic=k)
                    arrive.append(tf)
            path_nodes.append(col)
            return col, amount * .99, max(arrive) + dly(3600, False)

        def gather_scatter(start, amount, tt):
            Hn = new_node(); chain_nodes.append(Hn)
            m = int(rng.integers(2, 4)); arrive = []
            for j in range(m):
                mu = mk_mid(); path_nodes.append(mu)
                tj = tt + dly(1800); aj = amount / m * rng.uniform(.9, 1.1)
                add(start, mu, TRANSFER, aj, tj, ic=k)
                tf = tj + dly(3 * 3600)
                add(mu, Hn, TRANSFER, aj * rng.uniform(.995, 1.0), tf, ic=k)
                arrive.append(tf)
            path_nodes.append(Hn)
            tt = max(arrive) + dly(3600, False)
            s = int(rng.integers(3, 6)); w = rng.dirichlet(np.ones(s)); w[int(rng.integers(s))] += 1.0; w /= w.sum()
            for j in range(s):
                tt += dly(1800, False)
                gt_terms.append(add(Hn, exch(), DEPOSIT, amount * .997 * w[j], tt, ic=k))
            return tt

        tt = t0
        if typo == "peel":
            end, amount, tt = peel(A0, Xm, tt, int(rng.integers(3, 8)))
            tt += dly(3600, False)
            gt_terms.append(add(end, exch(), DEPOSIT, amount, tt, ic=k))
        elif typo == "fan":
            col, amount, tt = fan(A0, Xm, tt)
            tt += dly(3600, False)
            gt_terms.append(add(col, bridge(), BRIDGE, amount, tt, ic=k))
        elif typo == "mixed":
            end, amount, tt = peel(A0, Xm, tt, int(rng.integers(2, 4)))
            col, amount, tt = fan(end, amount, tt)
            tt += dly(3600, False)
            gt_terms.append(add(col, exch(), DEPOSIT, amount, tt, ic=k))
        elif typo == "cycle":
            end, amount, tt = cycle(A0, Xm, tt)
            tt += dly(3600, False)
            gt_terms.append(add(end, exch(), DEPOSIT, amount, tt, ic=k))
        elif typo == "stack":
            col, amount, tt = stack(A0, Xm, tt)
            if rng.random() < 0.6:
                gt_terms.append(add(col, bridge(), BRIDGE, amount, tt, ic=k))
            else:
                gt_terms.append(add(col, exch(), DEPOSIT, amount, tt, ic=k))
        elif typo == "gather":
            tt = gather_scatter(A0, Xm, tt)
        t_end = tt
        # commingling: low-risk mules (real accounts) also carry flows of their own around the incident
        for v in set(path_nodes):
            if v < N0 and v in lowrisk_real and rng.random() < omega:
                if (v, k) not in last_in:
                    continue
                tin, a_ = last_in[(v, k)]
                for _ in range(int(rng.integers(3, 9))):
                    qc = a_ * rng.uniform(0.3, 1.5)
                    add(acct(), v, TRANSFER, qc, tin - rng.uniform(0.1, 20) * DAY, ic=-2 - k)
                    add(v, acct(), TRANSFER, qc * rng.uniform(.9, 1.0), tin + rng.uniform(-0.5, 2) * DAY, ic=-2 - k)
        if rng.random() < 0.3:                                  # failed attempt
            v = path_nodes[int(rng.integers(len(path_nodes)))]
            add(v, bridge(), BRIDGE, X * .5, rng.uniform(t0, t_end), st=0, ic=-2 - k)
        for v in chain_nodes:                                   # cover activity of fresh attacker accounts
            for _ in range(rng.poisson(cover_tx)):
                add(v, acct(), TRANSFER, rng.lognormal(np.log(.05), 1), rng.uniform(t0, t0 + 7 * DAY), ic=-2 - k)
        for _ in range(n_decoys):                               # adversarial decoys
            v = path_nodes[int(rng.integers(len(path_nodes)))]
            td = rng.uniform(t0, t_end + 1)
            r = rng.random()
            if r < 0.45:
                add(v, acct(), TRANSFER, X * rng.uniform(1e-5, 1e-3), td, ic=-2 - k)
            elif r < 0.85:
                s = new_node(syb=1)
                q = X * rng.uniform(.005, .03)
                add(v, s, TRANSFER, q, td, ic=-2 - k)
                cur = s
                for _h in range(int(rng.integers(1, 4))):
                    td += rng.exponential(1800) + 30
                    nx = new_node(syb=1)
                    q *= rng.uniform(.97, 1.0)
                    add(cur, nx, TRANSFER, q, td, ic=-2 - k)
                    cur = nx
                td += rng.exponential(1800) + 30
                add(cur, exch(), DEPOSIT, q, td, ic=-2 - k)
            else:
                add(v, exch(), DEPOSIT, X * rng.uniform(1e-3, 1e-2), td, ic=-2 - k)
        if n_dust > 0:                      # scan-budget exhaustion: dust between receiving and forwarding the funds
            gt_idx = [e_ for e_ in range(seed_eid, len(ev['src'])) if ev['inc'][e_] == k]
            for e_in in gt_idx:
                v = ev['dst'][e_in]
                if (B.kind[v] if v < N0 else node_kind[v - N0]) != ACCOUNT or (v >= N0 and mimic[v - N0]):
                    continue
                t_in = ev['t'][e_in]
                outs_ = [ev['t'][e_] for e_ in gt_idx if ev['src'][e_] == v and ev['t'][e_] > t_in]
                if not outs_:
                    continue
                for _ in range(n_dust):
                    add(v, acct(arng), TRANSFER, X * arng.uniform(1e-7, 1e-5),
                        t_in + (min(outs_) - t_in) * arng.uniform(0.001, 0.999), ic=-2 - k)
        incidents.append(dict(id=k, typology=typo, seed_eid=seed_eid, A0=A0, t0=t0, t_end=t_end, terms=gt_terms,
                              asset=0, usd=usd0, attacked=zeta > 0 or n_dust > 0 or delay_mult != 1.0,
                              mimic_eids=mimic_eids, mimic_term=mimic_term))
    # behavioral camouflage of attacker-controlled accounts (records labeled with their incident: not evidence)
    for j in range(len(node_kind)):
        v = N0 + j
        if label[j] == 1 and not mimic[j] and rng.random() < camo:
            tc = last_t.get(v, rng.uniform(0, T))
            ic_ = -2 - node_inc[j]
            for _ in range(int(rng.integers(3, 13))):
                tx_ = float(np.clip(tc + rng.normal(0, 7 * DAY), 0, T - 1))
                r_ = rng.random()
                if r_ < .25:
                    add(exch(), v, WITHDRAW, rng.lognormal(np.log(.3), 1), tx_, ic=ic_)
                elif r_ < .45:
                    add(v, int(rng.choice(ct_ids, p=ctp)), CALL, 0.0, tx_, st=int(rng.random() > .05), ic=ic_)
                elif r_ < .7:
                    add(acct(), v, TRANSFER, rng.lognormal(np.log(300), 1.5) / PRICE, tx_, ic=ic_)
                else:
                    add(v, acct(), TRANSFER, rng.lognormal(np.log(300), 1.5) / PRICE, tx_, ic=ic_)
    return (merge or _merge)(B, ev, node_kind, label, lowrisk, sybil, lowrisk_real, incidents)


def _mixer_mask(B):
    m = np.zeros(B.N, bool)
    for i, nm in B.names.items():
        if nm.lower().startswith(('tornado.cash', 'typhoon.cash')):
            m[i] = True
    return m


def _merge(B, ev, node_kind, label, lowrisk, sybil, lowrisk_real, incidents):
    """Interleave the injected records with the real ones by time (a real record precedes an injected record of the
    same second) and re-index everything in execution order."""
    n_new = len(ev['src'])
    t_inj = np.asarray(ev['t'])
    t_all = np.r_[B.t, t_inj]
    flag = np.r_[np.zeros(B.M, np.int8), np.ones(n_new, np.int8)]
    idx = np.r_[np.arange(B.M), np.arange(n_new)]
    order = np.lexsort((idx, flag, t_all))
    remap = np.empty(len(order), np.int64); remap[order] = np.arange(len(order))
    L = Ledger()
    N = B.N + len(node_kind)
    cat = lambda a, b, dtp: np.r_[a, np.asarray(b, dtp)][order]
    L.src = cat(B.src, ev['src'], np.int64); L.dst = cat(B.dst, ev['dst'], np.int64)
    L.typ = cat(B.typ, ev['typ'], np.int64)
    a_in_inj = np.where(np.asarray(ev['typ']) == CALL, -1, 0)
    L.a_in = np.r_[B.a_in, a_in_inj][order]; L.a_out = L.a_in.copy()
    L.amt = cat(B.amt, ev['amt'], np.float64)
    L.t = t_all[order]
    L.status = cat(B.status, ev['status'], np.int8)
    L.decoded = np.ones(len(order), np.int8)
    L.inc = cat(B.inc, ev['inc'], np.int64)
    # block of an injected record: the real block at or before its time
    bi = np.clip(np.searchsorted(B.t, t_inj, side='right') - 1, 0, B.M - 1)
    L.block = np.r_[B.block, B.block[bi]][order]
    kind = np.r_[B.kind, np.asarray(node_kind, np.int8)]
    _finalize(L, kind, N)
    L.label = np.r_[np.zeros(B.N, np.int8), np.asarray(label, np.int8)]
    L.lowrisk = np.r_[np.zeros(B.N, np.int8), np.asarray(lowrisk, np.int8)]
    L.lowrisk[list(lowrisk_real)] = 1
    L.sybil = np.r_[np.zeros(B.N, np.int8), np.asarray(sybil, np.int8)]
    L.usd = np.where(L.a_in >= 0, L.amt * PRICE, 0.0)
    L.prior0 = np.r_[B.prior0, np.zeros(len(node_kind))]
    L.n_static = B.N; L.n_real = B.N; L.T0 = B.T0; L.T = B.T
    L.addr, L.names, L.ofac, L.days = B.addr, B.names, B.ofac, B.days
    L.real = flag[order] == 0
    off = B.M
    for inc_ in incidents:
        inc_['seed_eid'] = int(remap[off + inc_['seed_eid']])
        for k_ in ('terms', 'mimic_eids'):
            inc_[k_] = [int(remap[off + e]) for e in inc_[k_]]
        inc_['mimic_term'] = None if inc_['mimic_term'] is None else int(remap[off + inc_['mimic_term']])
        inc_['gt'] = set(np.flatnonzero(L.inc == inc_['id']).tolist())
        inc_['t_seed'] = float(L.t[inc_['seed_eid']])
        inc_['primary'] = int(max(inc_['terms'], key=lambda e: L.usd[e]))
        inc_['final'] = int(max(inc_['terms'], key=lambda e: L.ord[e]))
        inc_['term_usd'] = {int(e): float(L.usd[e]) for e in inc_['terms']}
    L.incidents = incidents
    build_index(L)
    return L


if __name__ == '__main__':
    fetch_all()

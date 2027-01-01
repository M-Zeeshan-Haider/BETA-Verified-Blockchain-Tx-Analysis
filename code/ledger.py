"""Synthetic account-based ledger with injected laundering incidents.

The generator produces a heterogeneous temporal multigraph with
background activity (power-law activity, community structure, custodial
exchange hubs, DEX swaps, bridges, contract calls, failed transactions)
and a set of laundering incidents whose material value-flow events are
recorded as ground truth.  Adversarial decoys (dust sprays, bait chains
through attacker-controlled sybils) and low-risk intermediaries
(aged benign-looking accounts used as mules) are injected around each
incident.  Seven typologies are available (peel, fan-out/fan-in, swap-layering,
mixed, cycle, stacked bipartite layering, gather-scatter), and three adaptive
attacks can be switched on (value-split mimicry, scan-budget exhaustion, slow
laundering).
"""
import numpy as np

# edge types
TRANSFER, SWAP, BRIDGE, DEPOSIT, CALL, WITHDRAW = 0, 1, 2, 3, 4, 5
ETYPE_NAMES = ["TRANSFER", "SWAP", "BRIDGE", "DEPOSIT", "CALL", "WITHDRAW"]
# node kinds
ACCOUNT, EXCHANGE, BRIDGE_N, CONTRACT = 0, 1, 2, 3

N_ASSETS = 25
ASSET_PRICE = np.array([2000.0, 1.0, 1.0, 40000.0, 1.0] + [0.5] * 20)
ASSET_P = np.array([.45, .20, .15, .05, .05] + [.10 / 20] * 20)
ASSET_NAMES = ["ETH", "USDC", "USDT", "WBTC", "DAI"] + [f"TKN{i}" for i in range(20)]
DAY = 86400.0

TYPOLOGIES = ["peel", "fan", "swap", "mixed", "cycle", "stack", "gather"]
BASE_TYPOLOGIES = ["peel", "fan", "swap", "mixed"]
NEW_TYPOLOGIES = ["cycle", "stack", "gather"]
DEFAULT_MIX = {"peel": .28, "fan": .18, "swap": .14, "mixed": .10, "cycle": .10, "stack": .10, "gather": .10}


class Ledger:
    pass


def generate(seed=0, n_accounts=20000, days=90, ev_per_acct=15, n_incidents=200,
             n_decoys=10, p_lowrisk=0.25, n_exchanges=20, n_bridges=4, n_contracts=200,
             undecoded_swap_rate=0.2, cover_tx=2.0, camo=0.5, omega=0.5,
             typ_mix=None, zeta=0.0, n_dust=0, delay_mult=1.0, attack_frac=1.0):
    """Generate a ledger.  Attack knobs (all default off):
    zeta        value-split mimicry: fraction of the stolen value that the adversary routes
                through a fast, fresh-account branch to a cash-out before the main route moves;
    n_dust      scan-budget exhaustion: dust records emitted by every route account between
                receiving funds and forwarding them;
    delay_mult  slow laundering: multiplies every route hop delay;
    attack_frac fraction of incidents that carry the attack.
    Attack randomness uses a separate generator, so the clean and attacked ledgers of a seed
    share all background activity and every incident skeleton."""
    rng = np.random.default_rng(seed)
    T = days * DAY
    N0 = n_accounts
    ex0 = N0
    br0 = ex0 + n_exchanges
    ct0 = br0 + n_bridges
    n_static = ct0 + n_contracts

    lam = rng.lognormal(0, 1.2, N0)
    # ephemeral benign wallets: short-lived, low activity, often exchange-funded
    eph = rng.random(N0) < 0.35
    lam[eph] = rng.lognormal(-0.7, 1.0, eph.sum())
    e_start = rng.random(N0) * T * 0.97
    e_life = rng.exponential(4 * DAY, N0) + 0.1 * DAY
    lam_p = lam / lam.sum()
    n_comm = max(10, N0 // 100)
    comm = rng.integers(0, n_comm, N0)
    ex_pop = 1.0 / np.arange(1, n_exchanges + 1) ** 1.1
    ex_pop /= ex_pop.sum()
    ct_pop = 1.0 / np.arange(1, n_contracts + 1) ** 1.2
    ct_pop /= ct_pop.sum()

    M = N0 * ev_per_acct
    typ = rng.choice(6, M, p=[.58, .08, .02, .12, .08, .12])
    src = rng.choice(N0, M, p=lam_p)
    dst = np.empty(M, np.int64)
    # transfers: community-biased preferential attachment
    tr = typ == TRANSFER
    g = rng.choice(N0, M, p=(lam ** .8) / (lam ** .8).sum())
    dst[:] = g
    in_comm = tr & (rng.random(M) < 0.7)
    members = [np.flatnonzero(comm == c) for c in range(n_comm)]
    idx = np.flatnonzero(in_comm)
    for c in range(n_comm):
        sel = idx[comm[src[idx]] == c]
        if len(sel) and len(members[c]):
            w = lam[members[c]]
            dst[sel] = rng.choice(members[c], len(sel), p=w / w.sum())
    selfloop = tr & (dst == src)
    dst[selfloop] = (dst[selfloop] + 1) % N0
    dep = typ == DEPOSIT
    dst[dep] = ex0 + rng.choice(n_exchanges, dep.sum(), p=ex_pop)
    wd = typ == WITHDRAW
    dst[wd] = src[wd]
    src[wd] = ex0 + rng.choice(n_exchanges, wd.sum(), p=ex_pop)
    sw = typ == SWAP
    dst[sw] = src[sw]
    other = sw & (rng.random(M) < 0.1)
    dst[other] = rng.choice(N0, other.sum(), p=lam_p)
    bri = typ == BRIDGE
    dst[bri] = br0 + rng.integers(0, n_bridges, bri.sum())
    cal = typ == CALL
    dst[cal] = ct0 + rng.choice(n_contracts, cal.sum(), p=ct_pop)

    # ephemeral-src events lean towards cash-out / forwarding behaviour
    re = (src < N0) & eph[np.minimum(src, N0 - 1)] & (typ == TRANSFER) & (rng.random(M) < 0.3)
    typ[re] = DEPOSIT
    dst[re] = ex0 + rng.choice(n_exchanges, re.sum(), p=ex_pop)
    a_in = rng.choice(N_ASSETS, M, p=ASSET_P)
    a_out = a_in.copy()
    a_out[sw] = (a_in[sw] + rng.integers(1, 5, sw.sum())) % 5
    usd = rng.lognormal(np.log(300), 1.6, M)
    amt = usd / ASSET_PRICE[a_in]
    amt[cal] = 0.0
    a_in[cal] = -1
    a_out[cal] = -1
    # time: account-specific bursty Poisson approximated by uniform + bursts
    t = rng.random(M) * T
    burst = rng.random(M) < 0.3
    t[burst] = np.clip(t[burst] - (t[burst] % (DAY / 4)) + rng.exponential(600, burst.sum()), 0, T - 1)
    srcA = src < N0; dstA = dst < N0
    owner = np.where(srcA & eph[np.minimum(src, N0 - 1)], src,
                     np.where(dstA & eph[np.minimum(dst, N0 - 1)], dst, -1))
    oe = owner >= 0
    t[oe] = np.minimum(e_start[owner[oe]] + rng.random(oe.sum()) * e_life[owner[oe]], T - 1)
    status = np.ones(M, np.int8)
    fail = (rng.random(M) < np.where(sw | cal, .05, .03))
    status[fail] = 0
    decoded = np.ones(M, np.int8)
    decoded[sw] = (rng.random(sw.sum()) > 0.05).astype(np.int8)
    inc = np.full(M, -1, np.int64)  # -1 background; >=0 incident value flow; <=-2 decoy of incident (-2-k)

    ev = dict(src=list(src), dst=list(dst), typ=list(typ), a_in=list(a_in), a_out=list(a_out),
              amt=list(amt), t=list(t), status=list(status), decoded=list(decoded), inc=list(inc))
    for v in np.flatnonzero(eph & (rng.random(N0) < 0.6)):
        ev['src'].append(int(ex0 + rng.choice(n_exchanges, p=ex_pop))); ev['dst'].append(int(v))
        ev['typ'].append(WITHDRAW); ev['a_in'].append(0); ev['a_out'].append(0)
        ev['amt'].append(float(rng.lognormal(np.log(.5), 1.2))); ev['t'].append(float(max(e_start[v] - rng.uniform(60, 3600), 0)))
        ev['status'].append(1); ev['decoded'].append(1); ev['inc'].append(-1)
    # benign high-value relay wallets (OTC desks, treasury moves): peel-like look-alikes
    relays = np.flatnonzero(eph)[: int(eph.sum() * 0.6)]
    for v in relays:
        tr0 = e_start[v]
        q = float(rng.lognormal(np.log(2e4), 1.8))
        a = int(rng.choice([0, 1, 2], p=[.6, .25, .15]))
        srcv = int(ex0 + rng.choice(n_exchanges, p=ex_pop)) if rng.random() < .5 else int(rng.choice(N0, p=lam_p))
        def _add(s_, d_, ty_, a_, x_, t_):
            ev['src'].append(int(s_)); ev['dst'].append(int(d_)); ev['typ'].append(ty_); ev['a_in'].append(a_)
            ev['a_out'].append(a_); ev['amt'].append(float(x_)); ev['t'].append(float(min(t_, T - 1)))
            ev['status'].append(1); ev['decoded'].append(1); ev['inc'].append(-1)
        _add(srcv, v, WITHDRAW if srcv >= N0 else TRANSFER, a, q / ASSET_PRICE[a], tr0)
        nout = int(rng.integers(1, 5)); tt_ = tr0; rem = q
        for j in range(nout):
            tt_ += rng.exponential(3 * 3600) + 60
            part = rem * (rng.uniform(.5, .95) if j < nout - 1 else rng.uniform(.97, 1.0))
            rem -= part
            r_ = rng.random()
            if r_ < .4:
                _add(v, ex0 + rng.choice(n_exchanges, p=ex_pop), DEPOSIT, a, part / ASSET_PRICE[a], tt_)
            elif r_ < .7:
                _add(v, rng.choice(relays), TRANSFER, a, part / ASSET_PRICE[a], tt_)
            else:
                _add(v, rng.choice(N0, p=lam_p), TRANSFER, a, part / ASSET_PRICE[a], tt_)
    node_kind = [ACCOUNT] * N0 + [EXCHANGE] * n_exchanges + [BRIDGE_N] * n_bridges + [CONTRACT] * n_contracts
    label = [0] * n_static
    lowrisk = [0] * n_static
    sybil = [0] * n_static
    mimic = [0] * n_static
    comm_l = list(comm) + [-1] * (n_static - N0)
    node_inc = [-1] * n_static          # incident that created an attacker-controlled node (-1: background)
    cur_inc = [-1]

    def new_node(kind=ACCOUNT, lab=1, syb=0, mim=0):
        node_kind.append(kind); label.append(lab); lowrisk.append(0); sybil.append(syb); mimic.append(mim)
        comm_l.append(-1); node_inc.append(cur_inc[0])
        return len(node_kind) - 1

    last_t = {}      # node -> time of the most recently appended record that involves it
    last_in = {}     # (node, incident) -> (time, amount, asset) of the most recent incident record into it

    def add(s, d, ty, ai, ao, a, tt, st=1, dec=1, ic=-1):
        ev['src'].append(s); ev['dst'].append(d); ev['typ'].append(ty); ev['a_in'].append(ai)
        ev['a_out'].append(ao); ev['amt'].append(a); ev['t'].append(tt); ev['status'].append(st)
        ev['decoded'].append(dec); ev['inc'].append(ic)
        last_t[s] = tt; last_t[d] = tt
        if ic >= 0:
            last_in[(d, ic)] = (tt, a, ai)
        return len(ev['src']) - 1

    # aged active benign accounts usable as low-risk mules
    act_rank = np.argsort(-lam)
    mule_pool = np.array([v for v in act_rank[len(act_rank) // 10: len(act_rank) // 2] if not eph[v]])

    mix = dict(DEFAULT_MIX if typ_mix is None else typ_mix)
    typ_names = list(mix.keys()); typ_p = np.array([mix[t] for t in typ_names], float); typ_p /= typ_p.sum()
    arng = np.random.default_rng(seed * 7919 + 17)          # attack randomness only
    lam_cdf = np.cumsum(lam_p)
    ex_cdf = np.cumsum(ex_pop)

    def a_acct():
        return int(min(np.searchsorted(lam_cdf, arng.random()), N0 - 1))

    def a_ex():
        return int(ex0 + min(np.searchsorted(ex_cdf, arng.random()), n_exchanges - 1))

    incidents = []
    for k in range(n_incidents):
        cur_inc[0] = k
        t0 = rng.uniform(0.02, 0.93) * T
        victim = int(rng.choice(N0, p=lam_p))
        asset = int(rng.choice([0, 1, 2], p=[.6, .25, .15]))
        usd0 = rng.lognormal(np.log(4e5), 1.0)
        X = usd0 / ASSET_PRICE[asset]
        typo = str(rng.choice(typ_names, p=typ_p))
        slow = rng.uniform(1, 1 + 7 * omega) if rng.random() < omega else 1.0  # timing randomisation
        attacked = bool(arng.random() < attack_frac) and (zeta > 0 or n_dust > 0 or delay_mult != 1.0)
        dm = delay_mult if attacked else 1.0
        chain_nodes = []

        def dly(mean, use_slow=True):
            return (rng.exponential(mean) + 60) * (slow if use_slow else 1.0) * dm

        def mk_mid():
            if rng.random() < p_lowrisk:
                v = int(rng.choice(mule_pool)); lowrisk[v] = 1
                return v
            v = new_node(); chain_nodes.append(v)
            return v

        def exch():
            return int(ex0 + rng.choice(n_exchanges, p=ex_pop))

        def bridge():
            return int(br0 + rng.integers(n_bridges))

        A0 = new_node(); chain_nodes.append(A0)
        if rng.random() < 0.4:  # pre-warmed attacker account
            for _ in range(int(rng.integers(1, 5))):
                tw = t0 - rng.uniform(1, 20) * DAY
                add(int(rng.choice(N0, p=lam_p)), A0, TRANSFER, 0, 0, rng.lognormal(np.log(.2), 1), tw, ic=-2 - k)
        # gas funding of the attacker account: incident-related, but not part of the stolen value flow
        add(exch(), A0, WITHDRAW, 0, 0, rng.uniform(.05, .5), t0 - rng.uniform(600, 6 * 3600), ic=-2 - k)
        seed_eid = add(victim, A0, TRANSFER, asset, asset, X, t0, ic=k)
        path_nodes = [A0]
        gt_terms = []
        mimic_eids = []
        mimic_term = None

        # ---- adaptive attack 1: value-split mimicry branch (fast, fresh, value-conserving, first to move)
        Xm = X
        if attacked and zeta > 0:
            Xm = X * (1 - zeta)
            hD = int(arng.integers(1, 4))
            tm = t0 + arng.uniform(30, 120)
            cur, q = A0, X * zeta
            for _h in range(hD):
                nx = new_node(mim=1)
                mimic_eids.append(add(cur, nx, TRANSFER, asset, asset, q, tm, ic=k))
                tm += arng.uniform(30, 600); q *= arng.uniform(.998, 1.0); cur = nx
            mimic_term = add(cur, a_ex(), DEPOSIT, asset, asset, q, tm, ic=k)
            mimic_eids.append(mimic_term); gt_terms.append(mimic_term)

        def peel(start, amount, a, tt, L):
            cur = start
            for h in range(L):
                tt += dly(3 * 3600)
                p = rng.uniform(.02, .15)
                gt_terms.append(add(cur, exch(), DEPOSIT, a, a, amount * p, tt, ic=k))
                nxt = mk_mid(); path_nodes.append(nxt)
                tt += rng.uniform(5, 300) * dm
                amount = amount * (1 - p) * rng.uniform(.995, 1.0)
                add(cur, nxt, TRANSFER, a, a, amount, tt, ic=k)
                cur = nxt
            return cur, amount, tt

        def fan(start, amount, a, tt):
            m = int(rng.integers(4, 11))
            col = new_node(); chain_nodes.append(col)
            arrive = []
            for j in range(m):
                mu = mk_mid(); path_nodes.append(mu)
                tj = tt + dly(1800) - 30 * slow * dm
                aj = amount / m * rng.uniform(.9, 1.1)
                add(start, mu, TRANSFER, a, a, aj, tj, ic=k)
                tf = tj + dly(6 * 3600)
                add(mu, col, TRANSFER, a, a, aj * rng.uniform(.995, 1.0), tf, ic=k)
                arrive.append(tf)
            path_nodes.append(col)
            return col, amount * .997, max(arrive) + dly(2 * 3600, False)

        def swap_out(start, amount, a, tt):
            tt += dly(2 * 3600)
            b = 1 if a != 1 else 0
            dec = 0 if rng.random() < undecoded_swap_rate else 1
            nxt = mk_mid(); path_nodes.append(nxt)
            amt_b = amount * ASSET_PRICE[a] / ASSET_PRICE[b] * .997
            add(start, nxt, SWAP, a, b, amount, tt, dec=dec, ic=k)
            return nxt, amt_b, b, tt

        def cycle(start, amount, a, tt):
            cur = start
            for _h in range(int(rng.integers(2, 5))):
                tt += dly(2 * 3600)
                nxt = mk_mid(); path_nodes.append(nxt)
                amount *= rng.uniform(.995, 1.0)
                add(cur, nxt, TRANSFER, a, a, amount, tt, ic=k)
                cur = nxt
            tt += dly(2 * 3600); amount *= rng.uniform(.995, 1.0)
            add(cur, start, TRANSFER, a, a, amount, tt, ic=k)   # funds return to the origin
            return start, amount, tt

        def stack(start, amount, a, tt):
            col = new_node(); chain_nodes.append(col)
            m1 = int(rng.integers(2, 4)); w1 = rng.dirichlet(np.full(m1, 3.0))
            arrive = []
            for j in range(m1):
                u = mk_mid(); path_nodes.append(u)
                tj = tt + dly(1800); aj = amount * w1[j]
                add(start, u, TRANSFER, a, a, aj, tj, ic=k)
                m2 = int(rng.integers(2, 4)); w2 = rng.dirichlet(np.full(m2, 3.0))
                for i in range(m2):
                    v = mk_mid(); path_nodes.append(v)
                    ti = tj + dly(3600); ai = aj * w2[i] * rng.uniform(.995, 1.0)
                    add(u, v, TRANSFER, a, a, ai, ti, ic=k)
                    tf = ti + dly(3 * 3600)
                    add(v, col, TRANSFER, a, a, ai * rng.uniform(.995, 1.0), tf, ic=k)
                    arrive.append(tf)
            path_nodes.append(col)
            return col, amount * .99, max(arrive) + dly(3600, False)

        def gather_scatter(start, amount, a, tt):
            H = new_node(); chain_nodes.append(H)
            m = int(rng.integers(2, 4)); arrive = []
            for j in range(m):
                mu = mk_mid(); path_nodes.append(mu)
                tj = tt + dly(1800); aj = amount / m * rng.uniform(.9, 1.1)
                add(start, mu, TRANSFER, a, a, aj, tj, ic=k)
                tf = tj + dly(3 * 3600)
                add(mu, H, TRANSFER, a, a, aj * rng.uniform(.995, 1.0), tf, ic=k)
                arrive.append(tf)
            path_nodes.append(H)
            tt = max(arrive) + dly(3600, False)
            s = int(rng.integers(3, 6)); w = rng.dirichlet(np.ones(s)); w[int(rng.integers(s))] += 1.0; w /= w.sum()
            for j in range(s):
                tt += dly(1800, False)
                gt_terms.append(add(H, exch(), DEPOSIT, a, a, amount * .997 * w[j], tt, ic=k))
            return tt

        tt = t0
        if typo == "peel":
            end, amount, tt = peel(A0, Xm, asset, tt, int(rng.integers(3, 8)))
            tt += dly(3600, False)
            gt_terms.append(add(end, exch(), DEPOSIT, asset, asset, amount, tt, ic=k))
        elif typo == "fan":
            col, amount, tt = fan(A0, Xm, asset, tt)
            col2, amount, b, tt = swap_out(col, amount, asset, tt)
            tt += dly(3600, False)
            gt_terms.append(add(col2, bridge(), BRIDGE, b, b, amount, tt, ic=k))
        elif typo == "swap":
            n1, amount, b, tt = swap_out(A0, Xm, asset, tt)
            end, amount, tt = peel(n1, amount, b, tt, int(rng.integers(1, 4)))
            tt += dly(3600, False)
            gt_terms.append(add(end, bridge(), BRIDGE, b, b, amount, tt, ic=k))
        elif typo == "mixed":
            end, amount, tt = peel(A0, Xm, asset, tt, int(rng.integers(2, 4)))
            col, amount, tt = fan(end, amount, asset, tt)
            tt += dly(3600, False)
            gt_terms.append(add(col, exch(), DEPOSIT, asset, asset, amount, tt, ic=k))
        elif typo == "cycle":
            end, amount, tt = cycle(A0, Xm, asset, tt)
            tt += dly(3600, False)
            gt_terms.append(add(end, exch(), DEPOSIT, asset, asset, amount, tt, ic=k))
        elif typo == "stack":
            col, amount, tt = stack(A0, Xm, asset, tt)
            if rng.random() < 0.6:
                gt_terms.append(add(col, bridge(), BRIDGE, asset, asset, amount, tt, ic=k))
            else:
                gt_terms.append(add(col, exch(), DEPOSIT, asset, asset, amount, tt, ic=k))
        elif typo == "gather":
            tt = gather_scatter(A0, Xm, asset, tt)
        else:
            raise ValueError(typo)
        t_end = tt
        # commingling: low-risk mules carry their own high-value business flows
        for v in set(path_nodes):
            if lowrisk[v] and rng.random() < omega:
                if (v, k) not in last_in: continue
                tin, a_, ai_ = last_in[(v, k)]
                qin = a_ * ASSET_PRICE[ai_]
                for _ in range(int(rng.integers(3, 9))):
                    qc = qin * rng.uniform(0.3, 1.5); ac = int(rng.choice([0, 1, 2]))
                    add(int(rng.choice(N0, p=lam_p)), v, TRANSFER, ac, ac, qc / ASSET_PRICE[ac], tin - rng.uniform(0.1, 20) * DAY, ic=-2 - k)
                    tc = tin + rng.uniform(-0.5, 2) * DAY
                    add(v, int(rng.choice(N0, p=lam_p)), TRANSFER, ac, ac, qc / ASSET_PRICE[ac] * rng.uniform(.9, 1.0), tc, ic=-2 - k)
        # failed attempt (attempted action, non-traversable)
        if rng.random() < 0.3:
            v = path_nodes[int(rng.integers(len(path_nodes)))]
            add(v, bridge(), BRIDGE, asset, asset, X * .5, rng.uniform(t0, t_end), st=0, ic=-2 - k)
        # cover activity of fresh attacker accounts
        for v in chain_nodes:
            for _ in range(rng.poisson(cover_tx)):
                add(v, int(rng.choice(N0, p=lam_p)), TRANSFER, 0, 0, rng.lognormal(np.log(.05), 1), rng.uniform(t0, t0 + 7 * DAY), ic=-2 - k)
        # adversarial decoys
        for _ in range(n_decoys):
            v = path_nodes[int(rng.integers(len(path_nodes)))]
            td = rng.uniform(t0, t_end + 1)
            r = rng.random()
            if r < 0.45:  # dust spray
                add(v, int(rng.choice(N0, p=lam_p)), TRANSFER, asset, asset, X * rng.uniform(1e-5, 1e-3), td, ic=-2 - k)
            elif r < 0.85:  # bait chain through sybils ending at cash-out
                s = new_node(syb=1)
                q = X * rng.uniform(.005, .03)
                add(v, s, TRANSFER, asset, asset, q, td, ic=-2 - k)
                cur = s
                for _h in range(int(rng.integers(1, 4))):
                    td += rng.exponential(1800) + 30
                    nx = new_node(syb=1)
                    q *= rng.uniform(.97, 1.0)
                    add(cur, nx, TRANSFER, asset, asset, q, td, ic=-2 - k)
                    cur = nx
                td += rng.exponential(1800) + 30
                add(cur, exch(), DEPOSIT, asset, asset, q, td, ic=-2 - k)
            else:  # small direct hub interaction
                add(v, exch(), DEPOSIT, asset, asset, X * rng.uniform(1e-3, 1e-2), td, ic=-2 - k)
        # ---- adaptive attack 2: scan-budget exhaustion. Every route account emits n_dust dust records
        #      after receiving stolen funds and before forwarding them.
        if attacked and n_dust > 0:
            gt_idx = [e_ for e_ in range(seed_eid, len(ev['src'])) if ev['inc'][e_] == k]
            for e_in in gt_idx:
                v = ev['dst'][e_in]
                if v >= N0 and node_kind[v] != ACCOUNT:
                    continue
                if mimic[v]:
                    continue
                t_in = ev['t'][e_in]
                outs = [ev['t'][e_] for e_ in gt_idx if ev['src'][e_] == v and ev['t'][e_] > t_in]
                if not outs:
                    continue
                t_out = min(outs)
                for _ in range(n_dust):
                    add(v, a_acct(), TRANSFER, asset, asset, X * arng.uniform(1e-7, 1e-5),
                        t_in + (t_out - t_in) * arng.uniform(0.001, 0.999), ic=-2 - k)
        incidents.append(dict(id=k, typology=typo, seed_eid=seed_eid, A0=A0, t0=t0, t_end=t_end,
                              terms=gt_terms, asset=asset, usd=usd0, attacked=attacked,
                              mimic_eids=mimic_eids, mimic_term=mimic_term))

    # behavioural camouflage of attacker-controlled accounts (mimicry-branch accounts are fresh and fast).
    # Camouflage records are labelled with their incident (inc <= -2): they are not evidence, and they count
    # towards the decoy share of a returned record set.
    for v in range(n_static, len(node_kind)):
        if label[v] == 1 and not mimic[v] and rng.random() < camo:
            tc = last_t.get(v)
            tc = tc if tc is not None else rng.uniform(0, T)
            ic_ = -2 - node_inc[v]
            for _ in range(int(rng.integers(3, 13))):
                tx_ = float(np.clip(tc + rng.normal(0, 7 * DAY), 0, T - 1))
                r_ = rng.random()
                if r_ < .25:
                    add(int(ex0 + rng.choice(n_exchanges, p=ex_pop)), v, WITHDRAW, 0, 0, rng.lognormal(np.log(.3), 1), tx_, ic=ic_)
                elif r_ < .45:
                    add(v, int(ct0 + rng.choice(n_contracts, p=ct_pop)), CALL, -1, -1, 0.0, tx_, st=int(rng.random() > .05), ic=ic_)
                elif r_ < .6:
                    b_ = int(rng.integers(0, 5)); add(v, v, SWAP, 0, b_ if b_ else 1, rng.lognormal(np.log(.2), 1), tx_, ic=ic_)
                elif r_ < .8:
                    add(int(rng.choice(N0, p=lam_p)), v, TRANSFER, 1, 1, rng.lognormal(np.log(300), 1.5), tx_, ic=ic_)
                else:
                    add(v, int(rng.choice(N0, p=lam_p)), TRANSFER, 1, 1, rng.lognormal(np.log(300), 1.5), tx_, ic=ic_)
    # finalize: sort by time -> execution order key
    L = Ledger()
    t_arr = np.array(ev['t'])
    order = np.argsort(t_arr, kind='stable')
    remap = np.empty(len(order), np.int64); remap[order] = np.arange(len(order))
    for key in ev:
        arr = np.array(ev[key])
        setattr(L, key, arr[order])
    L.amt = np.maximum(L.amt, 0)
    L.base = np.round(L.amt * 1e6).astype(np.int64)  # integer base units
    L.usd = np.where(L.a_in >= 0, L.amt * ASSET_PRICE[np.maximum(L.a_in, 0)], 0.0)
    L.block = (L.t // 12).astype(np.int64)
    L.ord = np.arange(len(order))
    L.M = len(order)
    L.N = len(node_kind)
    L.kind = np.array(node_kind)
    L.label = np.array(label)
    L.lowrisk = np.array(lowrisk)
    L.sybil = np.array(sybil)
    L.mimic = np.array(mimic)
    L.comm = np.array(comm_l)
    L.T = T
    for inc_ in incidents:
        inc_['seed_eid'] = int(remap[inc_['seed_eid']])
        inc_['terms'] = [int(remap[e]) for e in inc_['terms']]
        inc_['mimic_eids'] = [int(remap[e]) for e in inc_['mimic_eids']]
        inc_['mimic_term'] = None if inc_['mimic_term'] is None else int(remap[inc_['mimic_term']])
        inc_['gt'] = set(np.flatnonzero(L.inc == inc_['id']).tolist())
        inc_['t_seed'] = float(L.t[inc_['seed_eid']])
        # primary cash-out: the ground-truth exit record that carries the largest value
        inc_['primary'] = int(max(inc_['terms'], key=lambda e: L.usd[e]))
        inc_['final'] = int(max(inc_['terms'], key=lambda e: L.ord[e]))
        inc_['term_usd'] = {int(e): float(L.usd[e]) for e in inc_['terms']}
    L.incidents = incidents
    L.n_static = n_static
    build_index(L)
    return L


def build_index(L):
    """CSR out-adjacency sorted by execution order; value-banded index for material-first scans."""
    o = np.lexsort((L.ord, L.src))
    L.out_eids = o
    L.out_ptr = np.zeros(L.N + 1, np.int64)
    np.add.at(L.out_ptr, L.src + 1, 1)
    L.out_ptr = np.cumsum(L.out_ptr)
    L.out_ord = L.ord[o]
    L.outdeg = np.diff(L.out_ptr)
    L.indeg = np.bincount(L.dst, minlength=L.N)
    L.traversable = (L.status == 1) & (L.typ != CALL) & (L.amt > 0)
    L.terminal_type = (L.typ == DEPOSIT) | (L.typ == BRIDGE)
    build_band_index(L)


def build_band_index(L):
    """Candidate indexes over the traversable (committed, value-carrying) out-records of every account:
    (1) execution order (L.tout_*), used by execution-order scans and the material-first fallback, and
    (2) value bands (factor 2), each band in execution order; L.bseg[v] lists (band, start, end), highest band first.
    Failed calls and value-free records are not indexed, so they can neither be collected nor inflate the number of
    records a scan reads (Proposition 1, Theorem 2)."""
    tr = np.flatnonzero(L.traversable)
    o1 = tr[np.lexsort((L.ord[tr], L.src[tr]))]
    L.tout_eids = o1
    L.tout_ptr = np.zeros(L.N + 1, np.int64)
    np.add.at(L.tout_ptr, L.src[o1] + 1, 1)
    L.tout_ptr = np.cumsum(L.tout_ptr)
    L.tout_ord = L.ord[o1]
    band = np.floor(np.log2(np.maximum(L.usd[tr], 1e-12))).astype(np.int64)
    o = np.lexsort((L.ord[tr], -band, L.src[tr]))
    L.b_eids = tr[o]; L.b_ord = L.ord[tr][o]; L.b_band = band[o]; L.b_src = L.src[tr][o]
    key_change = np.flatnonzero((np.diff(L.b_src) != 0) | (np.diff(L.b_band) != 0)) + 1
    starts = np.r_[0, key_change]; ends = np.r_[key_change, len(o)]
    bseg = {}
    for s, e in zip(starts.tolist(), ends.tolist()):
        bseg.setdefault(int(L.b_src[s]), []).append((int(L.b_band[s]), s, e))
    L.bseg = bseg

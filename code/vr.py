"""Value Reconciliation (VR): BETA's second evidence method, beside the Temporal Reasoning Graph (trg.py).

TRG searches for the best chains.  VR instead follows the stolen value account by account, in execution order, until every
unit is traced to a record, held, cashed out or listed as unresolved.  It uses the order of records and their values, never the
waiting time between them, so slowing the hops down does not change its result while the route stays inside the window.

  trace(ctx, seed, rule)    event-driven attribution under one splitting rule ('lifo' or 'haircut').  It reads only the records
                            of the accounts it opens.  A share below EPS of the stolen value opens no account, an account with
                            more than R_MAX records in the window is not opened, and at most M_MAX accounts are opened;
                            the value that stops for one of these reasons is reported as unresolved.
                            A theft paid out in parts is queried with the list of its records, all to one address.
  attribute(ctx, seed)      runs both rules; the attributed value of a record is the larger of its two values
  evidence, rank_cashouts   the evidence set, and BETA's ranking of the cash-outs from TRG's chains and VR's values
  bounds(ctx, A)            for every cash-out, the least and the most stolen value it can have received under ANY splitting rule
                            that agrees with the ledger (time-respecting maximum flow), and the certificate built on them

All settings were fixed on another window of real Ethereum (exp_dev_vr.py) before any result of the paper was computed."""
import bisect, heapq
from collections import defaultdict
import numpy as np
from ledger import ACCOUNT, DAY
import baselines, trg

EPS, R_MAX, M_MAX = 0.005, 4096, 512         # opening threshold (share of the stolen value), records per account, accounts
TAU = 0.03                                   # materiality of evidence: TRG's delta, applied to the stolen value
GAMMA_V = 0.95                               # cash-outs within 5% of the largest attributed value keep TRG's order
RULES = ('lifo', 'haircut')


def _in_index(ctx):
    """In-record index of the snapshot (real_lean has one; ledger.build_index does not)."""
    if not hasattr(ctx, 'tin_ptr'):
        L = ctx.L
        tr = np.flatnonzero(L.traversable)
        o = tr[np.argsort(L.dst[tr], kind='stable')]
        ptr = np.zeros(L.N + 1, np.int64); np.cumsum(np.bincount(L.dst[tr], minlength=L.N), out=ptr[1:])
        ctx.tin_ptr, ctx.tin_eids = ptr.tolist(), o.tolist()
        ctx.tout_ptr_l, ctx.tout_eids_l = ctx.tout_ptr.tolist(), ctx.tout_eids.tolist()
    if hasattr(ctx, 'tout_ptr_l'):
        return ctx.tin_ptr, ctx.tin_eids, ctx.tout_ptr_l, ctx.tout_eids_l
    return ctx.tin_ptr, ctx.tin_eids, ctx.tout_ptr, ctx.tout_eids


def _span(ctx, seed):
    """First record of the 30 days before the theft, and the end of the window (as for the taint baselines)."""
    return int(np.searchsorted(ctx.L.t, ctx.t[seed] - 30 * DAY)), baselines._window(ctx, seed)[1]


def _seeds(ctx, seed):
    """The theft records in execution order (one record, or several into the same account) and their total value."""
    S = [seed] if isinstance(seed, (int, np.integer)) else sorted(set(seed))
    assert len({ctx.dst[e] for e in S}) == 1
    return S, sum(ctx.usd[e] for e in S)


def _opening(ctx, v):
    p0 = getattr(ctx.L, 'prior0', None)      # real ledger: inflow of the 28 days before the loaded window
    return 0.0 if p0 is None else float(p0[v])


class Trace:
    __slots__ = ('val', 'terms', 'unresolved', 'opened', 'reads')


def trace(ctx, seed, rule='lifo', eps=EPS, r_max=R_MAX, m_max=M_MAX):
    usd, dst, kind, term = ctx.usd, ctx.dst, ctx.kind, ctx.term
    ip, ie, op, oe = _in_index(ctx)
    S, V = _seeds(ctx, seed); seed = S[0]
    lo, hi = _span(ctx, seed)
    th = eps * V
    R = Trace(); R.val, R.terms, R.unresolved, R.opened, R.reads = {}, {}, 0.0, {}, 0
    st, cin, cout, part, heap = {}, {}, {}, {e: usd[e] for e in S[1:]}, []

    def size(v):
        a = bisect.bisect_left(oe, lo, op[v], op[v + 1]); c = bisect.bisect_left(ie, lo, ip[v], ip[v + 1])
        return bisect.bisect_left(oe, hi, a, op[v + 1]) - a + bisect.bisect_left(ie, hi, c, ip[v + 1]) - c

    def open_(v, e, x):
        """Open v at record e, which brings the stolen value x.  Lots are [value, stolen part], oldest first."""
        b = _opening(ctx, v)
        i, iend = bisect.bisect_left(ie, lo, ip[v], ip[v + 1]), ip[v + 1]
        j, jend = bisect.bisect_left(oe, lo, op[v], op[v + 1]), op[v + 1]
        while True:                                                 # replay v's own records before e
            ei = ie[i] if i < iend else hi; ej = oe[j] if j < jend else hi
            if min(ei, ej) >= e:
                break
            if ei < ej:
                b += usd[ei]; i += 1
            else:
                b = max(b - usd[ej], 0.0); j += 1
            R.reads += 1
        st[v] = ([[b, 0.0]] if b > 0 else []) + [[usd[e], x]]
        if j < jend and oe[j] == e:                                 # a swap of v with itself: the outflow is already spent
            j += 1
        cin[v] = i + 1; cout[v] = j; R.opened[v] = e; R.reads += 1
        if j < jend and oe[j] < hi:
            heapq.heappush(heap, (oe[j], v))

    open_(dst[seed], seed, usd[seed])
    while heap:
        e, s = heapq.heappop(heap)
        j = cout[s] + 1; cout[s] = j
        if j < op[s + 1] and oe[j] < hi:
            heapq.heappush(heap, (oe[j], s))
        q, i, iend = st[s], cin[s], ip[s + 1]
        while i < iend and ie[i] < e:                               # inflows since the last outflow
            y = ie[i]; q.append([usd[y], part.pop(y, 0.0)]); i += 1; R.reads += 1
        cin[s] = i; R.reads += 1
        u, d, x = usd[e], dst[e], 0.0
        if rule == 'lifo':                                          # the last inflow leaves first
            rem = u
            while rem > 1e-9 and q:
                lot = q[-1]; k = min(lot[0], rem); y = lot[1] * k / lot[0] if lot[0] > 0 else 0.0
                x += y; rem -= k; lot[0] -= k; lot[1] -= y
                if lot[0] <= 1e-9:
                    q.pop()
        else:                                                       # haircut: in proportion to the stolen share of the balance
            tot, tnt = sum(l[0] for l in q), sum(l[1] for l in q)
            x = tnt * min(1.0, u / max(tot, u, 1e-9))
            st[s] = [[tot - u, tnt - x]] if tot - u > 1e-9 else []
        if x <= 1e-9:
            continue
        R.val[e] = x
        if term[e]:
            R.terms[e] = x
        if kind[d] != ACCOUNT:
            continue
        if d in st:
            part[e] = x
        elif x < th or len(st) >= m_max or size(d) > r_max:
            R.unresolved += x
        else:
            open_(d, e, x)
    return R


class Attribution:
    __slots__ = ('seed', 'seeds', 'V', 'val', 'terms', 'unresolved', 'opened', 'reads', 'by_rule')


def attribute(ctx, seed, rules=RULES, **kw):
    A = Attribution(); T = [trace(ctx, seed, r, **kw) for r in rules]
    A.seeds, A.V = _seeds(ctx, seed); A.seed, A.by_rule = A.seeds[0], dict(zip(rules, T))
    join = lambda f: {e: max(f(t).get(e, 0.0) for t in T) for e in set().union(*[f(t) for t in T])}
    A.val, A.terms = join(lambda t: t.val), join(lambda t: t.terms)
    A.unresolved = max(t.unresolved for t in T); A.reads = sum(t.reads for t in T)
    A.opened = {}
    for t in T:
        for v, e in t.opened.items():
            A.opened[v] = min(e, A.opened.get(v, e))
    return A


def evidence(A, tau=TAU, n=None):
    """Records with an attributed value of at least tau of the stolen value, or the n records with the most."""
    if n is None:
        return {e for e, x in A.val.items() if x >= tau * A.V}
    return {e for e, _ in sorted(A.val.items(), key=lambda z: (-z[1], z[0]))[:n]}


def rank_cashouts(ctx, P, A, gamma=GAMMA_V):
    """Cash-outs within gamma of the largest attributed value first, in TRG's guarded order (those that TRG did not return after
    them, by value); then the others by value.  If VR finds no cash-out, TRG's ranking stands."""
    T = trg.rank_terminals(ctx, P, 1.0) if P else []
    if not A.terms:
        return T
    m = max(A.terms.values()); by_val = sorted(A.terms, key=lambda e: (-A.terms[e], e))
    lead = [e for e in T if A.terms.get(e, 0.0) >= gamma * m]
    seen = set(lead)
    return lead + [e for e in by_val if e not in seen] + [e for e in T if e not in A.terms]


# ------------------------------------------------------------------------------------------------- rule-free bounds
def bounds(ctx, A, tops=3):
    """Least and most stolen value of the `tops` leading cash-outs and the certificate, over all splitting rules.

    Time-expanded network of the opened accounts: a chain of nodes per account, one per record; the arc from one node to the
    next holds at most the account's balance at that time, and a record carries at most its value.  Records to an account
    that VR did not open, or to a contract, end in one 'unresolved' sink; its flow is counted in the upper bound of every
    cash-out.  Balances start from the largest of the known prior inflow and the smallest value that keeps the
    account's own records feasible; a larger opening balance only loosens the bounds."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow
    usd, src, dst, term = ctx.usd, ctx.src, ctx.dst, ctx.term
    ip, ie, op, oe = _in_index(ctx)
    lo, hi = _span(ctx, A.seed)
    recs, bal, start = set(), {}, set(A.seeds)
    for v in A.opened:
        a, b = bisect.bisect_left(ie, lo, ip[v], ip[v + 1]), bisect.bisect_left(ie, hi, ip[v], ip[v + 1])
        c, d = bisect.bisect_left(oe, lo, op[v], op[v + 1]), bisect.bisect_left(oe, hi, op[v], op[v + 1])
        I, O = list(ie[a:b]), list(oe[c:d])
        run = low = 0.0
        for e, s in sorted([(e, 1) for e in O] + [(e, 2) for e in I]):
            run += usd[e] if s == 2 else -usd[e]; low = min(low, run)
        bal[v] = max(_opening(ctx, v), -low)
        recs.update(I); recs.update(O)
    arcs, sinks, last, n = [], [], {}, 2
    for e in sorted(recs):
        s, d, u = src[e], dst[e], usd[e]
        if s in bal:
            bal[s] = max(bal[s] - u, 0.0)
        fn = last.get(s)
        if fn is not None:                                          # s keeps the rest
            arcs.append((fn, n, bal[s])); last[s] = n; n += 1
        if d in bal:
            old = bal[d]; bal[d] += u
            if e in start or fn is not None or d in last:
                if d in last:
                    arcs.append((last[d], n, old))
                if e in start:
                    arcs.append((0, n, u))
                elif fn is not None:
                    arcs.append((fn, n, u))
                last[d] = n; n += 1
        elif fn is not None:
            sinks.append((fn, e if term[e] else -1, u))
    hold = [(k, bal[v]) for v, k in last.items()]
    K = 2 ** 29 / A.V
    base = defaultdict(float)
    for a, b, c in arcs:
        base[a, b] += c

    def flow(ok, held):
        d = defaultdict(float, base)
        for a, e, c in sinks:
            if ok(e): d[a, 1] += c
        if held:
            for a, c in hold: d[a, 1] += c
        k = np.array(list(d), np.int64); c = np.minimum(np.ceil(np.array(list(d.values())) * K), 2 ** 29).astype(np.int32)
        return min(maximum_flow(csr_matrix((c, (k[:, 0], k[:, 1])), shape=(n, n)), 0, 1).flow_value / K, A.V)
    outs = sorted({e for _, e, _ in sinks if e != -1}, key=lambda e: (-A.terms.get(e, 0.0), e))
    cap = {}
    for a, e, c in sinks:
        if e != -1: cap[e] = c
    W = flow(lambda e: e == -1, False)                              # value that may leave to unopened nodes
    # most value of e: its own flow plus everything unresolved, at most the record's value plus nothing if all is resolved
    up = {e: min(cap[e], flow(lambda y, e=e: y == e or y == -1, False)) for e in outs[:tops]}
    low = {e: max(0.0, A.V - flow(lambda y, e=e: y != e, True)) for e in outs[:tops]}
    cert = None
    if outs:
        e0 = max(outs[:tops], key=lambda e: low[e])
        rest = max([min(cap[y], up.get(y, A.V)) for y in outs if y != e0] + [0.0])
        if low[e0] > max(rest, W):
            cert = e0
    return dict(low=low, up=up, cert=cert, unresolved=W, n_nodes=n, n_outs=len(outs))

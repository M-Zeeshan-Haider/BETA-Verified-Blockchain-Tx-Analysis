"""Taint-propagation and PageRank baselines for evidence recovery.

Every method returns (record set of size n, ranked terminal records, records scanned).
Taint policies process every value-carrying record in the query window [t_seed, t_seed + W]
(Moser et al. 2014; Anderson et al. FIFO).  Balances are approximated by the 30-day inflow before the
seed plus in-window inflows minus outflows, since the ledger exposes no balance state (on the real Ethereum window,
the 30 days reach back before the loaded records, and the inflow of the 28 days before it is added); an outflow larger
than the tracked balance reveals funds held earlier, which are treated as clean.
TTR is a TRacer-style temporal personalized PageRank (Wu et al. 2023): residual mass travels only
along out-records executed after the record that delivered it, split in proportion to value,
with local push.  APPR is the static value-weighted push of Andersen et al. on the same window.
TTR and APPR read accounts' committed, value-carrying out-records through the same execution-order index as TRG.
"""
import heapq
from collections import deque, defaultdict
import numpy as np
from ledger import ACCOUNT, DAY


def _window(ctx, seed):
    L = ctx.L
    t_max = ctx.t[seed] + ctx.window
    hi = int(np.searchsorted(L.t, t_max, side='right'))
    return seed + 1, hi


def _n_processed(ctx, lo, hi):
    """Records a taint pass processes: every committed, value-carrying record in the window."""
    return int(np.count_nonzero(ctx.L.traversable[lo:hi]))


def _prior(ctx, seed):
    L = ctx.L
    lo_p = int(np.searchsorted(L.t, ctx.t[seed] - 30 * DAY))
    m = L.traversable[lo_p:seed]
    pm = np.bincount(L.dst[lo_p:seed][m], L.usd[lo_p:seed][m], L.N)
    p0 = getattr(L, 'prior0', None)          # real ledger: inflow of the 28 days before the loaded window
    return pm if p0 is None else pm + p0


def _finish(scores, ctx, n_edges):
    scores.sort(reverse=True)
    edges = {e for _, e in scores[:n_edges]}
    terms, seen = [], set()
    for _, e in scores:
        if ctx.term[e] and e not in seen:
            seen.add(e); terms.append(e)
    return edges, terms


def haircut(ctx, seed, n_edges):
    """Haircut taint: an outflow carries taint in proportion to the tainted share of the sender's balance."""
    lo, hi = _window(ctx, seed)
    pm = _prior(ctx, seed)
    src, dst, usd, trav, kind = ctx.src, ctx.dst, ctx.usd, ctx.trav, ctx.kind
    v0 = dst[seed]
    bal = {v0: pm[v0] + usd[seed]}; tb = {v0: usd[seed]}
    out = []
    for e in range(lo, hi):
        if not trav[e]:
            continue
        s, d, u = src[e], dst[e], usd[e]
        amt = 0.0
        if s in tb:
            # an outflow larger than the tracked balance reveals funds held before the window: treat them as clean
            b = max(bal.get(s, pm[s]), u)
            frac = min(1.0, tb[s] / b) if b > 1e-9 else 1.0
            amt = u * frac
            tb[s] = max(tb[s] - amt, 0.0)
            if amt > 1e-6:
                out.append((amt, e))
        bal[s] = max(bal.get(s, pm[s]) - u, 0.0)
        if kind[d] == ACCOUNT:
            bal[d] = bal.get(d, pm[d]) + u
            if amt > 1e-6:
                tb[d] = tb.get(d, 0.0) + amt
    edges, terms = _finish(out, ctx, n_edges)
    return edges, terms, _n_processed(ctx, lo, hi)


def poison(ctx, seed, n_edges):
    """Poison taint: every outflow of a tainted account is tainted in full."""
    lo, hi = _window(ctx, seed)
    src, dst, usd, trav, kind = ctx.src, ctx.dst, ctx.usd, ctx.trav, ctx.kind
    tainted = {dst[seed]}
    out = []
    for e in range(lo, hi):
        if not trav[e]:
            continue
        if src[e] in tainted:
            out.append((usd[e], e))
            if kind[dst[e]] == ACCOUNT:
                tainted.add(dst[e])
    edges, terms = _finish(out, ctx, n_edges)
    return edges, terms, _n_processed(ctx, lo, hi)


def fifo(ctx, seed, n_edges):
    """FIFO taint (first in, first out): outflows consume the sender's lots in arrival order, the balance
    held before the theft first."""
    lo, hi = _window(ctx, seed)
    pm = _prior(ctx, seed)
    src, dst, usd, trav, kind = ctx.src, ctx.dst, ctx.usd, ctx.trav, ctx.kind
    v0 = dst[seed]
    Q = {v0: deque([[pm[v0], 0.0], [usd[seed], 1.0]])}
    bal = {}
    out = []
    for e in range(lo, hi):
        if not trav[e]:
            continue
        s, d, u = src[e], dst[e], usd[e]
        tv = 0.0
        if s in Q:
            q = Q[s]; rem = u
            while rem > 1e-12 and q:
                lot = q[0]; take = min(lot[0], rem)
                tv += take * lot[1]; lot[0] -= take; rem -= take
                if lot[0] <= 1e-12:
                    q.popleft()
            if tv > 1e-6:
                out.append((tv, e))
        else:
            bal[s] = bal.get(s, pm[s]) - u
        if kind[d] == ACCOUNT:
            if d in Q:
                Q[d].append([u, tv / u if u > 0 else 0.0])
            elif tv > 1e-6:
                Q[d] = deque([[max(bal.get(d, pm[d]), 0.0), 0.0], [u, tv / u]])
            else:
                bal[d] = bal.get(d, pm[d]) + u
    edges, terms = _finish(out, ctx, n_edges)
    return edges, terms, _n_processed(ctx, lo, hi)


def ttr(ctx, seed, n_edges, alpha=0.15, eps=1e-3):
    """TRacer-style temporal personalized PageRank with local push (forward tracing tendency)."""
    t_max = ctx.t[seed] + ctx.window
    dst, usd, trav, kind, tt = ctx.dst, ctx.usd, ctx.trav, ctx.kind, ctx.t
    resid = {seed: 1.0}
    heap = [(-1.0, seed)]
    mass = defaultdict(float)
    scanned = 0
    while heap:
        _, e_in = heapq.heappop(heap)
        r = resid.pop(e_in, 0.0)
        if r < eps:
            continue
        v = dst[e_in]
        if kind[v] != ACCOUNT:
            continue
        a, b = ctx.tout_ptr[v], ctx.tout_ptr[v + 1]
        i = a + int(np.searchsorted(ctx.tout_ord[a:b], e_in, side='right'))
        outs = []
        while i < b:
            e = int(ctx.tout_eids[i]); i += 1; scanned += 1
            if tt[e] > t_max:
                break
            if trav[e]:
                outs.append(e)
        if not outs:
            continue
        tot = sum(usd[e] for e in outs)
        if tot <= 0:
            continue
        for e in outs:
            share = (1 - alpha) * r * usd[e] / tot
            mass[e] += share
            if share >= eps and kind[dst[e]] == ACCOUNT:
                resid[e] = resid.get(e, 0.0) + share
                heapq.heappush(heap, (-resid[e], e))
    edges, terms = _finish([(m, e) for e, m in mass.items()], ctx, n_edges)
    return edges, terms, scanned


def appr(ctx, seed, n_edges, alpha=0.15, eps=1e-3):
    """Static value-weighted approximate personalized PageRank (local push) on the window's records;
    execution order is ignored."""
    lo, hi = _window(ctx, seed)
    dst, usd, trav, kind = ctx.dst, ctx.usd, ctx.trav, ctx.kind
    v0 = dst[seed]
    resid = defaultdict(float); resid[v0] = 1.0
    queue = deque([v0]); mass = defaultdict(float); scanned = 0
    while queue:
        v = queue.popleft()
        r = resid[v]
        if r < eps:
            continue
        resid[v] = 0.0
        a, b = ctx.tout_ptr[v], ctx.tout_ptr[v + 1]
        i = a + int(np.searchsorted(ctx.tout_ord[a:b], seed, side='right'))
        outs = []
        while i < b:
            e = int(ctx.tout_eids[i]); i += 1; scanned += 1
            if e >= hi:
                break
            if trav[e]:
                outs.append(e)
        if not outs:
            continue
        tot = sum(usd[e] for e in outs)
        if tot <= 0:
            continue
        for e in outs:
            share = (1 - alpha) * r * usd[e] / tot
            mass[e] += share
            d = dst[e]
            if kind[d] == ACCOUNT:
                before = resid[d]
                resid[d] += share
                if before < eps <= resid[d]:
                    queue.append(d)
    edges, terms = _finish([(m, e) for e, m in mass.items()], ctx, n_edges)
    return edges, terms, scanned

"""Temporal Reasoning Graph (TRG): bounded admissible chain search, chain scoring, weight learning,
terminal attribution and the exact enumeration oracle.

Two candidate generators are implemented:
  'chrono'   : the chronologically next d out-records of the current account (original design);
  'material' : material-first scan over a value-banded index (bands of factor 2).  Bands at or above
               floor(log2(delta * value(previous hop))) are read from the highest band down, each band in
               execution order, up to d records; sub-threshold records are used only if no material
               record exists.  Dust cannot displace a material record from the scan budget.
"""
import bisect, heapq, math
from collections import defaultdict, deque
import numpy as np
from ledger import SWAP, ACCOUNT, DAY

COMP = ["I", "T", "B", "R", "C"]


class Ctx:
    """Per-snapshot cached arrays as python lists for fast scalar access."""

    def __init__(self, L, risk, emb, eta=DAY, window=7 * DAY, scan='material', delta=0.01, kappa=1.0,
                 rho0=0.25, rho_max=20.0):
        self.L = L
        self.src = L.src.tolist(); self.dst = L.dst.tolist(); self.typ = L.typ.tolist()
        self.a_in = L.a_in.tolist(); self.a_out = L.a_out.tolist(); self.usd = L.usd.tolist()
        self.t = L.t.tolist(); self.dec = L.decoded.tolist()
        self.trav = L.traversable.tolist(); self.term = L.terminal_type.tolist()
        self.out_ptr = L.out_ptr; self.out_eids = L.out_eids; self.out_ord = L.out_ord
        # execution-order index of traversable out-records (failed calls and value-free records are not indexed)
        self.tout_ptr = L.tout_ptr; self.tout_eids = L.tout_eids; self.tout_ord = L.tout_ord
        self.kind = L.kind.tolist()
        self.spec = (1.0 / np.log2(2 + L.outdeg)).tolist()
        self.risk = np.asarray(risk).tolist()
        e = np.asarray(emb, float); e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        self.emb = e
        self.eta, self.window = eta, window
        self.scan, self.delta, self.kappa = scan, delta, kappa
        self.rho0, self.rho_max = rho0, rho_max
        self.scanned = 0
        if scan == 'material':
            self.b_eids = L.b_eids.tolist(); self.b_ord = L.b_ord.tolist(); self.bseg = L.bseg

    # ------------------------------------------------------------------ candidate generation
    def candidates(self, v, last_ord, t_max, d, prev_usd=None):
        if self.scan == 'material' and prev_usd is not None:
            return self._material(v, last_ord, t_max, d, self.delta * prev_usd)
        return self._chrono(v, last_ord, t_max, d)

    def _chrono(self, v, last_ord, t_max, d):
        """First d traversable out-records of v after last_ord (execution order), within the window.
        Reads at most d + 1 records (one past the window)."""
        a, b = self.tout_ptr[v], self.tout_ptr[v + 1]
        if a == b:
            return []
        i = a + int(np.searchsorted(self.tout_ord[a:b], last_ord, side='right'))
        out = []
        j = i
        while j < b and len(out) < d:
            e = int(self.tout_eids[j]); j += 1
            self.scanned += 1
            if self.t[e] > t_max:
                break
            out.append(e)
        return out

    def _material(self, v, last_ord, t_max, d, theta):
        """Bands at or above floor(log2(theta)) are material (every record in them is worth at least
        theta/2); they are read from the highest band down, each in execution order, so a record is read
        only after records of higher bands and earlier records of its own band."""
        segs = self.bseg.get(v)
        if not segs:
            return []
        b_min = math.floor(math.log2(max(theta, 1e-12)))
        out = []
        for band, s, e in segs:                      # highest value band first
            if band < b_min:
                break
            i = bisect.bisect_right(self.b_ord, last_ord, s, e)
            while i < e:
                eid = self.b_eids[i]; i += 1
                self.scanned += 1
                if self.t[eid] > t_max:
                    break
                out.append(eid)
                if len(out) >= d:
                    return out
        if not out:                                  # graceful fallback: nothing material in the window
            return self._chrono(v, last_ord, t_max, d)
        return out


class Path:
    __slots__ = ("eids", "eset", "sI", "nI", "sB", "nB", "sR", "mR", "nR", "t0", "tl", "v", "asset", "assoc", "sT",
                 "u0", "closed", "comp", "score", "last_usd", "last_ord", "seed_node", "bn")


def _hop_b(ctx, prev, e, assoc_prev):
    """Value/behaviour consistency of extending prev by e."""
    r = ctx.usd[e] / max(ctx.usd[prev], 1e-9)
    if r < ctx.rho0:
        c = r / ctx.rho0
    elif r > ctx.rho_max:
        c = ctx.rho_max / r
    else:
        c = 1.0
    assoc = assoc_prev
    if ctx.typ[prev] == SWAP and not ctx.dec[prev]:
        c *= 0.5; assoc = True
    elif ctx.a_in[e] != ctx.a_out[prev]:
        c *= 0.1; assoc = True
    return c, assoc


def init_path(ctx, seed):
    p = Path()
    v = ctx.dst[seed]
    p.eids = (seed,); p.eset = {seed}
    p.sI = ctx.spec[v]; p.nI = 1; p.sB = 0.0; p.nB = 0
    p.sR = ctx.risk[v]; p.mR = ctx.risk[v]; p.nR = 1
    p.sT = 0.0; p.u0 = ctx.usd[seed]
    p.t0 = ctx.t[seed]; p.tl = ctx.t[seed]; p.v = v; p.asset = ctx.a_out[seed]; p.assoc = False
    p.closed = False; p.last_usd = ctx.usd[seed]; p.last_ord = seed; p.seed_node = v; p.bn = ctx.usd[seed]
    return p


def extend(ctx, p, e):
    q = Path()
    v = ctx.dst[e]
    q.eids = p.eids + (e,); q.eset = p.eset | {e}
    c, q.assoc = _hop_b(ctx, p.eids[-1], e, p.assoc)
    q.sB = p.sB + c; q.nB = p.nB + 1
    if ctx.kind[v] == ACCOUNT:
        q.sI = p.sI + ctx.spec[v]; q.nI = p.nI + 1
        q.sR = p.sR + ctx.risk[v]; q.mR = max(p.mR, ctx.risk[v]); q.nR = p.nR + 1
    else:
        q.sI, q.nI, q.sR, q.mR, q.nR = p.sI, p.nI, p.sR, p.mR, p.nR
    q.sT = p.sT + math.exp(-(ctx.t[e] - p.tl) / ctx.eta); q.u0 = p.u0
    q.t0 = p.t0; q.tl = ctx.t[e]; q.v = v; q.asset = ctx.a_out[e]
    q.closed = bool(ctx.term[e]) or ctx.kind[v] != ACCOUNT
    q.last_usd = ctx.usd[e]; q.last_ord = e; q.seed_node = p.seed_node
    q.bn = min(p.bn, ctx.usd[e])
    return q


def components(ctx, p):
    I = p.sI / p.nI
    T = p.sT / p.nB if p.nB else 1.0
    B = (0.5 * p.sB / p.nB + 0.5 * min(1.0, p.last_usd / (ctx.kappa * p.u0))) if p.nB else 0.5
    R = 0.5 * (p.sR / p.nR + p.mR)
    last_acc = p.v
    if ctx.kind[last_acc] != ACCOUNT:
        last_acc = ctx.src[p.eids[-1]]
    C = 0.5 * (1 + float(ctx.emb[p.seed_node] @ ctx.emb[last_acc]))
    return (I, T, B, R, C)


def score(ctx, p, w):
    p.comp = components(ctx, p)
    p.score = sum(wi * ci for wi, ci in zip(w, p.comp))
    return p.score


def _offer(ctx, A, idx, q, uid, k, dedup):
    """Offer closed chain q to the answer heap A of capacity k.  With dedup, A holds at most one chain per route (the
    highest-scoring one), a route being the sequence of accounts a chain visits plus, if the chain ends in a cash-out,
    that cash-out record: chains that differ only in parallel records between the same accounts, such as the pieces
    of a transfer split into chunks, would otherwise fill the answer with copies of a single route, while distinct
    cash-out records stay distinct evidence.  A then holds the k best routes seen so far, each with its best chain."""
    if not dedup:
        heapq.heappush(A, (q.score, -uid, q))
        if len(A) > k: heapq.heappop(A)
        return
    last = q.eids[-1]
    sig = tuple(ctx.dst[e] for e in q.eids) + ((last,) if ctx.term[last] else ())
    cur = idx.get(sig)
    if cur is not None:
        if (q.score, -uid) > (cur[0], cur[1]):
            cur[0], cur[1], cur[2] = q.score, -uid, q
            heapq.heapify(A)
        return
    ent = [q.score, -uid, q, sig]
    heapq.heappush(A, ent); idx[sig] = ent
    if len(A) > k:
        del idx[heapq.heappop(A)[3]]


def trg_search(ctx, seed, w=(.2, .2, .2, .2, .2), H=10, b=16, k=10, d=64, diversity=False, max_per_node=2, dedup=True):
    """Algorithm 1: bounded temporal beam search. Returns the top-k closed admissible chains (with dedup, the best chain
    of each of the top-k routes; see _offer)."""
    t_max = ctx.t[seed] + ctx.window
    p0 = init_path(ctx, seed); score(ctx, p0, w)
    F = [p0]; A = []; idx = {}
    uid = 0
    for h in range(1, H):
        D = []
        for p in F:
            cands = ctx.candidates(p.v, p.last_ord, t_max, d, p.last_usd)
            ext = 0
            for e in cands:
                if e in p.eset:
                    continue
                q = extend(ctx, p, e); score(ctx, q, w); ext += 1
                if q.closed:
                    uid += 1; _offer(ctx, A, idx, q, uid, k, dedup)
                else:
                    D.append(q)
            if ext == 0 and len(p.eids) > 1:
                p.closed = True; uid += 1; _offer(ctx, A, idx, p, uid, k, dedup)
        if not D:
            F = []
            break
        D.sort(key=lambda q: (-q.score, q.eids))
        if diversity:
            F, cnt = [], {}
            for q in D:
                if cnt.get(q.v, 0) < max_per_node:
                    F.append(q); cnt[q.v] = cnt.get(q.v, 0) + 1
                if len(F) >= b: break
        else:
            F = D[:b]
    for p in F:
        uid += 1; _offer(ctx, A, idx, p, uid, k, dedup)
    return [x[2] for x in sorted(A, key=lambda x: (-x[0], -x[1]))]


INF = 1e30


def _maxflow(succ, s, t, cap):
    """Edmonds-Karp max flow from record s to record t on the record DAG `succ`, with node capacities."""
    R = defaultdict(dict)
    nodes = {s, t} | set(succ) | {b for a in succ for b in succ[a]}
    for e in nodes:
        R[('i', e)][('o', e)] = R[('i', e)].get(('o', e), 0.0) + cap(e)
        R[('o', e)].setdefault(('i', e), 0.0)
    for a in succ:
        for b in succ[a]:
            R[('o', a)][('i', b)] = INF
            R[('i', b)].setdefault(('o', a), 0.0)
    S, Tt = ('i', s), ('o', t)
    flow = 0.0
    while True:
        parent = {S: None}; q = deque([S])
        while q and Tt not in parent:
            u = q.popleft()
            for v, c in R[u].items():
                if c > 1e-9 and v not in parent:
                    parent[v] = u; q.append(v)
        if Tt not in parent:
            return flow
        f, v = INF, Tt
        while parent[v] is not None:
            u = parent[v]; f = min(f, R[u][v]); v = u
        v = Tt
        while parent[v] is not None:
            u = parent[v]; R[u][v] -= f; R[v][u] = R[v].get(u, 0.0) + f; v = u
        flow += f


def flow_attribution(ctx, paths):
    """Value attributable to each cash-out: the maximum flow from the seed record to the cash-out record through
    the evidence subgraph formed by the returned chains (records are nodes with capacity = value; consecutive
    records of a chain are arcs).  By the max-flow min-cut theorem it never exceeds the value of any set of
    records that separates the seed from the cash-out, so value that enters a branch from elsewhere
    (aggregation, commingling) cannot raise it above what the branch received from the stolen route."""
    if not paths:
        return {}
    seed = paths[0].eids[0]
    succ = defaultdict(set)
    for p in paths:
        for a, b in zip(p.eids[:-1], p.eids[1:]):
            succ[a].add(b)
    terms = {p.eids[-1] for p in paths if ctx.term[p.eids[-1]]}
    return {t: _maxflow(succ, seed, t, lambda e: ctx.usd[e]) for t in terms}


def rank_terminals(ctx, paths, gamma=0.0):
    """Ranked distinct cash-out records of the returned chains.  With gamma > 0 (value guard), cash-outs whose
    flow-attributed value is below gamma times the largest attributed value are ranked after all others;
    within each group, cash-outs keep the order of their best chain's score."""
    tp = [p for p in paths if ctx.term[p.eids[-1]]]
    if not tp:
        return []
    if gamma > 0:
        fl = flow_attribution(ctx, paths)
        vmax = max(fl.values())
        tp = [p for p in tp if fl[p.eids[-1]] >= gamma * vmax] + [p for p in tp if fl[p.eids[-1]] < gamma * vmax]
    out, seen = [], set()
    for p in tp:
        e = p.eids[-1]
        if e not in seen:
            seen.add(e); out.append(e)
    return out


def bfs_search(ctx, seed, H=10, k=10, d=64, scan_budget=4000):
    """Chronological BFS; returns the first k closed paths discovered under a scan budget."""
    t_max = ctx.t[seed] + ctx.window
    p0 = init_path(ctx, seed); F = [p0]; A = []
    start = ctx.scanned
    for h in range(1, H):
        D = []
        for p in F:
            if ctx.scanned - start > scan_budget: break
            cands = ctx._chrono(p.v, p.last_ord, t_max, d)
            if not cands and len(p.eids) > 1:
                A.append(p)
            for e in cands:
                if e in p.eset: continue
                q = extend(ctx, p, e)
                (A if q.closed else D).append(q)
        if len(A) >= k or not D or ctx.scanned - start > scan_budget:
            A.extend(D); break
        F = D
    return A[:k]


def random_walks(ctx, seed, rng, H=10, k=10, d=64):
    t_max = ctx.t[seed] + ctx.window
    out = []
    for _ in range(k):
        p = init_path(ctx, seed)
        for h in range(1, H):
            c = [e for e in ctx._chrono(p.v, p.last_ord, t_max, d) if e not in p.eset]
            if not c: break
            p = extend(ctx, p, c[int(rng.integers(len(c)))])
            if p.closed: break
        out.append(p)
    return out


def exhaustive(ctx, seed, w, H=6, d=16, k=10, cap=300000, dedup=True):
    """Exact enumeration oracle of admissible chains (same candidate generator and answer rule, bounded by H and d)."""
    t_max = ctx.t[seed] + ctx.window
    A = []; idx = {}; uid = [0]; n = [0]
    stack = [init_path(ctx, seed)]
    while stack:
        p = stack.pop()
        if n[0] > cap: return None
        cands = [e for e in ctx.candidates(p.v, p.last_ord, t_max, d, p.last_usd) if e not in p.eset] \
            if len(p.eids) < H else []
        if (not cands or len(p.eids) >= H) and len(p.eids) > 1:
            score(ctx, p, w); uid[0] += 1; n[0] += 1
            _offer(ctx, A, idx, p, uid[0], k, dedup)
            continue
        for e in cands:
            q = extend(ctx, p, e)
            if q.closed:
                score(ctx, q, w); uid[0] += 1; n[0] += 1
                _offer(ctx, A, idx, q, uid[0], k, dedup)
            else:
                stack.append(q)
    return [x[2] for x in sorted(A, key=lambda x: (-x[0], -x[1]))]


def gt_accounts(L, inc):
    acc = set()
    for e in inc['gt']:
        for v in (int(L.src[e]), int(L.dst[e])):
            if L.kind[v] == ACCOUNT:
                acc.add(v)
    acc.discard(int(L.src[inc['seed_eid']]))
    return acc


def path_metrics(L, inc, paths=None, edges=None, terms=None, ctx=None, gamma=0.0):
    """Event-level precision/recall/F1, account recall, primary cash-out identification (top-1, top-3),
    value-weighted exit recall, low-risk recall and decoy share."""
    gt = set(inc['gt']) - {inc['seed_eid']}
    if edges is None:
        edges = set()
        for p in paths:
            edges |= set(p.eids)
    edges = set(edges) - {inc['seed_eid']}
    if terms is None:
        terms = rank_terminals(ctx, paths, gamma) if ctx is not None else \
            [p.eids[-1] for p in paths if L.terminal_type[p.eids[-1]]]
    tp = len(edges & gt)
    prec = tp / len(edges) if edges else 0.0
    rec = tp / len(gt) if gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prim = inc['primary']
    top = terms[0] if terms else None
    hit1 = 1.0 if top == prim else 0.0
    hit3 = 1.0 if prim in terms[:3] else 0.0
    term_hit = 1.0 if top is not None and top in set(inc['terms']) else 0.0
    tu = inc['term_usd']
    exit_rec = sum(u for e, u in tu.items() if e in edges) / max(sum(tu.values()), 1e-9)
    lr_edges = {e for e in gt if L.lowrisk[L.src[e]] or L.lowrisk[L.dst[e]]}
    lr_rec = (len(edges & lr_edges) / len(lr_edges)) if lr_edges else np.nan
    dec = sum(1 for e in edges if L.inc[e] <= -2) / len(edges) if edges else 0.0
    gacc = gt_accounts(L, inc)
    racc = {int(L.src[e]) for e in edges} | {int(L.dst[e]) for e in edges}
    acc_rec = len(gacc & racc) / len(gacc) if gacc else np.nan
    mim = inc.get('mimic_term')
    diverted = 1.0 if (mim is not None and top == mim and prim != mim) else 0.0
    return dict(prec=prec, rec=rec, f1=f1, final_hit=hit1, top3=hit3, term_hit=term_hit, exit_rec=exit_rec,
                lr_rec=lr_rec, decoy=dec, acc_rec=acc_rec, diverted=diverted, n_edges=len(edges))


def proj_simplex(v):
    u = np.sort(v)[::-1]; css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    th = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - th, 0)


def collect_pairs(ctx, incidents, rng, b=64, H=10, d=64, max_pairs=300):
    """Pairs (positive prefix, negative prefix) of equal length from annotated incidents.
    Positives contain only ground-truth evidence records; labels never come from the scorer."""
    pairs = []
    w0 = (.2, .2, .2, .2, .2)
    for inc in incidents:
        gt = set(inc['gt']); seed = inc['seed_eid']
        t_max = ctx.t[seed] + ctx.window
        F = [init_path(ctx, seed)]
        bylen = {}
        for h in range(1, H):
            D = []
            for p in F:
                for e in ctx.candidates(p.v, p.last_ord, t_max, d, p.last_usd):
                    if e in p.eset: continue
                    q = extend(ctx, p, e); score(ctx, q, w0)
                    bylen.setdefault(len(q.eids), []).append(q)
                    if not q.closed: D.append(q)
            if not D: break
            pos = [q for q in D if set(q.eids) <= gt]
            D.sort(key=lambda q: -q.score)
            F = list({id(q): q for q in (pos + D[:b])}.values())
        for ln, ps in bylen.items():
            P = [np.array(q.comp) for q in ps if set(q.eids) <= gt]
            N = [np.array(q.comp) for q in ps if not set(q.eids) <= gt]
            if not P or not N: continue
            for _ in range(min(max_pairs // max(len(bylen), 1), len(P) * len(N))):
                pairs.append(P[int(rng.integers(len(P)))] - N[int(rng.integers(len(N)))])
    return np.array(pairs)


def learn_weights(Delta, tau=0.05, mu=1e-3, iters=2000, lr=0.05):
    w = np.full(Delta.shape[1], 1.0 / Delta.shape[1])
    for _ in range(iters):
        m = Delta @ w / tau
        g = -(Delta * (1 / (1 + np.exp(np.clip(m, -50, 50))))[:, None]).mean(0) / tau + 2 * mu * w
        w = proj_simplex(w - lr * g)
    loss = np.mean(np.log1p(np.exp(-np.clip(Delta @ w / tau, -50, 50))))
    return w, loss


def mimicry_threshold(ctx, w, P_star):
    """Smallest seed-value fraction zeta for which a perfect-mimicry branch (every manipulable component at
    its maximum 1, perfect value conservation) could outscore chain P_star under weights w.
    S_w(D) <= 1 - w_B/2 * (1 - min(1, zeta/kappa)), so D cannot outrank P_star while
    zeta < kappa * (1 - 2 (1 - S_w(P_star)) / w_B)."""
    wB = w[2]
    if wB <= 0:
        return 0.0
    s = sum(wi * ci for wi, ci in zip(w, components(ctx, P_star)))
    return float(max(0.0, ctx.kappa * (1 - 2 * (1 - s) / wB)))

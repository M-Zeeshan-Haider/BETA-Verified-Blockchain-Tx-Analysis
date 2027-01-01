"""Evidence Validation and Ranking (EVR), context selection and claim verification."""
import hashlib, math, copy
import numpy as np
from ledger import (ETYPE_NAMES, ASSET_NAMES, ASSET_PRICE, SWAP, DEPOSIT, BRIDGE, ACCOUNT, EXCHANGE,
                    build_index)

_addr_cache = {}


def addr(v):
    a = _addr_cache.get(v)
    if a is None:
        a = '0x' + hashlib.sha1(str(v).encode()).hexdigest()
        _addr_cache[v] = a
    return a


def ser_event(L, e, view=None):
    """Serialize one record (optionally from a cached view with overridden fields)."""
    f = dict(block=int(L.block[e]), src=int(L.src[e]), dst=int(L.dst[e]), typ=int(L.typ[e]), amt=float(L.amt[e]),
             a=int(L.a_in[e]), ao=int(L.a_out[e]), st=int(L.status[e]), dec=int(L.decoded[e]))
    if view and e in view:
        f.update(view[e])
    a = ASSET_NAMES[f['a']] if f['a'] >= 0 else '-'
    s = (f"[E{e}] block={f['block']} pos={e} {ETYPE_NAMES[f['typ']]} from={addr(f['src'])} to={addr(f['dst'])} "
         f"amount={f['amt']:.6f} {a} status={'OK' if f['st'] else 'FAILED'}")
    if f['typ'] == SWAP:
        s += f" swap_out={ASSET_NAMES[f['ao']] if f['dec'] else 'UNDECODED'}"
    return s


def ntok(s):
    return math.ceil(len(s) / 4)  # 4-characters-per-token estimate


def path_tokens(L, p, view=None):
    return 12 + sum(ntok(ser_event(L, e, view)) for e in p.eids)


# ---------------------------------------------------------------- indexer cache and EVR validation
ORPHAN, AMOUNT, STATUS, ENDPOINT = 0, 1, 2, 3
FAULT_NAMES = ['orphaned block', 'amount', 'status', 'endpoint']


def make_cache(L, rate, rng, protect=()):
    """Indexer cache of the canonical snapshot L in which a fraction `rate` of the records is stale or wrong.
    Each faulty record carries one fault, chosen uniformly: provenance from an orphaned block (the snapshot does
    not confirm it), a wrong amount (x1.05-1.5), a flipped execution status, or a wrong recipient (any static
    node).  Records in `protect` (query seeds, which the analyst supplies) are served correctly.  The cache has its
    own indexes, so a search over it follows wrong recipients and failed records exactly as a real indexer would
    make it.  `C.fault[e]` is -1 for a correct record and the fault type otherwise."""
    C = copy.copy(L)                                     # shallow copy: unchanged arrays are shared, never mutated
    fault = np.where(rng.random(L.M) < rate, rng.integers(0, 4, L.M), -1)
    if len(protect):
        fault[np.asarray(list(protect), np.int64)] = -1
    C.fault = fault
    C.amt = L.amt.copy(); m = fault == AMOUNT
    C.amt[m] *= rng.uniform(1.05, 1.5, int(m.sum()))
    C.usd = np.where(C.a_in >= 0, C.amt * ASSET_PRICE[np.maximum(C.a_in, 0)], 0.0)
    C.base = np.round(C.amt * 1e6).astype(np.int64)
    C.status = L.status.copy(); m = fault == STATUS
    C.status[m] = 1 - C.status[m]
    C.dst = L.dst.copy(); m = np.flatnonzero(fault == ENDPOINT)
    new = rng.integers(0, L.n_static, len(m)); same = new == L.dst[m]
    new[same] = (new[same] + 1) % L.n_static
    C.dst[m] = new
    C.block = L.block.copy(); m = fault == ORPHAN
    C.block[m] += rng.integers(1, 3, int(m.sum()))
    build_index(C)
    return C


def cache_view(C, eids):
    """Cached fields of the records in `eids` that the snapshot contradicts (serialization without validation)."""
    v = {}
    for e in eids:
        if C.fault[e] >= 0:
            v[e] = dict(src=int(C.src[e]), dst=int(C.dst[e]), amt=float(C.amt[e]), st=int(C.status[e]),
                        block=int(C.block[e]))
    return v


def repair_or_truncate(L, fault, p):
    """EVR validation of a chain assembled from the cache, against the canonical snapshot L.
    A record whose provenance the snapshot does not confirm (orphaned block) truncates the chain before it.
    Every other record is re-hydrated from the snapshot, and the chain is truncated before the first record that
    the re-hydrated chain cannot admit: one that is not committed and value-carrying on the snapshot, or that does
    not leave the account where the previous re-hydrated record ends (a wrong cached recipient sent the search
    elsewhere).  Returns (records, n_repaired, truncated); the result is admissible on the snapshot."""
    out = [p.eids[0]]; rep = 0
    for e in p.eids[1:]:
        if fault[e] == ORPHAN or not L.traversable[e]:
            return out, rep, True
        prev_dst = L.dst[out[-1]]
        if L.kind[prev_dst] != ACCOUNT or prev_dst != L.src[e]:
            return out, rep, True
        rep += int(fault[e] >= 0)
        out.append(e)
    return out, rep, False


class _P:
    __slots__ = ("eids", "eset", "score", "v")


def validate_chains(L, fault, P, policy='repair'):
    """EVR over the chains P found on the cache.  policy 'repair': repair or truncate every chain (BETA);
    'discard': drop every chain that contains a record the snapshot contradicts.  Chains reduced to the seed are
    dropped and duplicates merged (keeping the higher score)."""
    best = {}
    for p in P:
        if policy == 'discard':
            if any(fault[e] >= 0 for e in p.eids):
                continue
            ev = list(p.eids)
        else:
            ev, _, _ = repair_or_truncate(L, fault, p)
        if len(ev) < 2:
            continue
        key = tuple(ev)
        if key not in best or p.score > best[key].score:
            q = _P(); q.eids = key; q.eset = set(key); q.score = p.score; q.v = int(L.dst[key[-1]])
            best[key] = q
    return sorted(best.values(), key=lambda q: (-q.score, q.eids))


def reliability(L, p):
    """Provenance completeness / decoder reliability in (0,1]."""
    q = 1.0
    for e in p.eids:
        if L.typ[e] == SWAP and not L.decoded[e]:
            q *= 0.7
    return q


def select_context(L, paths, budget, method, view=None, ctx=None, seed=None, rng=None):
    """Return (selected event ids, tokens used)."""
    if method in ('greedy', 'topk', 'random'):
        cands = [(p, p.score * reliability(L, p), path_tokens(L, p, view)) for p in paths]
        if method == 'topk':
            sel, used, atoms = [], 0, set()
            for p, u, c in sorted(cands, key=lambda x: -x[1]):
                if used + c <= budget:
                    sel.append(p); used += c; atoms |= set(p.eids)
            return atoms, used
        if method == 'random':
            order = list(range(len(cands))); rng.shuffle(order)
            used, atoms = 0, set()
            for i in order:
                p, u, c = cands[i]
                if used + c <= budget:
                    used += c; atoms |= set(p.eids)
            return atoms, used
        # budgeted coverage: cost-benefit greedy with marginal atom tokens, plus best single (Leskovec et al.)
        wa = {}
        for p, u, c in cands:
            for e in p.eids:
                wa[e] = max(wa.get(e, 0), u)
        tok = {e: ntok(ser_event(L, e, view)) for e in wa}
        def run(cb):
            atoms, used, remaining = set(), 0, list(range(len(cands)))
            while True:
                best, bv = None, 0
                for i in remaining:
                    p = cands[i][0]
                    new = [e for e in p.eids if e not in atoms]
                    if not new: continue
                    cost = 12 + sum(tok[e] for e in new)
                    if used + cost > budget: continue
                    gain = sum(wa[e] for e in new)
                    v = gain / cost if cb else gain
                    if v > bv: best, bv, bc = i, v, cost
                if best is None: break
                atoms |= set(cands[best][0].eids); used += bc; remaining.remove(best)
            return atoms, used
        a1, u1 = run(True); a2, u2 = run(False)
        g1 = sum(wa[e] for e in a1); g2 = sum(wa[e] for e in a2)
        return (a1, u1) if g1 >= g2 else (a2, u2)
    if method in ('dump', 'proximity'):
        # LLM-only style: forward neighbourhood of the seed in chronological / proximity order
        t0 = ctx.t[seed]; t_max = t0 + ctx.window
        frontier = {ctx.dst[seed]}; evs = [seed]; seen = {seed}
        for hop in range(3):
            nxt = set()
            for v in frontier:
                if ctx.kind[v] != ACCOUNT: continue
                a, b = L.out_ptr[v], L.out_ptr[v + 1]
                for j in range(a, b):
                    e = int(L.out_eids[j])
                    if e <= seed or ctx.t[e] > t_max or e in seen: continue
                    seen.add(e); evs.append(e); nxt.add(ctx.dst[e])
            frontier = nxt
        if method == 'dump':
            evs.sort()
        else:
            evs.sort(key=lambda e: abs(ctx.t[e] - t0) / (1 + math.log1p(ctx.usd[e])))
        used, atoms = 0, set()
        for e in evs:
            c = ntok(ser_event(L, e, view))
            if used + c > budget: break
            used += c; atoms.add(e)
        return atoms, used
    raise ValueError(method)


# ---------------------------------------------------------------- claims
CLAIM_TYPES = ['transfer', 'order', 'continuity', 'terminal', 'label', 'intent']
FALLIBLE = ('continuity', 'label')


def make_claims(L, paths, atoms, view, rng, p_h=0.1, p_dec_err=0.15, p_label_err=0.08, adversarial=False):
    """Scripted claim generator.  Emits the atomic claims that a faithful generator would produce from the serialized
    context and then injects faults that mimic LLM error modes at rate p_h.

    Fallible sources: a swap decoder (verified ABI: error 0.2*p_dec_err; heuristic: 2*p_dec_err) and entity
    labels for cash-out addresses (curated: 0.25*p_label_err; community: 2*p_label_err).  Community labels
    may be corroborated by a second, independent community source (present with probability 0.7); decoded
    swap outputs may be corroborated by the asset that the next record of the chain moves.

    adversarial=True models a compromised (e.g. prompt-injected) generator with knowledge of the verifier:
    every checkable claim is false (intent claims stay unverifiable); where a trusted source happens to be wrong
    it repeats that source (the only kind of falsehood that can pass), otherwise it uses the subtlest falsification
    of each type, drawn so that it never coincides with the truth."""
    claims = []
    atoms = set(atoms)
    hubs = sorted({int(L.dst[e]) for e in atoms if L.kind[L.dst[e]] != ACCOUNT}) or [int(L.n_static - 1)]
    ex_ids = np.flatnonzero(L.kind == EXCHANGE)

    def rec(e, key):
        if view and e in view and key in view[e]: return view[e][key]
        return dict(src=int(L.src[e]), dst=int(L.dst[e]), amt=float(L.amt[e]), st=int(L.status[e]),
                    a=int(L.a_in[e]), block=int(L.block[e]))[key]

    for e in sorted(atoms):
        claims.append(dict(type='transfer', e=e, src=rec(e, 'src'), dst=rec(e, 'dst'), amt=rec(e, 'amt'),
                           st=rec(e, 'st'), a=rec(e, 'a'), tier=1, err_src=False, corr=0.5,
                           from_cache=bool(view and e in view)))
    dec_out = {}
    for p in paths:
        ev = [e for e in p.eids if e in atoms]
        for a, b in zip(ev[:-1], ev[1:]):
            claims.append(dict(type='order', e=a, e2=b, tier=1, err_src=False, corr=0.5, from_cache=False))
        for j, e in enumerate(ev):
            if L.typ[e] == SWAP and e not in dec_out:
                heur = not L.decoded[e]
                err = rng.random() < (p_dec_err * 2 if heur else p_dec_err * 0.2)
                dec_out[e] = int(L.a_out[e]) if not err else int((L.a_out[e] + 1 + rng.integers(4)) % 5)
                nxt = ev[j + 1] if j + 1 < len(ev) else None
                claims.append(dict(type='continuity', e=e, ao=dec_out[e], dec=dec_out[e], tier=0 if heur else 1,
                                   err_src=err, next_asset=None if nxt is None else int(L.a_in[nxt]),
                                   from_cache=False))
    seen_t = set()
    for p in paths:
        e = p.eids[-1]
        if e in atoms and L.terminal_type[e] and e not in seen_t:
            seen_t.add(e)
            hub = int(L.dst[e])
            claims.append(dict(type='terminal', e=e, dst=hub, tier=1, err_src=False, corr=0.5, from_cache=False))
            tier = int(rng.random() < 0.6)                       # curated vs community label source
            perr = p_label_err * 0.25 if tier else p_label_err * 2

            def lab():
                if rng.random() >= perr:
                    return hub, False
                return int(rng.choice(ex_ids[ex_ids != hub])) if L.kind[hub] == EXCHANGE else hub + 1, True
            ent, err = lab()
            corr = 0.5
            if not tier and rng.random() < 0.7:                   # second community source
                ent2, _ = lab()
                corr = 1.0 if ent2 == ent else 0.0
            claims.append(dict(type='label', e=e, dst=hub, ent=ent, src_ent=ent, tier=tier, err_src=err,
                               corr=corr, from_cache=False))
    claims.append(dict(type='intent', e=None, tier=0, err_src=False, corr=0.5, from_cache=False))
    def other(n, x):                                       # uniform over range(n) without x
        v = int(rng.integers(0, n - 1))
        return v + int(v >= int(x))

    # ---- fault injection
    for c in claims:
        c['fault'] = None
        t = c['type']
        if t == 'intent':
            continue
        if adversarial:
            if t in FALLIBLE and c['err_src'] and c['tier'] == 1:
                c['fault'] = 'trusted-source'       # repeats a wrong trusted source: false and passes
                continue
            hit = True
        else:
            hit = rng.random() < p_h
        if not hit:
            continue
        if t == 'transfer':
            k = int(rng.integers(4))
            if adversarial and k == 0:                     # subtlest misstatement that is still false: it exceeds
                c['amt'] += max(1e-4 * abs(c['amt']), 1e-5); c['fault'] = 'amount'   # the 1e-6 * max(1, amount) tolerance
            elif k == 0:
                c['amt'] *= rng.choice([-1, 1]) * rng.uniform(.01, .2) + 1; c['fault'] = 'amount'
            elif k == 1:
                c['dst'] = other(L.n_static, L.dst[c['e']]) if adversarial else int(rng.integers(0, L.n_static))
                c['fault'] = 'party'
            elif k == 2:
                c['e'] = int(L.M + rng.integers(1, 10 ** 6)); c['fault'] = 'fabricated'
            else:
                c['st'] = 1 - c['st']; c['fault'] = 'status'
        elif t == 'order':
            c['e'], c['e2'] = c['e2'], c['e']; c['fault'] = 'order'
        elif t == 'continuity':                            # the adversary shifts away from the true output, so that a
            base = int(L.a_out[c['e']]) if adversarial else c['ao']   # wrong heuristic decode is not corrected by chance
            c['ao'] = int((base + 1 + rng.integers(4)) % 5); c['fault'] = 'asset'
        elif t == 'terminal':
            c['dst'] = other(L.n_static, L.dst[c['e']]) if adversarial else int(rng.integers(0, L.n_static))
            c['fault'] = 'party'
        elif t == 'label':
            others = ex_ids[ex_ids != c['dst']]
            c['ent'] = int(rng.choice(others)) if len(others) else c['ent'] + 1; c['fault'] = 'label'
    return claims


def claim_truth(L, c):
    """Ground truth against the canonical ledger and true semantics: 'sup', 'con' or 'unv'."""
    t = c['type']
    if t == 'intent':
        return 'unv'
    e = c['e']
    if e is None or e >= L.M or e < 0:
        return 'con'
    if t == 'transfer':
        ok = (c['src'] == L.src[e] and c['dst'] == L.dst[e] and c['a'] == L.a_in[e] and c['st'] == L.status[e]
              and abs(c['amt'] - L.amt[e]) <= 1e-6 * max(1, L.amt[e]))
        return 'sup' if ok else 'con'
    if t == 'order':
        return 'sup' if c['e'] < c['e2'] else 'con'
    if t == 'continuity':                                      # a swap output presupposes a swap record
        return 'sup' if (L.typ[e] == SWAP and c['ao'] == L.a_out[e]) else 'con'
    if t == 'terminal':                                        # a cash-out presupposes a deposit or bridge record
        return 'sup' if (L.terminal_type[e] and c['dst'] == L.dst[e]) else 'con'
    if t == 'label':
        return 'sup' if (c['dst'] == L.dst[e] and c['ent'] == L.dst[e]) else 'con'
    return 'unv'


def verify(L, c, level, view=None):
    """Verifier decision: 'release', 'reject', or 'uncertain' (qualified).
    level 0: none; 1: evidence-id existence; 2: deterministic predicates over the canonical snapshot (BETA)."""
    if level == 0:
        return 'release'
    e = c.get('e')
    if c['type'] == 'intent':
        return 'release' if level == 1 else 'uncertain'
    if e is None or e < 0 or e >= L.M:
        return 'reject'
    if c['type'] == 'order' and (c['e2'] < 0 or c['e2'] >= L.M):
        return 'reject'
    if level == 1:
        return 'release'
    t = c['type']
    if t == 'transfer':
        ok = (c['src'] == L.src[e] and c['dst'] == L.dst[e] and c['a'] == L.a_in[e] and c['st'] == L.status[e]
              and abs(c['amt'] - L.amt[e]) <= 1e-6 * max(1, L.amt[e]))
        return 'release' if ok else 'reject'
    if t == 'order':
        return 'release' if c['e'] < c['e2'] else 'reject'
    if t == 'continuity':
        if L.typ[e] != SWAP or c['ao'] != c['dec']:
            return 'reject'
        return 'release' if c['tier'] == 1 else 'uncertain'     # heuristic decodes are qualified
    if t == 'terminal':
        return 'release' if (L.terminal_type[e] and c['dst'] == L.dst[e]) else 'reject'
    if t == 'label':
        if c['dst'] != L.dst[e] or c['ent'] != c['src_ent']:
            return 'reject'
        return 'release' if c['tier'] == 1 else 'uncertain'      # community labels are qualified
    return 'uncertain'


def corroboration(c):
    if c['type'] == 'continuity':
        if c.get('next_asset') is None:
            return 0.5
        return 1.0 if c['next_asset'] == c['ao'] else 0.0
    return c.get('corr', 0.5)


def claim_features(L, c, pscore):
    t = c['type']
    oh = [float(t == x) for x in CLAIM_TYPES]
    return np.array(oh + [float(c.get('tier', 1)), pscore, float(c.get('from_cache', False)), corroboration(c)])


# ---------------------------------------------------------------- guaranteed selective release
def cp_upper(k, n, delta):
    """One-sided Clopper-Pearson upper confidence bound (level 1-delta) for a binomial proportion."""
    from scipy.stats import beta
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


GRID = np.round(np.arange(1.0, 0.0, -0.01), 2)


def threshold_sequence(scores_fit, correct_fit, delta=0.1):
    """Order of the candidate thresholds, fixed by the FITTING half only (so it is independent of the selection
    half): the distinct confidence values of the fitting half's fallible claims, from the highest down, starting
    at the value at which the fitting half's own Clopper-Pearson bound on the error is smallest, i.e. at the
    hypothesis that this half supports most clearly (ties: the highest such value).  The start only affects
    power, not validity.  It does not depend on eps, so for fixed halves a larger eps never releases fewer claims:
    a test that rejects at eps also rejects at any larger eps, and testing stops at the first non-rejection.
    Starting higher wastes the test: with zero errors, a Clopper-Pearson bound reaches eps only from
    n >= ln(delta)/ln(1-eps) claims (45 for eps=0.05, delta=0.1).  The previous start, the first value at which the
    fitting half's bound reaches eps, put the first test where that half rejects only narrowly, so the selection
    half often failed it and nothing was released, more often for a larger eps."""
    s = np.asarray(scores_fit, float); c = np.asarray(correct_fit, bool)
    ts = np.unique(s)[::-1]
    if len(ts) == 0:
        return []
    bound = [cp_upper(int((~c[s >= t]).sum()), int((s >= t).sum()), delta) for t in ts]
    i = int(np.argmin(bound))
    return [float(t) for t in ts[i:]]


def fixed_sequence_threshold(scores, correct, eps=0.05, delta=0.1, grid=None):
    """Learn-then-test with fixed-sequence testing: candidate thresholds (a sequence fixed before the selection
    data are seen; default: the grid 1.00, 0.99, ..., 0.01) are tested in order; H_j: err(theta_j) > eps is
    rejected when the one-sided Clopper-Pearson bound on the error of claims scoring at least theta_j is at
    most eps.  The procedure stops at the first non-rejection and returns the last rejected threshold (None if
    none), so P(err(theta_hat) > eps) <= delta."""
    scores = np.asarray(scores, float); correct = np.asarray(correct, bool)
    thr = None
    for th in (GRID if grid is None else grid):       # thresholds fixed before the selection data are seen
        m = scores >= th
        n = int(m.sum()); k = int((~correct[m]).sum())
        if cp_upper(k, n, delta) <= eps:
            thr = float(th)
        else:
            break
    return thr

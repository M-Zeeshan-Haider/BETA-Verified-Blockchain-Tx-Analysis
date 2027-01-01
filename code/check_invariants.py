"""Independent run-time checks of the guarantees of Section V on every evaluation query.
Usage: python check_invariants.py SEED      -> results/inv_seedSEED.pkl      (real traffic: exp_real_checks.py)

The checker re-implements Definition 1 without using trg.py's search code and verifies, for the validation and test
incidents of the ledger:
  * Theorem 1   every chain returned by TRG (material-first and execution-order scans) is admissible;
  * Prop. 1     the records a query reads never exceed (H-1) b (d + Gamma) (material-first) or (H-1) b (d + 1)
                (execution order), Gamma being the largest number of non-empty value bands of an account;
  * EVR         every chain that repair-or-truncate returns for a search over an indexer cache with 30% faulty
                records is admissible on the canonical snapshot and contains no record with orphaned provenance;
and, on the scan-budget-exhaustion ledger of the same seed (256 dust records per route account; attack seeds only):
  * Theorem 2   for every ground-truth hop (e_l, e*) whose e* is admissible and material (value >= delta * value(e_l)),
                e* is a material-first candidate unless the account executes, after e_l and inside the window, at
                least d other committed records each worth more than value(e*)/2.  The same hops are also checked
                against the execution-order scan, which carries no such guarantee."""
import sys, time
import numpy as np
import common as C, trg, evr
from ledger import ACCOUNT, CALL


def admissible(L, chain, seed, H, W):
    """Definition 1, checked directly on the snapshot arrays."""
    e = [int(x) for x in chain]
    if not (2 <= len(e) <= H) or e[0] != seed or len(set(e)) != len(e):
        return False
    t0 = L.t[seed]
    for x in e[1:]:
        if not (L.status[x] == 1 and L.amt[x] > 0 and L.typ[x] != CALL):          # (vi) committed, value-carrying
            return False
        if not (t0 <= L.t[x] <= t0 + W):                                          # (iv) inside the window
            return False
    for a, b in zip(e[:-1], e[1:]):
        if L.dst[a] != L.src[b] or not L.ord[a] < L.ord[b]:                       # (ii) continuity, (iii) order
            return False
        if L.kind[L.dst[a]] != ACCOUNT:                                           # (vii) nothing after a hub
            return False
    return True


def gamma_max(L):
    return max((len(v) for v in L.bseg.values()), default=0)


def check_queries(L, D, incs, w, seed, make=C.make_ctx, gamma=gamma_max):
    out = {}
    for scan in ['material', 'chrono']:
        ctx = make(L, D, scan=scan)
        G = gamma(L) if scan == 'material' else 1
        bound = (C.H - 1) * C.B * (C.D_SCAN + G)
        n_ch = n_bad = 0; reads = []
        for inc in incs:
            s0 = ctx.scanned
            P = trg.trg_search(ctx, inc['seed_eid'], w=tuple(w), H=C.H, b=C.B, k=C.K, d=C.D_SCAN)
            reads.append(ctx.scanned - s0)
            for p in P:
                n_ch += 1; n_bad += not admissible(L, p.eids, inc['seed_eid'], C.H, ctx.window)
        out[scan] = dict(n_queries=len(incs), n_chains=n_ch, n_inadmissible=n_bad, max_reads=int(max(reads)),
                         mean_reads=float(np.mean(reads)), bound=int(bound), Gamma=int(G),
                         n_over_bound=int(sum(r > bound for r in reads)))
    # EVR: search over a cache with 30% faulty records, repair or truncate against the snapshot
    Cc = evr.make_cache(L, 0.3, np.random.default_rng(seed * 100 + 30), [i['seed_eid'] for i in L.incidents])
    ctx_c = make(Cc, D)
    n_ch = n_bad = n_orph = n_trunc_cache = 0; reads = []
    for inc in incs:
        s0 = ctx_c.scanned
        Pc = trg.trg_search(ctx_c, inc['seed_eid'], w=tuple(w), k=C.K)
        reads.append(ctx_c.scanned - s0)
        n_trunc_cache += sum(1 for p in Pc if not admissible(L, p.eids, inc['seed_eid'], C.H, ctx_c.window))
        for p in evr.validate_chains(L, Cc.fault, Pc, 'repair'):
            n_ch += 1
            n_bad += not admissible(L, p.eids, inc['seed_eid'], C.H, ctx_c.window)
            n_orph += any(Cc.fault[e] == evr.ORPHAN for e in p.eids)
    out['evr'] = dict(n_chains=n_ch, n_inadmissible=n_bad, n_orphan=n_orph,
                      n_cache_chains_inadmissible_on_snapshot=n_trunc_cache,
                      max_reads=int(max(reads)), bound=int((C.H - 1) * C.B * (C.D_SCAN + gamma(Cc))))
    return out


def check_dust(L, ctx):
    d, delta = C.D_SCAN, ctx.delta
    r = dict(n_hops=0, material_in=0, material_exempt=0, material_violations=0, chrono_in=0)
    for inc in L.incidents:
        gt = sorted(inc['gt'])
        t_max = L.t[inc['seed_eid']] + ctx.window
        for el in gt:
            v = int(L.dst[el])
            if L.kind[v] != ACCOUNT:
                continue
            for es in gt:
                if L.src[es] != v or L.ord[es] <= L.ord[el] or L.t[es] > t_max or not L.traversable[es]:
                    continue
                if L.usd[es] < delta * L.usd[el]:
                    continue                                       # premise of Theorem 2: e* is material
                r['n_hops'] += 1
                if es in ctx._material(v, el, t_max, d, delta * L.usd[el]):
                    r['material_in'] += 1
                else:
                    a, b = L.tout_ptr[v], L.tout_ptr[v + 1]
                    o = L.tout_eids[a:b]
                    m = (L.ord[o] > L.ord[el]) & (L.t[o] <= t_max) & (o != es) & (L.usd[o] > L.usd[es] / 2)
                    if int(m.sum()) >= d:
                        r['material_exempt'] += 1
                    else:
                        r['material_violations'] += 1
                r['chrono_in'] += int(es in ctx._chrono(v, el, t_max, d))
    return r


def main(seed):
    t0 = time.time()
    L, D = C.build(seed)
    _, val, test = C.splits(L, D)
    w, _ = C.learn(C.make_ctx(L, D), val, seed)
    R = dict(seed=seed, queries=check_queries(L, D, val + test, w, seed))
    if seed in C.ATTACK_SEEDS:
        L, D, _, _ = C.build_attacked(seed, n_dust=256)
        R['dust'] = check_dust(L, C.make_ctx(L, D))
    R['runtime_s'] = time.time() - t0
    print(seed, R, flush=True)
    C.dump_atomic(R, f'{C.RES}/inv_seed{seed}.pkl')


if __name__ == '__main__':
    main(int(sys.argv[1]))

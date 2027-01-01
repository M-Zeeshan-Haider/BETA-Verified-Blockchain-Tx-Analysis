"""Shared helpers: experiment configuration, ledger + detector construction with caching, the method registry
and aggregation."""
import os, json, hashlib, pickle, time, tempfile
import numpy as np
import ledger, detect, trg, baselines

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get('BETA_CACHE', os.path.join(_ROOT, 'cache'))
RES = os.environ.get('BETA_OUT', os.path.join(_ROOT, 'results'))
os.makedirs(CACHE, exist_ok=True); os.makedirs(RES, exist_ok=True)

# ---------------------------------------------------------------- seeds (disjoint roles)
EVAL_SEEDS = list(range(20))          # main evaluation (RQ1, RQ2, RQ4-RQ6) and held-out typologies
ATTACK_SEEDS = list(range(10))        # adaptive attacks (RQ3) and slow laundering with re-fitted weights
SWEEP_SEEDS = [20, 21, 22, 23]        # robustness sweeps; ledgers and detectors regenerated per point
DEV_SEEDS = [98, 99]                  # design choices only; never used for a reported result
CAL_SEED = 500                        # calibration ledger of the release guarantee

# TRG configuration of BETA (chosen on development seeds 98-99; see exp_dev.py and exp_dev_guard.py)
TRG_CFG = dict(scan='material', delta=0.03, kappa=1.0)
TRG_GAMMA = 1.0          # value guard of cash-out attribution (flow-attributed); chosen on development seeds
H, B, K, D_SCAN = 10, 16, 10, 64


def _key(seed, fast, kw):
    s = json.dumps(dict(seed=seed, fast=fast, v=3, **kw), sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def dump_atomic(obj, path):
    """Write a pickle atomically, so that concurrent jobs never read a partially written file."""
    d = os.path.dirname(path) or '.'
    fd, tmp = tempfile.mkstemp(dir=d, suffix='.tmp')
    with os.fdopen(fd, 'wb') as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def build(seed, fast=True, **gen_kw):
    """Generate the ledger for (seed, gen_kw) and train + run the detectors on it (cached by key)."""
    L = ledger.generate(seed, **gen_kw)
    k = _key(seed, fast, gen_kw)
    f = f'{CACHE}/det_{k}.pkl'
    f_full = f'{CACHE}/det_{_key(seed, False, gen_kw)}.pkl'
    if fast and not os.path.exists(f) and os.path.exists(f_full):
        f = f_full                                   # the full suite contains the same ensemble risk and embeddings
    if os.path.exists(f):
        D = pickle.load(open(f, 'rb'))
    else:
        D = detect.run_detectors(L, seed, fast=fast)
        D = {kk: D[kk] for kk in ['res', 'curves', 'risk', 'emb', 'part', 'inc_part', 'imp', 'model']}
        dump_atomic(D, f)
    return L, D


def build_attacked(seed, **atk_kw):
    """Attacked ledger of `seed`.  The detector is the one trained on the clean ledger of the same seed and is
    applied without retraining (the defender's models are fixed before the adversary acts)."""
    L0, D0 = build(seed)
    L = ledger.generate(seed, **atk_kw)
    k = _key(seed, 'apply', atk_kw)
    f = f'{CACHE}/det_{k}.pkl'
    if os.path.exists(f):
        D = pickle.load(open(f, 'rb'))
    else:
        risk, emb = detect.apply_models(D0['model'], L)
        part, inc_part = detect.split_nodes(L, np.random.default_rng(seed + 100))
        D = dict(risk=risk, emb=emb, part=part, inc_part=inc_part)
        dump_atomic(D, f)
    return L, D, L0, D0


def splits(L, D):
    val = [i for i in L.incidents if D['inc_part'][i['id']] == 1]
    test = [i for i in L.incidents if D['inc_part'][i['id']] == 2]
    train = [i for i in L.incidents if D['inc_part'][i['id']] == 0]
    return train, val, test


def make_ctx(L, D, risk=None, **kw):
    cfg = dict(TRG_CFG); cfg.update(kw)
    return trg.Ctx(L, D['risk'] if risk is None else risk, D['emb'], **cfg)


def learn(ctx, incidents, seed):
    rng = np.random.default_rng(seed)
    Delta = trg.collect_pairs(ctx, incidents, rng)
    w, loss = trg.learn_weights(Delta)
    return w, len(Delta)


def agg(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


RANKERS = {'Haircut': baselines.haircut, 'Poison': baselines.poison, 'FIFO': baselines.fifo,
           'TTR': baselines.ttr, 'APPR': baselines.appr}
BEAMS = {'Risk-guided beam': (0, 0, 0, 1, 0), 'Embedding-guided beam': (0, 0, 0, 0, 1),
         'Value-guided beam': (0, 0, 1, 0, 0), 'TRG-U': (.2, .2, .2, .2, .2)}


def run_method(ctx, L, inc, name, w, rng, nb=None, gamma=None, **kw):
    """Run one method on one incident; returns metrics with latency (ms) and records scanned."""
    s = inc['seed_eid']
    t = time.perf_counter(); sc0 = ctx.scanned
    if name in RANKERS:
        E, terms, scanned = RANKERS[name](ctx, s, nb)
        m = trg.path_metrics(L, inc, edges=E, terms=terms)
        m['time_ms'] = (time.perf_counter() - t) * 1e3
        m['scanned'] = scanned
        return m
    if name == 'BFS':
        P = trg.bfs_search(ctx, s, **kw)
    elif name == 'Random walk':
        P = trg.random_walks(ctx, s, rng, **kw)
    elif name in BEAMS:
        P = trg.trg_search(ctx, s, w=BEAMS[name], **kw)
    elif name == 'TRG-L':
        P = trg.trg_search(ctx, s, w=tuple(w), **kw)
    else:
        raise ValueError(name)
    if gamma is None:                                 # BETA's attribution rule for TRG; plain score order for single-signal beams
        gamma = TRG_GAMMA if name in ('TRG-L', 'TRG-U') else 0.0
    m = trg.path_metrics(L, inc, P, ctx=ctx, gamma=gamma)
    m['time_ms'] = (time.perf_counter() - t) * 1e3
    m['scanned'] = ctx.scanned - sc0
    return m


def union_size(P, seed_eid):
    s = set()
    for p in P:
        s |= set(p.eids)
    return max(len(s - {seed_eid}), 1)

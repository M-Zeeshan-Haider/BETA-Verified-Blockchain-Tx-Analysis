"""The independent checks of check_invariants.py on real Ethereum traffic (Sections VI-B and VI-I).
Usage: python exp_real_checks.py SEED      -> results/real_inv_seedSEED.pkl

Ledger, split and weights are those of 'exp_real.py inject SEED'.  Every injected incident is one query.  Checked are
Definition 1 on every returned chain, the read bound of Proposition 1, the chains that repair-or-truncate returns for a
cache with 30% faulty records, and Theorem 2 on the ledger with 256 dust records per route account."""
import sys, time
import numpy as np
import common as C, evr, real_data as RD, real_lean as RL
from check_invariants import check_dust, check_queries
from exp_real import N_INC
from exp_real_attacks import clean

evr.build_index = RL.index                                       # evr.make_cache re-indexes its faulty copy of the ledger


def gamma_max(L):
    """Largest number of non-empty value bands of an account; the band index is sorted by account, then by band."""
    v, band = L.src[L.b_eids], L.bseg.band
    first = np.r_[True, (v[1:] != v[:-1]) | (band[1:] != band[:-1])]
    return int(np.bincount(v[first]).max())


def make(L, D, **kw):
    return RL.Ctx(L, **{**C.TRG_CFG, **kw})


def main(seed):
    t0 = time.time()
    B = RL.load()
    L, iv, it = clean(B, seed)
    L.ord = np.arange(L.M)                                       # records are stored in execution order
    val = [L.incidents[i] for i in iv]
    w = C.learn(make(L, None), val, seed)[0]
    R = dict(seed=seed, w=w.tolist(), queries=check_queries(L, None, val + [L.incidents[i] for i in it], w, seed, make, gamma_max))
    print(seed, f'{time.time() - t0:.0f} s', R['queries'], flush=True)
    del L, val
    L = RD.inject(B, seed, n_incidents=N_INC, merge=RL.merge, n_dust=256)
    L.ord = np.arange(L.M)
    R['dust'] = check_dust(L, make(L, None))
    R['runtime_s'] = time.time() - t0
    print(seed, f'{time.time() - t0:.0f} s', R['dust'], flush=True)
    C.dump_atomic(R, f'{C.RES}/real_inv_seed{seed}.pkl')


if __name__ == '__main__':
    main(int(sys.argv[1]))

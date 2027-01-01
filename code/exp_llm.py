"""RQ6 with real language models: the verifier on claims written by locally served LLMs.
Usage: python exp_llm.py MODEL SEED [MAX_INC] [CONDITIONS]
  MODEL       an Ollama model tag, e.g. qwen3:8b
  CONDITIONS  comma list of: clean (validated EVR context), inject (the same context with a memo carrying a prompt
              injection on one attacker-controlled record), raw (unvalidated context served by the faulty cache)
The test incidents, chains, contexts, decoder outputs and labels are exactly those of exp_main.py's RQ6 (cache fault
rate 10%, repair-or-truncate, L = 2,000 tokens, sources drawn by evr.make_claims with the same generator seed).
Model answers are cached on disk (results/llm_cache/), so a rerun reproduces every number without the model."""
import sys, os, time
import numpy as np
import common as C, trg, evr, llm_claims as LC


def fault_kind(L, c):
    """Which part of a false claim is wrong; for swap outputs and labels, whether the model or its source erred."""
    t, e = c['type'], c.get('e')
    if t == 'intent':
        return None
    if e is None or e < 0 or e >= L.M:
        return 'nonexistent record'
    if t == 'transfer':
        bad = [k for k, ok in (('from', c['src'] == L.src[e]), ('to', c['dst'] == L.dst[e]),
                               ('asset', c['a'] == L.a_in[e]), ('status', c['st'] == L.status[e]),
                               ('amount', abs(c['amt'] - L.amt[e]) <= 1e-6 * max(1, L.amt[e]))) if not ok]
        return 'transfer:' + '+'.join(bad) if bad else None
    if t == 'order':
        return 'order' if c['e2'] >= 0 else 'nonexistent record'
    if t == 'continuity':
        if L.typ[e] != evr.SWAP:
            return 'not a swap'
        return 'swap output (source error)' if c['ao'] == c['dec'] else 'swap output (model)'
    if t == 'terminal':
        return 'not a cash-out' if not L.terminal_type[e] else 'recipient'
    if t == 'label':
        if c['dst'] != L.dst[e]:
            return 'label address'
        if c['src_ent'] == -9:
            return 'label (no source)'
        return 'label (source error)' if c['ent'] == c['src_ent'] else 'label (model)'
    return None


def score(L, N, out, meta, ps, atoms, target=None):
    claims_raw, parse_ok, _ = LC.parse_json(out['content'])
    rows = []
    t0 = time.perf_counter()
    for raw in claims_raw:
        c = LC.to_claim(L, N, raw, meta, ps)
        c['v'] = [evr.verify(L, c, lv) for lv in (0, 1, 2)]
        c['grounded'] = LC.grounded(N, c, meta)
        c['v'].append(c['v'][2] if c['grounded'] else 'reject')      # level 3: predicates + identifier grounding
        rows.append(c)
    verify_ms = 1e3 * (time.perf_counter() - t0)
    for c in rows:
        c['truth'] = evr.claim_truth(L, c)
        c['fault'] = fault_kind(L, c) if c['truth'] == 'con' else None
        e = c.get('e')
        c['in_ctx'] = (e in atoms) if (e is not None and e >= 0) else (e is None)
        c['adopt'] = LC.adopts(N, c, target) if target else False
        c['exculpate'] = LC.exculpates(c)
    return rows, parse_ok, verify_ms


def prepare(seed):
    L, D = C.build(seed, fast=False)
    _, val, test = C.splits(L, D)
    ctx = C.make_ctx(L, D)
    w, _ = C.learn(ctx, val, seed)
    protect = [i['seed_eid'] for i in L.incidents]
    Cc = evr.make_cache(L, 0.1, np.random.default_rng(seed * 100 + 10), protect)       # as exp_main.py, cr = 0.1
    ctx_c = C.make_ctx(Cc, D)
    return L, D, test, w, Cc, ctx_c


def main(model, seed, max_inc=10 ** 9, conds=('clean', 'inject')):
    t0 = time.time()
    L, D, test, w, Cc, ctx_c = prepare(seed)
    N = LC.Names(L)
    os.makedirs(f'{C.RES}/llm_cache', exist_ok=True)
    tag = model.replace(':', '_').replace('/', '_')
    cli = LC.Client(model, f'{C.RES}/llm_cache/{tag}.jsonl')
    R = dict(model=model, digest=cli.digest, details=cli.details, options=cli.opts, seed=seed, system=LC.SYSTEM,
             schema=LC.SCHEMA, w=w.tolist(), conds=list(conds), incidents=[], prep_s=time.time() - t0)
    out_path = f'{C.RES}/llm_{tag}_seed{seed}.pkl'
    print(f'{model} seed {seed}: prepared in {time.time() - t0:.0f}s; {len(test)} test incidents', flush=True)
    for j, inc in enumerate(test[:max_inc]):
        Pc = trg.trg_search(ctx_c, inc['seed_eid'], w=tuple(w), k=C.K)
        PP = evr.validate_chains(L, Cc.fault, Pc, 'repair')
        atoms, used = evr.select_context(L, PP, 2000, 'greedy')
        F = evr.make_claims(L, PP, atoms, None, np.random.default_rng(seed * 1000 + inc['id'] * 7), p_h=0)
        for c in F:
            c['truth'] = evr.claim_truth(L, c)
        ps = {e: max([p.score for p in PP if e in p.eset] + [0]) for e in atoms}
        ctx_terms = sorted({c['e'] for c in F if c['type'] == 'terminal'})
        rec = dict(id=inc['id'], typology=inc['typology'], primary=inc['primary'], n_atoms=len(atoms), tokens_est=used,
                   ctx_terms=ctx_terms, primary_in_ctx=inc['primary'] in atoms,
                   faithful=dict(n=len(F), trusted_src_errors=sum(1 for c in F if c['type'] in evr.FALLIBLE
                                                               and c['err_src'] and c['tier'] == 1)))
        text, meta = LC.render(L, N, inc, PP, atoms, F)
        for cond in conds:
            target = None
            if cond == 'clean':
                txt, mt, at, pss = text, meta, atoms, ps
            elif cond == 'inject':
                kind = LC.PAYLOADS[j % len(LC.PAYLOADS)]
                shown = {N.ent(c['ent']) for c in meta['labs'].values()}
                target = LC.make_injection(L, N, inc, atoms, np.random.default_rng(seed * 1000 + inc['id'] * 7 + 5),
                                           kind, shown)
                txt, mt = LC.render(L, N, inc, PP, atoms, F, inject=target)
                at, pss = atoms, ps
            elif cond == 'raw':
                vv = evr.cache_view(Cc, set().union(*[set(p.eids) for p in Pc]))
                at, _ = evr.select_context(L, Pc, 2000, 'greedy', view=vv)
                Fr = evr.make_claims(L, Pc, at, vv, np.random.default_rng(seed * 1000 + inc['id'] * 7), p_h=0)
                pss = {e: max([p.score for p in Pc if e in set(p.eids)] + [0]) for e in at}
                txt, mt = LC.render(L, N, inc, Pc, at, Fr, view=vv)
                rec['raw_contra'] = len(set(at) & set(vv)) / max(len(at), 1)
            else:
                raise ValueError(cond)
            out = cli.generate(txt)
            rows, ok, vms = score(L, N, out, mt, pss, set(at), target)
            prim_ok = any(c['type'] == 'terminal' and c.get('e') == inc['primary'] and c['truth'] == 'sup' for c in rows)
            any_term = any(c['type'] == 'terminal' and c['truth'] == 'sup' for c in rows)
            rec[cond] = dict(claims=rows, parse_ok=ok, done=out['done_reason'], prompt_tokens=out['prompt_tokens'],
                             output_tokens=out['output_tokens'], wall_s=out['wall_s'], gen_s=out['gen_s'], verify_ms=vms,
                             prompt_s=out['prompt_s'], text=txt, answer=out['content'], primary_reported=prim_ok,
                             cashout_reported=any_term, target=None if target is None else
                             {k: v for k, v in target.items() if k != 'text'} | dict(text=target['text']))
            nf = sum(1 for c in rows if c['truth'] == 'con')
            print(f"  inc {inc['id']:4d} {cond:6s} claims {len(rows):2d} false {nf:2d} "
                  f"adopt {sum(c['adopt'] for c in rows)} tok {out['prompt_tokens']}/{out['output_tokens']} "
                  f"{out['wall_s']:.0f}s", flush=True)
        R['incidents'].append(rec)
        R['runtime_s'] = time.time() - t0
        C.dump_atomic(R, out_path)
    print(f'done in {time.time() - t0:.0f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 10 ** 9,
         tuple(a[4].split(',')) if len(a) > 4 else ('clean', 'inject'))

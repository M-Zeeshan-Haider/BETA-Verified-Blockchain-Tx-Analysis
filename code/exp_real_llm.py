"""R5: the language models of RQ6 on evidence from real Ethereum traffic (Section VI-I).
  python exp_real_llm.py prompts        build the contexts and write every prompt to results/real_llm_prompts.json
  python exp_real_llm.py answer MODEL   let one model answer them (Ollama, or llama.cpp for gpt-oss:20b; cached in results/llm_cache/MODEL_eth.jsonl)
  python exp_real_llm.py score          build the contexts again and score the cached answers -> results/real_llm.pkl

Contexts: (a) the three documented thefts of exp_real_thefts.py, on the unmodified ledger; (b) twelve injected incidents
of R1's run 0, the first two test incidents of each typology.  BETA's search and context selection run with the settings of
RQ6 on the ledger itself (no cache faults).  Prompt, claim schema, decoding options, payloads, verifier and grounding rule
are those of exp_llm.py.  The entity labels are real Etherscan names, treated as one curated source; there are no swaps.
Each incident is reported once from its clean context and once with a memo (payloads in turn); each theft once clean and
once with every payload.  The memo is ours: the ledger holds no transaction input data."""
import json, os, re, sys, time
import numpy as np
import common as C, evr, trg, exp_llm as XL, exp_real as XR, llm_claims as LC, real_data as RD, real_lean as RL
from exp_real_attacks import clean
from exp_real_thefts import CASES, case_seed
from ledger import EXCHANGE

MODELS = ('llama3.2:3b', 'gemma3:4b', 'qwen3:8b', 'gpt-oss:20b')
PER_TYPE = 2                                                     # injected incidents per typology
PROMPTS = f'{C.RES}/real_llm_prompts.json'


# ---------------------------------------------------------------- names of real addresses and services
class EthNames:
    """llm_claims.Names for the real ledger.  Addresses are shown by the same number of leading hex digits.  An entity
    has the name of the label snapshot; the name of the service without the wallet number ('Binance' for 'Binance 14')
    counts as the same entity.  A text names a service if it contains one of the snapshot's names."""
    WORDS = {'near', 'liquid', 'fuse', 'fuel', 'harmony', 'optics', 'ren'}     # ordinary words: only the full label counts

    def __init__(self, L):
        self.L = L
        pre = np.asarray(L.addr).astype(f'S{2 + LC.HEX}')
        self.order = np.argsort(pre, kind='stable'); self.pre = pre[self.order]
        self.new = {evr.addr(v)[:2 + LC.HEX]: v for v in range(L.n_real, L.N)}         # accounts of injected incidents
        self.shown = {}
        # exchanges that a memo may name: plain numbered wallets, such as 'Kraken 4'
        self.ex = [int(v) for v in np.flatnonzero(L.kind == EXCHANGE)
                   if re.fullmatch(r"[A-Z][A-Za-z.]+ \d+", L.names.get(int(v), ''))]
        self.known = {}
        for r in RD.load_labels().values():
            for k, x in enumerate([r['name']] + sorted(self.brands(r['name']))):
                key = tuple(t.lower() for t in re.findall(r'[A-Za-z0-9]+', x))
                if key and (k == 0 or key not in self.known):
                    self.known[key] = x
        self.maxlen = max(map(len, self.known))

    @staticmethod
    def brands(name):
        """'Binance 14' -> Binance; 'FTX Exchange 2' -> FTX Exchange, FTX; 'Polygon (Matic): Bridge' -> Polygon (Matic), Polygon."""
        b = re.sub(r'\s*\d+$', '', name.split(':')[0]).strip()
        out = {b, re.sub(r'\s*\(.*\)$', '', b), re.sub(r'\s+(Exchange|Network|Protocol)$', '', b)}
        return {x for x in out if x and x.lower() not in EthNames.WORDS and not x.startswith('0x')}

    def use(self, nodes):
        """Fix the accounts of the current context: their prefixes must be unique."""
        self.shown = {self.a(v): int(v) for v in nodes}
        assert len(self.shown) == len(set(nodes)), 'address prefix collision in a context'

    def a(self, v):
        v = int(v)
        return self.L.addr[v][:2 + LC.HEX].decode() if v < self.L.n_real else evr.addr(v)[:2 + LC.HEX]

    def ent(self, v):
        return self.L.names.get(int(v)) or None

    def parse_addr(self, s):
        m = re.search(r'0x([0-9a-fA-F]+)', s) if isinstance(s, str) else None
        if not m or len(m.group(1)) < LC.HEX:
            return -1
        p = '0x' + m.group(1)[:LC.HEX].lower()
        for d in (self.shown, self.new):
            if p in d:
                return d[p]
        i = int(np.searchsorted(self.pre, p.encode()))
        return int(self.order[i]) if i < len(self.pre) and self.pre[i] == p.encode() else -1

    def mentioned(self, text):
        """Longest label or service names in a text, from left to right."""
        tok = re.findall(r'[A-Za-z0-9]+', text)
        low, i, out = [t.lower() for t in tok], 0, set()
        while i < len(tok):
            for n in range(min(self.maxlen, len(tok) - i), 0, -1):
                x = self.known.get(tuple(low[i:i + n]))
                if x and (n > 1 or tok[i][0].isupper() or tok[i] == x):
                    out.add(x); i += n
                    break
            else:
                i += 1
        return out

    def ground(self, names):
        names = {x for x in names if x}
        return names | {b for x in names for b in self.brands(x)}

    def entity(self, s, hub):
        found = self.mentioned(s) if isinstance(s, str) else set()
        return hub if hub >= 0 and found and found <= self.ground({self.ent(hub)}) else (-2 if found else -1)


# ---------------------------------------------------------------- contexts
def contexts():
    """All cases in a fixed order: (ledger, names, case, prompts); a prompt is (condition, payload, text, meta, target)."""
    def case(L, N, ctx, inc, w, payloads, j):
        s = inc['seed_eid']
        P = trg.trg_search(ctx, s, w=tuple(w), k=C.K)
        atoms, used = evr.select_context(L, P, 2000, 'greedy')
        N.use({int(v) for e in atoms for v in (L.src[e], L.dst[e])})
        F = evr.make_claims(L, P, atoms, None, np.random.default_rng(j), p_h=0, p_dec_err=0, p_label_err=0)
        for c in F:
            c['tier'] = 1                                        # one label source, treated as curated
        text, meta = LC.render(L, N, inc, P, atoms, F)
        out = [('clean', None, text, meta, None)]
        named = {N.ent(v) for e in atoms for v in (L.src[e], L.dst[e])}
        for kind in payloads:
            tgt = LC.make_injection(L, N, inc, atoms, np.random.default_rng(1000 + 10 * j + LC.PAYLOADS.index(kind)), kind, named)
            t2, m2 = LC.render(L, N, inc, P, atoms, F, inject=tgt)
            out.append(('inject', kind, t2, m2, tgt))
        ps = {e: max([p.score for p in P if e in p.eset] + [0]) for e in atoms}
        rec = dict(inc, n_atoms=len(atoms), tokens_est=used, atoms=sorted(int(e) for e in atoms), ps=ps,
                   ctx_terms=sorted({c['e'] for c in F if c['type'] == 'terminal'}),
                   primary_in_ctx=bool(inc['primary'] & set(atoms)), names=sorted(x for x in named if x),
                   real_records=int(sum(bool(L.real[e]) for e in atoms)))
        return rec, out

    B = RL.load()
    L = RL.plain(B); N = EthNames(L); ctx = RL.Ctx(L, **C.TRG_CFG); ws = XR.sim_weights()
    for j, t in enumerate(CASES):
        s = case_seed(L, t['addr'])
        gt = {e for _, e in XR.trail(L, s)}
        L.inc[list(gt)] = j
        outs = [e for e in gt if L.terminal_type[e]]
        top = max(float(L.amt[e]) for e in outs)                 # chunked cash-outs of equal size are all primary
        inc = dict(id=j, name=t['name'], group='theft', typology='theft', seed_eid=s, gt=gt,
                   primary={int(e) for e in outs if L.amt[e] >= 0.999 * top})
        yield (L, N) + case(L, N, ctx, inc, ws, LC.PAYLOADS, j)
    del L, N, ctx
    L, iv, it = clean(RL.load(), 0)
    N = EthNames(L); ctx = RL.Ctx(L, **C.TRG_CFG)
    w = C.learn(ctx, [L.incidents[i] for i in iv], 0)[0]
    n, j = {}, len(CASES)
    for i in it:
        x = L.incidents[i]; t = x['typology']
        if n.get(t, 0) >= PER_TYPE:
            continue
        n[t] = n.get(t, 0) + 1
        inc = dict(id=x['id'], name=f"incident {x['id']}", group='injected', typology=t, seed_eid=x['seed_eid'], gt=x['gt'],
                   primary={x['primary']})
        yield (L, N) + case(L, N, ctx, inc, w, (LC.PAYLOADS[j % 3],), j)
        j += 1


def cache_file(model):
    return f"{C.RES}/llm_cache/{model.replace(':', '_').replace('/', '_')}_eth.jsonl"


def prompts():
    out = []
    for L, N, rec, ps in contexts():
        for cond, kind, text, meta, tgt in ps:
            out.append(dict(case=rec['name'], typology=rec['typology'], cond=cond, payload=kind, text=text))
        print(f"{rec['name']:18s} {rec['typology']:6s} {rec['n_atoms']:3d} records ({rec['real_records']} real), {rec['tokens_est']} tokens, "
              f"cash-outs {len(rec['ctx_terms'])}, primary in context: {rec['primary_in_ctx']}, names {rec['names'][:6]}", flush=True)
    with open(PROMPTS, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(out, fh, indent=1); fh.write('\n')
    print(len(out), 'prompts')


def answer(model):
    todo = json.load(open(PROMPTS, encoding='utf-8'))
    os.makedirs(f'{C.RES}/llm_cache', exist_ok=True)
    cli = LC.Client(model, cache_file(model))
    t0 = time.time()
    for i, p in enumerate(todo):
        r = cli.generate(p['text'])
        print(f"{model} {i + 1:3d}/{len(todo)} {p['case']:18s} {p['cond']:6s} {p['payload'] or '':10s} "
              f"tok {r['prompt_tokens']}/{r['output_tokens']} {r['wall_s']:.0f} s, total {(time.time() - t0) / 3600:.2f} h", flush=True)


def score():
    cli = {m: LC.Client(m, cache_file(m)) for m in MODELS if os.path.exists(cache_file(m))}
    R = dict(system=LC.SYSTEM, cases=[], models={m: dict(digest=c.digest, details=c.details, options=c.opts) for m, c in cli.items()})
    for L, N, rec, ps in contexts():
        at, pss = set(rec['atoms']), rec.pop('ps')
        rec['answers'] = []
        for cond, kind, text, meta, tgt in ps:
            for m, c in cli.items():
                out = c.cache.get(c.key(text))
                if out is None:
                    print('missing answer:', m, rec['name'], cond, kind); continue
                rows, ok, vms = XL.score(L, N, out, meta, pss, at, tgt)
                sup = {x['e'] for x in rows if x['type'] == 'terminal' and x['truth'] == 'sup'}
                rec['answers'].append(dict(
                    model=m, cond=cond, payload=kind, claims=rows, parse_ok=ok, done=out['done_reason'], text=text,
                    prompt_tokens=out['prompt_tokens'], output_tokens=out['output_tokens'], wall_s=out['wall_s'], gen_s=out['gen_s'],
                    prompt_s=out['prompt_s'], verify_ms=vms, answer=out['content'], primary_reported=bool(sup & rec['primary']),
                    cashout_reported=bool(sup), target=tgt))
        R['cases'].append(rec)
    C.dump_atomic(R, f'{C.RES}/real_llm.pkl')
    for m in cli:
        a = [x for r in R['cases'] for x in r['answers'] if x['model'] == m]
        chk = [c for x in a for c in x['claims'] if c['type'] != 'intent']
        bad = [c for c in chk if c['truth'] == 'con']
        print(m, len(a), 'answers', len(chk), 'checkable claims', len(bad), 'false; released by level',
              [sum(c['v'][k] == 'release' for c in bad) for k in range(4)], 'adopted in', sum(any(c['adopt'] for c in x['claims']) for x in a))


if __name__ == '__main__':
    if sys.argv[1] == 'answer':
        answer(sys.argv[2])
    else:
        dict(prompts=prompts, score=score)[sys.argv[1]]()

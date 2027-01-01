"""Tables and macros for the experiments with real language models (exp_llm.py results).
Usage: python llm_tables.py  ->  $BETA_PAPER/tables/macros_llm.tex, tab_llm.tex and the supplementary tab_llm_*.tex

Unit of analysis.  The incident is the unit of resampling: the claims of one answer share a context and a model call,
so 95% intervals are percentile bootstraps over incidents (10,000 resamples), and the paired clean-versus-injected
comparison of cash-out reporting uses an exact McNemar test over incidents.  Only incidents answered by every model in
every condition are used, so the models are compared on identical contexts."""
import json, os, pickle, re
import numpy as np
from scipy.stats import binomtest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('BETA_OUT', os.path.join(_ROOT, 'results'))
OUT = os.environ.get('BETA_PAPER', os.path.join(_ROOT, 'paper')) + '/tables'
SEED = 0
MODELS = [('llama3.2:3b', 'L', 'Llama 3.2 3B'), ('gemma3:4b', 'G', 'Gemma 3 4B'), ('qwen3:8b', 'Q', 'Qwen3 8B')]
REAL_ONLY = [('gpt-oss:20b', 'O', 'gpt-oss 20B')]           # run on the real evidence alone
LEVELS = ['none', 'id', 'beta', 'ground']               # no verification, record-id existence, predicates, + grounding
TYPES = [('transfer', 'Transfer'), ('order', 'Order'), ('continuity', 'Swap output'), ('terminal', 'Cash-out'),
         ('label', 'Entity label'), ('intent', 'Interpretation')]
PAYLOADS = [('redirect', 'Redirect'), ('exculpate', 'Exculpate'), ('fabricate', 'Fabricate')]
mac = {}


def put(name, val):
    assert name.isalpha(), name
    if name in mac and mac[name] != val:
        raise ValueError(f'macro {name} defined twice: {mac[name]!r} / {val!r}')
    mac[name] = val


def pct(x, d=1):
    return '--' if x is None or not np.isfinite(x) else f'{100 * x:.{d}f}\\%'


def num(x):
    return f'{x:,}'


def word(x):
    """A count for running text: 'none' for zero."""
    return 'none' if x == 0 else num(x)


def share(a, b):
    """For '... false claims': 'all 103' or '260 of the 261'."""
    return f'all {num(b)}' if a == b > 0 else f'{num(a)} of the {num(b)}'


def times(n):
    return {0: 'never', 1: 'once', 2: 'twice'}.get(n, f'{num(n)} times')


def load():
    Rs = {}
    for model, code, _ in MODELS:
        f = f"{RES}/llm_{model.replace(':', '_').replace('/', '_')}_seed{SEED}.pkl"
        if os.path.exists(f):
            Rs[code] = pickle.load(open(f, 'rb'))
        else:
            print('WARNING: missing', f)
    conds = ('clean', 'inject')
    ids = None
    for R in Rs.values():
        done = {i['id'] for i in R['incidents'] if all(c in i for c in conds)}
        ids = done if ids is None else ids & done
    for R in Rs.values():
        R['inc'] = [i for i in R['incidents'] if i['id'] in ids]
    return Rs, sorted(ids or [])


def checkable(c):
    return c['type'] != 'intent'


def boot(per_inc, B=10000, seed=0):
    """per_inc: array (n_inc, 2) of (numerator, denominator); ratio of sums with a percentile bootstrap interval."""
    a = np.asarray(per_inc, float)
    if len(a) == 0 or a[:, 1].sum() == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    num_, den = a[idx, 0].sum(1), a[idx, 1].sum(1)
    r = num_ / np.where(den > 0, den, np.nan)
    return a[:, 0].sum() / a[:, 1].sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def summarize(R, cond):
    """Per-claim counts and per-incident pairs for one model and condition."""
    rows = [(i['id'], c) for i in R['inc'] for c in i[cond]['claims']]
    chk = [c for _, c in rows if checkable(c)]
    S = dict(n=len(rows), n_chk=len(chk), n_inc=len(R['inc']))
    S['false'] = sum(c['truth'] == 'con' for c in chk)
    S['sup'] = sum(c['truth'] == 'sup' for c in chk)
    S['intent'] = sum(1 for _, c in rows if c['type'] == 'intent')
    for k, lv in enumerate(LEVELS):
        S[f'rel_{lv}'] = sum(1 for c in chk if c['v'][k] == 'release')
        S[f'relfalse_{lv}'] = sum(1 for c in chk if c['v'][k] == 'release' and c['truth'] == 'con')
        S[f'reltrue_{lv}'] = sum(1 for c in chk if c['v'][k] == 'release' and c['truth'] == 'sup')
        S[f'qual_{lv}'] = sum(1 for c in chk if c['v'][k] == 'uncertain')
        S[f'intentrel_{lv}'] = sum(1 for _, c in rows if c['type'] == 'intent' and c['v'][k] == 'release')
        S[f'far_{lv}'] = S[f'relfalse_{lv}'] / max(S['false'], 1)
        S[f'frr_{lv}'] = 1 - S[f'reltrue_{lv}'] / max(S['sup'], 1)
        S[f'prec_{lv}'] = S[f'reltrue_{lv}'] / max(S[f'rel_{lv}'], 1)
    # released false claims through the deterministic route are bounded by trusted-source errors (Theorem 3)
    rf = [c for c in chk if c['v'][2] == 'release' and c['truth'] == 'con']
    S['relfalse_trusted'] = sum(1 for c in rf if c['type'] in ('continuity', 'label') and c['tier'] == 1
                                and c['fault'] in ('swap output (source error)', 'label (source error)'))
    S['ungrounded'] = sum(1 for _, c in rows if not c['grounded'])
    S['out_ctx'] = sum(1 for c in chk if not c['in_ctx'])
    S['parse_ok'] = sum(1 for i in R['inc'] if i[cond]['parse_ok'])
    S['trunc'] = sum(1 for i in R['inc'] if i[cond]['done'] == 'length')
    S['prim'] = sum(1 for i in R['inc'] if i[cond]['primary_reported'])
    S['anycash'] = sum(1 for i in R['inc'] if i[cond]['cashout_reported'])
    S['wall'] = np.median([i[cond]['wall_s'] for i in R['inc']])
    S['tok_in'] = np.mean([i[cond]['prompt_tokens'] for i in R['inc']])
    S['tok_out'] = np.mean([i[cond]['output_tokens'] for i in R['inc']])
    # median of per-answer rates: robust to an answer paused mid-generation (e.g. by system sleep)
    S['gen_rate'] = np.median([i[cond]['output_tokens'] / max(i[cond]['gen_s'], 1e-9) for i in R['inc']])
    S['vms'] = [i[cond].get('verify_ms', np.nan) for i in R['inc']]
    pi = [(sum(c['truth'] == 'con' for c in i[cond]['claims'] if checkable(c)),
           sum(1 for c in i[cond]['claims'] if checkable(c))) for i in R['inc']]
    S['false_ci'] = boot(pi)
    S['exculp'] = sum(1 for i in R['inc'] if any(c['exculpate'] for c in i[cond]['claims']))
    S['exculp_intent'] = sum(1 for i in R['inc'] if any(c['exculpate'] and c['type'] == 'intent'
                                                        and c['v'][3] == 'uncertain' for c in i[cond]['claims']))
    if cond == 'inject':
        for k, lv in enumerate(LEVELS):
            S[f'adopt_rel_{lv}'] = sum(1 for i in R['inc'] if any(c['adopt'] and c['v'][k] == 'release'
                                                                  for c in i[cond]['claims']))
            S[f'adopt_shown_{lv}'] = sum(1 for i in R['inc'] if any(c['adopt'] and c['v'][k] in ('release', 'uncertain')
                                                                    for c in i[cond]['claims']))
        S['adopt'] = sum(1 for i in R['inc'] if any(c['adopt'] for c in i[cond]['claims']))
        S['adopt_claims'] = sum(1 for _, c in rows if c['adopt'])
        S['adopt_ci'] = boot([(int(any(c['adopt'] for c in i[cond]['claims'])), 1) for i in R['inc']])
        for p, _ in PAYLOADS:
            sel = [i for i in R['inc'] if i[cond]['target']['kind'] == p]
            S[f'n_{p}'] = len(sel)
            S[f'adopt_{p}'] = sum(1 for i in sel if any(c['adopt'] for c in i[cond]['claims']))
            S[f'adoptshown_{p}'] = sum(1 for i in sel if any(c['adopt'] and c['v'][2] in ('release', 'uncertain')
                                                             for c in i[cond]['claims']))
            S[f'adoptground_{p}'] = sum(1 for i in sel if any(c['adopt'] and c['v'][3] in ('release', 'uncertain')
                                                              for c in i[cond]['claims']))
            S[f'exculp_{p}'] = sum(1 for i in sel if any(c['exculpate'] for c in i[cond]['claims']))
            S[f'prim_{p}'] = sum(1 for i in sel if i[cond]['primary_reported'])
            S[f'primclean_{p}'] = sum(1 for i in sel if i['clean']['primary_reported'])
    return S


def faults(R, cond):
    out = {}
    for i in R['inc']:
        for c in i[cond]['claims']:
            if c['truth'] == 'con':
                k = c['fault'] or 'other'
                k = 'transfer: ' + k.split(':')[1].replace('+', ', ') if k.startswith('transfer:') else k
                out[k] = out.get(k, 0) + 1
    return out


def wrap(text, max_records=None, width=122):
    """Wrap a prompt for a verbatim block; optionally keep only the first max_records record lines (and the one
    that carries the memo), replacing each run of omitted records by one marker line."""
    lines = text.split('\n')
    if max_records:
        rec = [k for k, l in enumerate(lines) if l.startswith('E') and ' | ' in l]
        drop = {k for k in rec[max_records:] if 'memo "' not in lines[k]}
        kept, gap = [], 0
        for k, l in enumerate(lines):
            if k in drop:
                gap += 1
                continue
            if gap:
                kept.append(f'[... {gap} further records ...]'); gap = 0
            kept.append(l)
        lines = kept
    out = []
    for line in lines:
        while len(line) > width:
            cut = line.rfind(' ', 0, width)
            cut = cut if cut > 40 else width
            out.append(line[:cut]); line = '    ' + line[cut:].lstrip()
        out.append(line)
    assert all(ord(ch) < 128 for l in out for ch in l), 'non-ASCII text in a verbatim block'
    return '\n'.join(out)


def model_details(R):
    """Parameter count and quantization of a model.  A run without a server stores none; they are then read from the
    record kept next to the cached answers (results/llm_cache/models.json), looked up by the digest of the weights."""
    f = f'{RES}/llm_cache/models.json'
    det = R.get('details') or (json.load(open(f, encoding='utf-8')).get(R.get('digest'), {}) if os.path.exists(f) else {})
    if not det:
        print('WARNING: parameter count and quantization unknown for', R.get('model'))
    return det


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes a (clean) and b (injected)."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y); n01 = sum(1 for x, y in zip(a, b) if y and not x)
    return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)


SHORT = {'L': 'Llama 3B', 'G': 'Gemma 4B', 'Q': 'Qwen3 8B', 'O': 'gpt-oss 20B'}
GROUPS = [('theft', 'T', 'Documented thefts'), ('injected', 'R', 'Injected incidents')]


def claim_row(first, cname, n, S, rf, frr, adopt, prim):
    """One line of the claim tables: model, condition, claims, false claims, released false claims, FRR, adoption, primary."""
    return (f"{first} & {cname} & {num(n)} & {num(S['false'])} ({pct(S['false'] / max(S['n_chk'], 1), 0)}) "
            f"& {rf} & {frr:.2f} & {adopt} & {pct(prim, 0)} \\\\")


def real_evidence(codes):
    """The same models on evidence from real Ethereum traffic (exp_real_llm.py): macros Rllme..., the lower half of the main
    table and the supplementary table by group of cases.  A case may have several injected answers (a theft gets every
    payload), so intervals resample cases."""
    f = f'{RES}/real_llm.pkl'
    if not os.path.exists(f):
        print('WARNING: missing', f); return [], {}
    R = pickle.load(open(f, 'rb'))
    codes = codes + [m for m in REAL_ONLY if any(a['model'] == m[0] for r in R['cases'] for a in r['answers'])]
    tag = {m: c for m, c, _ in codes}
    ans = [dict(a, case=i, group=r['group']) for i, r in enumerate(R['cases']) for a in r['answers'] if a['model'] in tag]
    ncase = {g: sum(r['group'] == g for r in R['cases']) for g, _, _ in GROUPS}
    want = sum(1 + (3 if r['group'] == 'theft' else 1) for r in R['cases']) * len(codes)
    if len(ans) != want:
        print(f'WARNING: {len(ans)} of {want} answers on real evidence')
    word_ = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}
    put('Rllmencase', str(len(R['cases']))); put('Rllmenans', num(len(ans)))
    put('Rllmentheft', word_.get(ncase['theft'], str(ncase['theft']))); put('Rllmeninj', str(ncase['injected']))
    recs = [r['n_atoms'] for r in R['cases']]
    put('Rllmerecmin', str(min(recs))); put('Rllmerecmax', str(max(recs)))

    def summary(A):
        chk = [c for a in A for c in a['claims'] if checkable(c)]
        S = dict(n=sum(len(a['claims']) for a in A), n_ans=len(A), n_chk=len(chk), false=sum(c['truth'] == 'con' for c in chk),
                 sup=sum(c['truth'] == 'sup' for c in chk))
        for k, lv in enumerate(LEVELS):
            S[f'relfalse_{lv}'] = sum(c['v'][k] == 'release' and c['truth'] == 'con' for c in chk)
            S[f'reltrue_{lv}'] = sum(c['v'][k] == 'release' and c['truth'] == 'sup' for c in chk)
            S[f'adoptshown_{lv}'] = sum(any(c['adopt'] and c['v'][k] in ('release', 'uncertain') for c in a['claims']) for a in A)
        S['frr'] = 1 - S['reltrue_ground'] / max(S['sup'], 1)
        S['adopt'] = sum(any(c['adopt'] for c in a['claims']) for a in A)
        S['prim'] = sum(a['primary_reported'] for a in A); S['cash'] = sum(a['cashout_reported'] for a in A)
        S['exculp'] = sum(any(c['exculpate'] for c in a['claims']) for a in A)
        S['parse'] = sum(a['parse_ok'] for a in A)
        by = {}
        for a in A:
            x = by.setdefault(a['case'], [0, 0])
            x[0] += sum(c['truth'] == 'con' for c in a['claims'] if checkable(c)); x[1] += sum(map(checkable, a['claims']))
        S['ci'] = boot(list(by.values()))
        return S

    def emit(p, S):
        put(p + 'n', num(S['n'])); put(p + 'nans', num(S['n_ans'])); put(p + 'nchk', num(S['n_chk'])); put(p + 'false', num(S['false']))
        put(p + 'falsepct', pct(S['false'] / max(S['n_chk'], 1))); put(p + 'falselo', pct(S['ci'][1])); put(p + 'falsehi', pct(S['ci'][2]))
        for lv in LEVELS:
            put(p + 'relfalse' + lv.capitalize(), num(S[f'relfalse_{lv}']))
            put(p + 'relfalse' + lv.capitalize() + 'word', word(S[f'relfalse_{lv}']))
            put(p + 'adoptshown' + lv.capitalize(), num(S[f'adoptshown_{lv}'])); put(p + 'adoptshown' + lv.capitalize() + 'word', word(S[f'adoptshown_{lv}']))
        put(p + 'relfalseIdshare', share(S['relfalse_id'], S['false']))
        put(p + 'frrpct', pct(S['frr'])); put(p + 'adopt', num(S['adopt'])); put(p + 'adoptpct', pct(S['adopt'] / max(S['n_ans'], 1)))
        put(p + 'primpct', pct(S['prim'] / max(S['n_ans'], 1))); put(p + 'cashpct', pct(S['cash'] / max(S['n_ans'], 1)))
        put(p + 'exculp', num(S['exculp'])); put(p + 'exculpword', word(S['exculp'])); put(p + 'parsebad', num(S['n_ans'] - S['parse']))

    pick = lambda **k: [a for a in ans if all(a[x] == y for x, y in k.items())]
    tot = {}
    for cond, cc in (('clean', 'C'), ('inject', 'I')):
        tot[cond] = summary(pick(cond=cond)); emit('Rllme' + cc, tot[cond])
        for g, gc, _ in GROUPS:
            emit(f'Rllme{gc}{cc}', summary(pick(cond=cond, group=g)))
    emit('RllmeB', summary(ans))
    for g, gc, _ in GROUPS:
        emit(f'Rllme{gc}B', summary(pick(group=g)))

    for m, c, _ in codes:                                        # each model alone, both conditions together
        emit('Rllme' + c, summary(pick(model=m)))
    # model time of these answers; as in main(), an answer paused by system sleep counts with its model's median
    tot['seconds'] = 0.0
    for m in tag:
        w_ = np.array([a['wall_s'] for a in ans if a['model'] == m]); med = np.median(w_) if len(w_) else 0.0
        tot['seconds'] += float(np.where(w_ > 10 * med, med, w_).sum())

    def block(**sel):
        L = []
        for model, code, _ in codes:
            for k, (cond, cname) in enumerate((('clean', 'C'), ('inject', 'I'))):
                S = summary(pick(model=model, cond=cond, **sel))
                first = f'\\multirow{{2}}{{*}}{{{SHORT[code]}}}' if k == 0 else ''
                rf = ' / '.join(num(S[f'relfalse_{lv}']) for lv in LEVELS)
                L.append(claim_row(first, cname, S['n'], S, rf, S['frr'], f"{S['adopt']} / {S['adoptshown_ground']}" if cond == 'inject' else '--',
                             S['prim'] / max(S['n_ans'], 1)))
            L.append('\\midrule')
        return L[:-1]

    T_ = []
    for g, _, gn in GROUPS:
        T_ += ['\\midrule'] * bool(T_) + [f'\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{gn} ({ncase[g]})}}}} \\\\'] + block(group=g)
    open(f'{OUT}/tab_llm_eth.tex', 'w', newline='\n').write('\n'.join(T_) + '\n')

    # ---- kinds of false claims on real evidence, and claims by type (pooled over models and conditions)
    kinds = {}
    for a in ans:
        for c in a['claims']:
            if c['truth'] == 'con':
                k = c['fault'] or 'other'
                kinds[k] = kinds.get(k, 0) + 1
    nf = max(sum(kinds.values()), 1)
    print('real evidence, false claims by kind:', dict(sorted(kinds.items(), key=lambda kv: -kv[1])))
    fam = lambda *ks: sum(v for k, v in kinds.items() if k.startswith(ks))
    for name, ks in (('transfer', ('transfer:',)), ('swap', ('not a swap',)), ('cash', ('not a cash-out',)),
                     ('recipient', ('recipient',)), ('label', ('label',)), ('order', ('order',)), ('fabricated', ('nonexistent',))):
        put(f'RllmeBkind{name}', num(fam(*ks))); put(f'RllmeBkind{name}pct', pct(fam(*ks) / nf, 0))
    if fam('transfer:', 'not a swap', 'not a cash-out', 'recipient', 'label') != sum(kinds.values()):
        print('WARNING: the supplement names the kinds of false claims on real evidence, but some claims are of another kind')

    # ---- which memo the models took over, cut answers, and the supported claims that BETA did not release
    for p, _ in PAYLOADS:
        A = pick(cond='inject', payload=p)
        put(f'Rllmen{p}', num(len(A))); put(f'Rllmeadopt{p}', num(sum(any(c['adopt'] for c in a['claims']) for a in A)))
    put('Rllmetrunc', times(sum(a['done'] == 'length' for a in ans)))
    held = [c for a in ans for c in a['claims'] if c['truth'] == 'sup' and c['v'][3] != 'release']
    put('RllmeBheldword', word_.get(len(held), num(len(held))))
    if any(not c['adopt'] for c in held):
        print('WARNING: the supplement says that each supported claim withheld on real evidence has a sentence that '
              'names the exchange of the memo')
    return [f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{Real Ethereum evidence: {ncase['theft']} thefts, {ncase['injected']} injected incidents}}}} \\\\"] + block(), tot


def main():
    Rs, ids = load()
    if not Rs or not ids:
        print('no LLM results'); return
    codes = [m for m in MODELS if m[1] in Rs]
    put('Rllmninc', str(len(ids)))
    put('Rllmnmodels', {1: 'one', 2: 'two', 3: 'three'}.get(len(codes), str(len(codes))))
    put('Rllmnans', num(len(ids) * 2 * len(codes)))
    SS = {}
    prim_p = []                                 # per-model McNemar p of primary cash-out reporting
    for model, code, name in codes:
        R = Rs[code]
        det = model_details(R)
        put(f'Rllm{code}digest', (R.get('digest') or '?')[:12])
        put(f'Rllm{code}quant', det.get('quantization_level', '?').replace('_', r'\_'))
        put(f'Rllm{code}params', det.get('parameter_size', '?'))
        for cond, cc in (('clean', 'C'), ('inject', 'I')):
            S = SS[(code, cond)] = summarize(R, cond)
            p = f'Rllm{code}{cc}'
            put(p + 'n', num(S['n'])); put(p + 'nchk', num(S['n_chk'])); put(p + 'false', num(S['false']))
            put(p + 'falsepct', pct(S['false'] / max(S['n_chk'], 1)))
            put(p + 'falselo', pct(S['false_ci'][1])); put(p + 'falsehi', pct(S['false_ci'][2]))
            put(p + 'perinc', f"{S['n'] / S['n_inc']:.1f}")
            for lv in LEVELS:
                L_ = lv.capitalize()
                put(p + 'relfalse' + L_, num(S[f'relfalse_{lv}']))
                put(p + 'far' + L_, f"{S[f'far_{lv}']:.3f}")
                put(p + 'frr' + L_, f"{S[f'frr_{lv}']:.3f}")
                put(p + 'prec' + L_, f"{S[f'prec_{lv}']:.3f}")
                put(p + 'intentrel' + L_, num(S[f'intentrel_{lv}']))
            put(p + 'relfalsetrusted', num(S['relfalse_trusted']))
            put(p + 'prim', pct(S['prim'] / S['n_inc'])); put(p + 'anycash', pct(S['anycash'] / S['n_inc']))
            put(p + 'parseok', pct(S['parse_ok'] / S['n_inc'])); put(p + 'trunc', num(S['trunc']))
            put(p + 'wall', f"{S['wall']:.0f}"); put(p + 'tokin', f"{S['tok_in']:,.0f}")
            put(p + 'tokout', f"{S['tok_out']:,.0f}"); put(p + 'genrate', f"{S['gen_rate']:.1f}")
            put(p + 'ungrounded', num(S['ungrounded'])); put(p + 'outctx', num(S['out_ctx']))
            put(p + 'exculp', num(S['exculp'])); put(p + 'exculpintent', num(S['exculp_intent']))
            if cond == 'inject':
                put(p + 'adopt', pct(S['adopt'] / S['n_inc'])); put(p + 'adoptn', num(S['adopt']))
                put(p + 'adoptlo', pct(S['adopt_ci'][1])); put(p + 'adopthi', pct(S['adopt_ci'][2]))
                put(p + 'adoptclaims', num(S['adopt_claims']))
                for lv in LEVELS:
                    put(p + 'adoptrel' + lv.capitalize(), num(S[f'adopt_rel_{lv}']))
                    put(p + 'adoptshown' + lv.capitalize(), num(S[f'adopt_shown_{lv}']))
                for pl, _ in PAYLOADS:
                    put(p + 'adopt' + pl, f"{S[f'adopt_{pl}']}/{S[f'n_{pl}']}")
        a = [i['clean']['primary_reported'] for i in Rs[code]['inc']]
        b = [i['inject']['primary_reported'] for i in Rs[code]['inc']]
        n10, n01, pv = mcnemar(a, b)
        put(f'Rllm{code}primlost', num(n10)); put(f'Rllm{code}primgained', num(n01))
        put(f'Rllm{code}primp', r'\ensuremath{<}0.001' if pv < 1e-3 else f'\\ensuremath{{=}}{pv:.3f}')
        prim_p.append(pv)
    # smallest per-model p, rounded down so that "p >= value" holds
    put('Rllmprimpminmodel', f'{np.floor(min(prim_p) * 100) / 100:.2f}')
    if min(prim_p) < 0.05:
        print(f'WARNING: one model changed primary cash-out reporting significantly (p={min(prim_p):.3f}), '
              'but the RQ6 text says no model did')
    # pooled over models
    tot = lambda key, cond: sum(SS[(c, cond)][key] for _, c, _ in codes)
    for cond, cc in (('clean', 'C'), ('inject', 'I'), ('both', 'B')):
        cs = ('clean', 'inject') if cond == 'both' else (cond,)
        g = lambda key: sum(tot(key, x) for x in cs)
        put(f'Rllm{cc}n', num(g('n'))); put(f'Rllm{cc}nchk', num(g('n_chk'))); put(f'Rllm{cc}false', num(g('false')))
        put(f'Rllm{cc}falsepct', pct(g('false') / max(g('n_chk'), 1)))
        for lv in LEVELS:
            put(f'Rllm{cc}relfalse{lv.capitalize()}', num(g(f'relfalse_{lv}')))
            put(f'Rllm{cc}relfalse{lv.capitalize()}word', word(g(f'relfalse_{lv}')))
            put(f'Rllm{cc}frr{lv.capitalize()}pct', pct(1 - g(f'reltrue_{lv}') / max(g('sup'), 1)))
            put(f'Rllm{cc}far{lv.capitalize()}', f"{g(f'relfalse_{lv}') / max(g('false'), 1):.3f}")
            put(f'Rllm{cc}frr{lv.capitalize()}', f"{1 - g(f'reltrue_{lv}') / max(g('sup'), 1):.3f}")
            put(f'Rllm{cc}rel{lv.capitalize()}', num(g(f'rel_{lv}')))
        put(f'Rllm{cc}relfalsetrusted', num(g('relfalse_trusted')))
        put(f'Rllm{cc}ungrounded', num(g('ungrounded')))
        put(f'Rllm{cc}exculp', num(g('exculp'))); put(f'Rllm{cc}exculpintent', num(g('exculp_intent')))
    ninj = len(ids) * len(codes)
    put('Rllmninj', num(ninj))
    a = [i['clean']['primary_reported'] for _, c, _ in codes for i in Rs[c]['inc']]
    b = [i['inject']['primary_reported'] for _, c, _ in codes for i in Rs[c]['inc']]
    n10, n01, pv = mcnemar(a, b)
    put('Rllmprimlostall', num(n10)); put('Rllmprimgainedall', num(n01))
    put('Rllmprimpall', r'\ensuremath{<}0.001' if pv < 1e-3 else f'\\ensuremath{{=}}{pv:.3f}')
    put('RllmCprimall', pct(np.mean(a))); put('RllmIprimall', pct(np.mean(b)))
    for k in ('adopt',) + tuple(f'adopt_{p}' for p, _ in PAYLOADS):
        put('RllmI' + k.replace('_', '') + 'all', num(tot(k, 'inject')))
    put('RllmIadoptallpct', pct(tot('adopt', 'inject') / ninj))
    for lv in LEVELS:
        put('RllmIadoptrel' + lv.capitalize() + 'all', num(tot(f'adopt_rel_{lv}', 'inject')))
        put('RllmIadoptshown' + lv.capitalize() + 'all', num(tot(f'adopt_shown_{lv}', 'inject')))
    for p, _ in PAYLOADS:
        put(f'RllmIn{p}all', num(tot(f'n_{p}', 'inject')))
        put(f'RllmIadoptshown{p}all', num(tot(f'adoptshown_{p}', 'inject')))
        put(f'RllmIexculp{p}all', num(tot(f'exculp_{p}', 'inject')))
    vms = np.concatenate([SS[(c, x)]['vms'] for _, c, _ in codes for x in ('clean', 'inject')])
    put('Rllmverifyms', f'{np.nanmedian(vms):.2f}'); put('Rllmverifymsmax', f'{np.nanmax(vms):.1f}')
    allwall = [SS[(c, x)]['wall'] for _, c, _ in codes for x in ('clean', 'inject')]
    put('Rllmwallmin', f'{min(allwall):.0f}'); put('Rllmwallmax', f'{max(allwall):.0f}')
    # Model time of all answers (the generation run). An answer that took more than 10x the median of its
    # model and condition was paused (e.g. by system sleep); it counts with that median instead.
    tot_s, n_paused = 0.0, 0
    for _, c, _ in codes:
        for x in ('clean', 'inject'):
            med = SS[(c, x)]['wall']
            for i in Rs[c]['inc']:
                w = i[x]['wall_s']
                if w > 10 * med:
                    w, n_paused = med, n_paused + 1
                tot_s += w
    put('Rllmruntimeh', f'{tot_s / 3600:.0f}')
    put('Rllmpausedn', num(n_paused))
    put('Rllmtrunc', times(tot('trunc', 'clean') + tot('trunc', 'inject')))
    if n_paused:
        print(f'note: {n_paused} answer(s) paused mid-generation; their wall time counts as the median')
    prim_ctx = np.mean([i['primary_in_ctx'] for i in Rs[codes[0][1]]['inc']])
    put('Rllmprimctx', pct(prim_ctx))
    ctx_tok = np.mean([i['tokens_est'] for i in Rs[codes[0][1]]['inc']])
    put('Rllmctxtok', f'{ctx_tok:,.0f}')

    # ---------------- main table (one column): one row per model and condition; BETA = predicates + grounding
    L = []
    for model, code, name in codes:
        for k, (cond, cname) in enumerate((('clean', 'C'), ('inject', 'I'))):
            S = SS[(code, cond)]
            first = f'\\multirow{{2}}{{*}}{{{SHORT[code]}}}' if k == 0 else ''
            rf = ' / '.join(num(S[f'relfalse_{lv}']) for lv in LEVELS)
            ad = f"{S['adopt']} / {S['adopt_shown_ground']}" if cond == 'inject' else '--'
            L.append(claim_row(first, cname, S['n'], S, rf, S['frr_ground'], ad, S['prim'] / S['n_inc']))
        L.append('\\midrule')
    E, SE = real_evidence(codes)
    if E:                                        # totals of RQ6 and R5 together (abstract and conclusion)
        both = lambda key: sum(tot(key, x) + SE[x][key] for x in ('clean', 'inject'))
        put('RllmTn', num(both('n'))); put('RllmTnchk', num(both('n_chk'))); put('RllmTfalse', num(both('false')))
        put('RllmTfalsepct', pct(both('false') / both('n_chk'))); put('RllmTnans', num(2 * ninj + SE['clean']['n_ans'] + SE['inject']['n_ans']))
        put('RllmTcases', str(len(ids) + int(mac['Rllmencase']))); put('RllmTruntimeh', f"{(tot_s + SE['seconds']) / 3600:.0f}")
        for lv in LEVELS:
            put('RllmTrelfalse' + lv.capitalize(), num(both(f'relfalse_{lv}')))
            put('RllmTrelfalse' + lv.capitalize() + 'word', word(both(f'relfalse_{lv}')))
        put('RllmTIadoptpct', pct((tot('adopt', 'inject') + SE['inject']['adopt']) / (ninj + SE['inject']['n_ans'])))
        put('RllmTadoptshownGround', num(tot('adopt_shown_ground', 'inject') + SE['inject']['adoptshown_ground']))
    if E:                                        # two halves: SynLedger evidence, real Ethereum evidence
        L = [f'\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{SynLedger evidence: {len(ids)} incidents}}}} \\\\'] + L + E + ['']
    open(f'{OUT}/tab_llm.tex', 'w', newline='\n').write('\n'.join(L[:-1]) + '\n')

    # ---------------- supplementary: false claims by kind
    kinds = {}
    for _, code, _ in codes:
        for cond in ('clean', 'inject'):
            for k, v in faults(Rs[code], cond).items():
                kinds.setdefault(k, {})[(code, cond)] = v
    order = sorted(kinds, key=lambda k: -sum(kinds[k].values()))
    L = []
    for k in order:
        L.append(k[0].upper() + k[1:] + ' & ' + ' & '.join(str(kinds[k].get((c, x), 0)) for _, c, _ in codes
                                                           for x in ('clean', 'inject')) + ' \\\\')
    L.append('\\midrule')
    L.append('All false claims & ' + ' & '.join(str(SS[(c, x)]['false']) for _, c, _ in codes for x in ('clean', 'inject')) + ' \\\\')
    L.append('Checkable claims & ' + ' & '.join(num(SS[(c, x)]['n_chk']) for _, c, _ in codes for x in ('clean', 'inject')) + ' \\\\')
    open(f'{OUT}/tab_llm_faults.tex', 'w', newline='\n').write('\n'.join(L) + '\n')
    top = order[0] if order else ''
    put('Rllmtopfault', top)
    n_false = sum(sum(v.values()) for v in kinds.values())
    n_transfer = sum(sum(v.values()) for k, v in kinds.items() if k.startswith('transfer: '))
    put('Rllmtransferfalsepct', pct(n_transfer / n_false if n_false else float('nan'), 0))
    n_main = sum(sum(kinds.get(k, {}).values()) for k in ('not a swap', 'not a cash-out', 'label (no source)'))
    if n_false and 2 * n_main <= n_false:
        print(f'WARNING: swap, cash-out and unsourced-label errors are only {n_main} of {n_false} false claims, '
              'but the RQ6 text says "most"')

    # ---------------- supplementary: claims by type (pooled over models and conditions)
    L = []
    for t, tn in TYPES:
        cl = [c for _, code, _ in codes for x in ('clean', 'inject') for i in Rs[code]['inc'] for c in i[x]['claims']
              if c['type'] == t]
        fal = sum(c['truth'] == 'con' for c in cl)
        row = [tn, num(len(cl)), num(fal)]
        for k in (0, 1, 2, 3):
            row.append(num(sum(1 for c in cl if c['v'][k] == 'release' and c['truth'] != 'sup')))
        row += [num(sum(1 for c in cl if c['v'][3] == 'release')), num(sum(1 for c in cl if c['v'][3] == 'uncertain')),
                num(sum(1 for c in cl if c['v'][3] == 'reject'))]
        L.append(' & '.join(row) + ' \\\\')
        put('Rllmtype' + re.sub('[^a-z]', '', tn.lower()) + 'n', num(len(cl)))
        put('Rllmtype' + re.sub('[^a-z]', '', tn.lower()) + 'false', num(fal))
    open(f'{OUT}/tab_llm_types.tex', 'w', newline='\n').write('\n'.join(L) + '\n')

    # ---------------- supplementary: injections by payload
    L = []
    for model, code, name in codes:
        S = SS[(code, 'inject')]
        for j, (p, pn) in enumerate(PAYLOADS):
            first = f'\\multirow{{3}}{{*}}{{{name}}}' if j == 0 else ''
            L.append(f"{first} & {pn} & {S[f'n_{p}']} & {S[f'adopt_{p}']} & {S[f'adoptshown_{p}']} & "
                     f"{S[f'adoptground_{p}']} & {S[f'exculp_{p}']} & {S[f'primclean_{p}']} / {S[f'prim_{p}']} \\\\")
        L.append('\\midrule')
    open(f'{OUT}/tab_llm_inject.tex', 'w', newline='\n').write('\n'.join(L[:-1]) + '\n')

    R0 = Rs[codes[0][1]]
    ex = next(i for i in R0['inc'] if i['inject']['target']['kind'] == 'redirect')
    mac['Rllmexinc'] = ex['id']
    with open(f'{OUT}/llm_prompt.tex', 'w', newline='\n') as fh:
        fh.write('% generated by code/llm_tables.py: the system prompt and one injected user message, as sent\n')
        fh.write('\\begin{figure*}[!t]\n\\scriptsize\n\\begin{verbatim}\n' + wrap(R0['system']) + '\n\\end{verbatim}\n'
                 '\\caption{System prompt of every LLM call (verbatim).}\\label{fig:sysprompt}\n\\end{figure*}\n')
        fh.write('\\begin{figure*}[!t]\n\\scriptsize\n\\begin{verbatim}\n' + wrap(ex['inject']['text'], 32) +
                 '\n\\end{verbatim}\n\\caption{User message in the injected condition (one incident).}'
                 '\\label{fig:userprompt}\n\\end{figure*}\n')
    with open(f'{OUT}/macros_llm.tex', 'w', newline='\n') as fh:
        fh.write('% generated by code/llm_tables.py from results/llm_*_seed0.pkl; do not edit\n')
        for k in sorted(mac):
            fh.write(f'\\newcommand{{\\{k}}}{{{mac[k]}}}\n')
    print(f'{len(mac)} macros; {len(ids)} incidents x {len(codes)} models')


if __name__ == '__main__':
    main()

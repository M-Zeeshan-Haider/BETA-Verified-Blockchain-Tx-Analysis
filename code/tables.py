"""Emit LaTeX tables and numeric macros from the experiment results (no hand transcription).
Usage: python tables.py   ->  $BETA_PAPER/tables/macros.tex and tab_*.tex

Statistics.  The dataset seed is the unit of replication: seeds are independent, whereas the test incidents of one
seed share a ledger, a detector and learned weights.  Tables report mean +- standard deviation over seeds.  A paired
comparison of TRG with a baseline uses the per-seed mean differences D_1..D_S: the point estimate is their mean (so it
equals the difference of the table means), the 95% interval is a percentile bootstrap over seeds (10,000 resamples)
and the p-value is a two-sided Wilcoxon signed-rank test on D_1..D_S, Holm-corrected over the eleven baselines within
each metric.  As a secondary, incident-level analysis over pooled test incidents we also compute exact McNemar tests
for binary outcomes (primary cash-out hit) and Wilcoxon signed-rank tests for continuous ones (F1, recall), with the
same Holm correction."""
import os, pickle
import numpy as np
from scipy.stats import wilcoxon, binomtest, t as student_t
import common as C

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('BETA_OUT', os.path.join(_ROOT, 'results'))
OUT = os.environ.get('BETA_PAPER', os.path.join(_ROOT, 'paper')) + '/tables'
os.makedirs(OUT, exist_ok=True)


def load_seeds(prefix, seeds):
    fs = [f'{RES}/{prefix}_seed{s}.pkl' for s in seeds]
    missing = [f for f in fs if not os.path.exists(f)]
    if missing:
        print(f'WARNING: {len(missing)} of {len(fs)} {prefix} results missing, e.g. {missing[0]}')
    return [pickle.load(open(f, 'rb')) for f in fs if os.path.exists(f)]


Rs = load_seeds('main', C.EVAL_SEEDS)
As = load_seeds('attacks', C.ATTACK_SEEDS)
SLs = load_seeds('slow', C.ATTACK_SEEDS)
INV = load_seeds('inv', C.EVAL_SEEDS)
mac = {}


def T(x):
    """number -> letters for macro names: 0.45 -> AEF, 64 -> GE."""
    s = f'{x}'.replace('.', '').replace('-', 'm')
    return ''.join('ABCDEFGHIJ'[int(c)] if c.isdigit() else c for c in s)


def ms(f, src=None):
    a = np.array([f(R) for R in (Rs if src is None else src)], float)
    return np.nanmean(a), np.nanstd(a, ddof=1) if np.sum(~np.isnan(a)) > 1 else 0.0


def ci95(vals):
    """Student-t 95% interval of a mean over seeds (half-width)."""
    a = np.asarray(vals, float); a = a[~np.isnan(a)]
    return float(student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def f3(x): return f'{x:.3f}'


def sd3(x):
    """Signed difference with three decimals; a nonzero value that rounds to zero keeps its sign with one more
    decimal (e.g. -0.0003), so that a confidence bound just below zero is not printed as '-0.000'."""
    s = f'{x:+.3f}'
    if s in ('+0.000', '-0.000') and x != 0:
        return f'{x:+.4f}'
    return '+0.000' if s == '-0.000' else s
def f2(x): return f'{x:.2f}'
def pct(x, d=1): return f'{100 * x:.{d}f}\\%'
def ci(x): return f'{x:,.0f}'


def fmt(m, s, d=3, bold=False):
    core = f'{m:.{d}f}'
    core = f'\\textbf{{{core}}}' if bold else core
    return f'{core}$\\pm${s:.{d}f}'


def put(name, val):
    name = name.replace('top3', 'topthree').replace('f1', 'fone')
    assert name.isalpha(), name
    if isinstance(val, str) and val[:1] == '-' and val[1:2].isdigit():
        val = r'\ensuremath{-}' + val[1:]  # a true minus sign, in text and in math mode
    if name in mac and mac[name] != val:
        raise ValueError(f'macro {name} defined twice: {mac[name]!r} / {val!r}')
    mac[name] = val


def pfmt(p):
    """p-value with its relation, for use as $p\\Rp...$ in math mode."""
    return r'\ensuremath{<}0.001' if p < 1e-3 else f'\\ensuremath{{=}}{p:.3f}'


def holm(pd):
    ps = sorted((p, k) for k, p in pd.items())
    adj, run = {}, 0.0
    for i, (p, k) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * p)); adj[k] = run
    return adj


def seed_range(seeds):
    s = sorted(seeds)
    return f'{s[0]}--{s[-1]}' if s == list(range(s[0], s[-1] + 1)) else ', '.join(map(str, s))


# ======================================================================= seeds and data
put('Rnseeds', str(len(Rs))); put('Rseedrange', seed_range([R['seed'] for R in Rs]))
put('Rnatkseeds', str(len(As))); put('Ratkseedrange', seed_range([A['seed'] for A in As]) if As else '--')
put('Rnsweepseeds', str(len(C.SWEEP_SEEDS))); put('Rsweepseedrange', seed_range(C.SWEEP_SEEDS))
put('Rdevseedrange', seed_range(C.DEV_SEEDS)); put('Rcalseed', str(C.CAL_SEED))
put('RdataN', ci(ms(lambda R: R['data']['N'])[0]))
put('RdataM', ci(ms(lambda R: R['data']['M'])[0]))
put('Rninc', str(Rs[0]['data']['n_inc']))
put('Rgtmean', f'{ms(lambda R: R["data"]["gt_mean"])[0]:.1f}')
put('Rlowrisk', ci(ms(lambda R: R['data']['lowrisk'])[0]))
put('Rntest', f'{ms(lambda R: R["n_test"])[0]:.0f}')
put('Rntesttotal', ci(sum(R['n_test'] for R in Rs)))
put('Rnval', f'{ms(lambda R: R["n_val"])[0]:.0f}')
put('Rnpairs', ci(ms(lambda R: R['n_pairs'])[0]))

# ======================================================================= detection
models = ['LR', 'MLP', 'RF', 'XGBoost', 'GraphSAGE', 'Ensemble']
keys = ['prec', 'rec', 'f1', 'roc', 'prauc']
best = {k: max(ms(lambda R: R['det'][m][k])[0] for m in models) for k in keys}
L = []
for m in models:
    cells = []
    for k in keys:
        mu, sd = ms(lambda R: R['det'][m][k]); cells.append(fmt(mu, sd, 3, f'{mu:.3f}' == f'{best[k]:.3f}'))   # ties at display precision
    L.append(f'{m} & ' + ' & '.join(cells) + r' \\')
open(f'{OUT}/tab_detect.tex', 'w', newline='\n').write('\n'.join(L))
for m, t in [('Ensemble', 'ENS'), ('GraphSAGE', 'SAGE'), ('XGBoost', 'XGB'), ('RF', 'RF'), ('LR', 'LR'), ('MLP', 'MLP')]:
    for k in keys:
        put(f'Rdet{t}{k}', f3(ms(lambda R: R['det'][m][k])[0]))
for role, t in [('benign', 'benign'), ('lowrisk_mule', 'mule'), ('attacker', 'attacker'), ('sybil', 'sybil')]:
    put(f'Rrisk{t}', f2(ms(lambda R: R['risk_roles'][role][2])[0]))

# ======================================================================= evidence recovery
METH = ['BFS', 'Random walk', 'Poison', 'FIFO', 'Haircut', 'APPR', 'TTR', 'Risk-guided beam', 'Embedding-guided beam',
        'Value-guided beam', 'TRG-U', 'TRG-L']
TAG = {'BFS': 'BFS', 'Random walk': 'RW', 'Poison': 'POI', 'FIFO': 'FIFO', 'Haircut': 'HC', 'APPR': 'APPR', 'TTR': 'TTR',
       'Risk-guided beam': 'RISK', 'Embedding-guided beam': 'EMB', 'Value-guided beam': 'VAL', 'TRG-U': 'TRGU', 'TRG-L': 'TRGL'}
NAME = {'BFS': 'Chronological BFS', 'Random walk': 'Random walk', 'Poison': 'Poison taint~\\cite{moser2014}',
        'FIFO': 'FIFO taint~\\cite{anderson2018legal}', 'Haircut': 'Haircut taint~\\cite{moser2014}',
        'APPR': 'APPR~\\cite{andersen2006}', 'TTR': 'TTR (TRacer-style)~\\cite{wu2022tracer}',
        'Risk-guided beam': 'Risk-guided beam', 'Embedding-guided beam': 'Embedding-guided beam',
        'Value-guided beam': 'Value-guided beam', 'TRG-U': 'TRG, uniform $\\mathbf{w}$', 'TRG-L': '\\textbf{TRG}'}
for m in METH:
    for k in ['prec', 'rec', 'f1', 'final_hit', 'top3', 'exit_rec', 'acc_rec', 'lr_rec', 'decoy', 'scanned', 'time_ms']:
        mu = ms(lambda R: R['paths'][m][k])[0]
        put(f'R{TAG[m]}{k.replace("_", "")}', ci(mu) if k == 'scanned' else (f2(mu) if k == 'time_ms' else f3(mu)))
hc_scan = ms(lambda R: R['paths']['Haircut']['scanned'])[0]; trg_scan = ms(lambda R: R['paths']['TRG-L']['scanned'])[0]
put('RScanRatio', f'{hc_scan / trg_scan:.0f}')
put('RScanPct', f'{100 * trg_scan / hc_scan:.1f}\\%')
put('RtimeRatio', f'{ms(lambda R: R["paths"]["Haircut"]["time_ms"])[0] / ms(lambda R: R["paths"]["TRG-L"]["time_ms"])[0]:.0f}')
put('RHCwinrecords', ci(hc_scan))

# paired comparisons with TRG-L
rng = np.random.default_rng(0)
comp = [m for m in METH if m != 'TRG-L']           # all eleven baselines; Holm correction over all of them
MK = {'f1': 'F', 'final_hit': 'H', 'rec': 'R', 'top3': 'T'}
pv_seed, pv_inc = {}, {}
for k, kt in MK.items():
    for m in comp:
        Dsd = np.array([np.mean(R['paths_raw']['TRG-L'][k]) - np.mean(R['paths_raw'][m][k]) for R in Rs])
        bs = Dsd[rng.integers(0, len(Dsd), (10000, len(Dsd)))].mean(1)
        put(f'Rdiff{kt}{TAG[m]}', sd3(Dsd.mean()))
        put(f'Rdiff{kt}{TAG[m]}lo', sd3(np.percentile(bs, 2.5))); put(f'Rdiff{kt}{TAG[m]}hi', sd3(np.percentile(bs, 97.5)))
        pv_seed[(k, m)] = wilcoxon(Dsd).pvalue if np.any(Dsd != 0) else 1.0
        a = np.concatenate([np.asarray(R['paths_raw']['TRG-L'][k], float) for R in Rs])
        b = np.concatenate([np.asarray(R['paths_raw'][m][k], float) for R in Rs])
        if k in ('final_hit', 'top3'):                   # exact McNemar on the discordant pairs
            n10 = int(np.sum((a == 1) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
            pv_inc[(k, m)] = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            put(f'Rdisc{kt}{TAG[m]}a', ci(n10)); put(f'Rdisc{kt}{TAG[m]}b', ci(n01))   # TRG right only / baseline right only
        else:
            pv_inc[(k, m)] = wilcoxon(a, b, zero_method='zsplit').pvalue if np.any(a != b) else 1.0
adj_seed, adj_inc = {}, {}
for k, kt in MK.items():
    a1 = holm({m: pv_seed[(k, m)] for m in comp}); a2 = holm({m: pv_inc[(k, m)] for m in comp})
    for m in comp:
        adj_seed[(k, m)] = a1[m]; adj_inc[(k, m)] = a2[m]
        put(f'Rp{kt}{TAG[m]}', pfmt(a1[m])); put(f'Rpi{kt}{TAG[m]}', pfmt(a2[m]))
put('Rnpooled', ci(sum(len(R['paths_raw']['TRG-L']['f1']) for R in Rs)))
# how many baselines TRG beats significantly (seed level) and whether incident-level tests agree
for k, kt in MK.items():
    put(f'Rnsigbetter{kt}', str(sum(1 for m in comp if adj_seed[(k, m)] < 0.05 and
                                    np.mean([np.mean(R['paths_raw']['TRG-L'][k]) - np.mean(R['paths_raw'][m][k]) for R in Rs]) > 0)))
    put(f'Rnsigworse{kt}', str(sum(1 for m in comp if adj_seed[(k, m)] < 0.05 and
                                   np.mean([np.mean(R['paths_raw']['TRG-L'][k]) - np.mean(R['paths_raw'][m][k]) for R in Rs]) < 0)))
    put(f'Rnagree{kt}', str(sum(1 for m in comp if (adj_seed[(k, m)] < 0.05) == (adj_inc[(k, m)] < 0.05))))
put('Rminp', f'{2.0 ** (1 - len(Rs)):.1e}'.replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}')

keys = [('prec', 2), ('rec', 2), ('f1', 2), ('final_hit', 2), ('top3', 2), ('lr_rec', 2), ('decoy', 2)]
bestv = {k: max(ms(lambda R: R['paths'][m][k])[0] for m in METH) for k, _ in keys}
bestv['decoy'] = min(ms(lambda R: R['paths'][m]['decoy'])[0] for m in METH)
L = []
for m in METH:
    if m in ('Poison', 'Risk-guided beam', 'TRG-U'):
        L.append(r'\midrule')
    cells = []
    for k, d in keys:
        mu, sd = ms(lambda R: R['paths'][m][k])
        cell = fmt(mu, sd, d, abs(round(mu, d) - round(bestv[k], d)) < 1e-9)
        if m in comp and k in ('f1', 'final_hit') and adj_seed[(k, m)] < 0.05:
            cell += '$^{\\ast}$'
        cells.append(cell)
    sc = ms(lambda R: R['paths'][m]['scanned'])[0]; tm = ms(lambda R: R['paths'][m]['time_ms'])[0]
    p95 = np.mean([R['paths_time_p95'][m] for R in Rs])
    cells += [ci(sc), f'{tm:.2f} / {p95:.2f}']
    L.append(f'{NAME[m]} & ' + ' & '.join(cells) + r' \\')
open(f'{OUT}/tab_paths.tex', 'w', newline='\n').write('\n'.join(L))
for k in ['f1', 'final_hit', 'rec', 'prec', 'decoy', 'scanned', 'top3']:
    put(f'Rvone{k.replace("_", "")}', ci(ms(lambda R: R['v1'][k])[0]) if k == 'scanned' else f3(ms(lambda R: R['v1'][k])[0]))
put('RvoneFone', f3(ms(lambda R: R['v1']['f1'])[0]))
for k in ['f1', 'final_hit', 'top3', 'rec']:
    put(f'Rnoguard{k.replace("_", "")}', f3(ms(lambda R: R['noguard'][k])[0]))
put('RguardcostH', f'{ms(lambda R: R["paths"]["TRG-L"]["final_hit"] - R["noguard"]["final_hit"])[0]:+.3f}')

# per typology: pooled over the test incidents of all seeds
TYP = ['peel', 'fan', 'swap', 'mixed', 'cycle', 'stack', 'gather']


def typ_mean(m, t, key):
    xs = [(R['paths_typ'][m][t][key], R['paths_typ'][m][t]['n']) for R in Rs if t in R['paths_typ'][m]]
    return sum(v * n for v, n in xs) / max(sum(n for _, n in xs), 1)


L = []
for m in ['TRG-L', 'Value-guided beam', 'TTR', 'Haircut', 'FIFO']:
    cells = [f'{typ_mean(m, t, "f1"):.2f} / {typ_mean(m, t, "final"):.2f}' for t in TYP]
    L.append(f'{NAME[m]} & ' + ' & '.join(cells) + r' \\')
ntyp = {t: sum(R['paths_typ']['TRG-L'][t]['n'] for R in Rs if t in R['paths_typ']['TRG-L']) for t in TYP}
L.append(r'\midrule')
L.append('Test incidents & ' + ' & '.join(f'{ntyp[t]:,}' for t in TYP) + r' \\')
open(f'{OUT}/tab_typ.tex', 'w', newline='\n').write('\n'.join(L))
for t in TYP:
    put(f'Rntyp{t}', str(ntyp[t]))
    for m, tg in [('TRG-L', 'TRGL'), ('Haircut', 'HC'), ('TTR', 'TTR'), ('Value-guided beam', 'VAL'), ('FIFO', 'FIFO')]:
        put(f'Rtyp{tg}{t}', f2(typ_mean(m, t, 'f1'))); put(f'Rtyp{tg}{t}h', f2(typ_mean(m, t, 'final')))

# weights
W = np.array([R['w_learn'] for R in Rs])
for j, c in enumerate('ITBRC'):
    put(f'Rw{c}', f2(W[:, j].mean())); put(f'Rw{c}sd', f2(W[:, j].std(ddof=1)))
put('RwRzero', str(int(np.sum(W[:, 3] < 0.005))))
# ablation
for base in ['learned', 'uniform']:
    for c in ['none', 'I', 'T', 'B', 'R', 'C']:
        put(f'Rab{base}{c}f', f3(ms(lambda R: R['ablation'][f'{base}-{c}']['f1'])[0]))
        put(f'Rab{base}{c}h', f3(ms(lambda R: R['ablation'][f'{base}-{c}']['final_hit'])[0]))
dl = {c: ms(lambda R: R['ablation'][f'learned-{c}']['f1'] - R['ablation']['learned-none']['f1'])[0] for c in 'ITRC'}
put('Rabmaxotherf', f3(max(abs(v) for v in dl.values())))
dh = {c: ms(lambda R: R['ablation'][f'learned-{c}']['final_hit'] - R['ablation']['learned-none']['final_hit'])[0] for c in 'ITRC'}
put('Rabmaxotherh', f3(max(abs(v) for v in dh.values())))
# oracle
O = [R for R in Rs if R.get('oracle')]
for b in [2, 8, 32]:
    put(f'Rorov{T(b)}', f2(np.mean([R['oracle'][f'overlap_b{b}'] for R in O])))
    put(f'Rorsr{T(b)}', f3(np.mean([R['oracle'][f'score_ratio_b{b}'] for R in O])))
    put(f'Rorfone{T(b)}', f3(np.mean([R['oracle'][f'f1_b{b}'] for R in O])))
put('Rorfoneoracle', f3(np.mean([R['oracle']['f1_oracle'] for R in O])))
put('Rorn', str(sum(R['oracle_n'] for R in O))); put('Rornseeds', str(len(O))); put('Rorseedrange', seed_range([R['seed'] for R in O]))
# budgets
for b in [1, 2, 4, 8, 16, 32, 64, 128]:
    put(f'Rbeamrec{T(b)}', f3(ms(lambda R: R['beam'][b]['rec'])[0])); put(f'Rbeamfin{T(b)}', f3(ms(lambda R: R['beam'][b]['final_hit'])[0]))
    put(f'Rbeamfone{T(b)}', f3(ms(lambda R: R['beam'][b]['f1'])[0]))
    put(f'Rbeamscan{T(b)}', ci(ms(lambda R: R['beam'][b]['scanned'])[0])); put(f'Rbeamtime{T(b)}', f2(ms(lambda R: R['beam'][b]['time_ms'])[0]))
for Hh in [3, 4, 6, 8, 10, 12]:
    put(f'Rdepthfin{T(Hh)}', f3(ms(lambda R: R['depth'][Hh]['final_hit'])[0])); put(f'Rdepthrec{T(Hh)}', f3(ms(lambda R: R['depth'][Hh]['rec'])[0]))
for d in [4, 8, 16, 32, 64, 128]:
    put(f'Rscanrec{T(d)}', f3(ms(lambda R: R['scanbudget'][d]['rec'])[0])); put(f'Rscanfin{T(d)}', f3(ms(lambda R: R['scanbudget'][d]['final_hit'])[0]))
    put(f'Rscanscan{T(d)}', ci(ms(lambda R: R['scanbudget'][d]['scanned'])[0]))
# detector noise and missing records
for sig in sorted(Rs[0]['risknoise']):
    for m, t in [('Risk-guided beam', 'RISK'), ('TRG-U', 'TRGU'), ('TRG-L', 'TRGL')]:
        put(f'Rnoise{t}{T(sig)}', f3(ms(lambda R: R['risknoise'][sig][m]['f1'])[0]))
for mr in sorted(Rs[0]['missing']):
    for m, t in [('Haircut', 'HC'), ('TTR', 'TTR'), ('TRG-L', 'TRGL'), ('Value-guided beam', 'VAL')]:
        if m in Rs[0]['missing'][mr]:
            put(f'Rmiss{t}{T(mr)}', f3(ms(lambda R: R['missing'][mr][m]['rec'])[0]))

# ======================================================================= context and EVR
for meth in ['greedy', 'topk', 'random', 'dump', 'proximity']:
    for Bd in [250, 500, 1000, 2000, 4000, 8000]:
        put(f'Rctx{meth}{T(Bd)}', f3(ms(lambda R: R['context'][meth][Bd]['rec'])[0]))
        put(f'Rctxprec{meth}{T(Bd)}', f3(ms(lambda R: R['context'][meth][Bd]['prec'])[0]))
put('Rctxgreedytok', ci(ms(lambda R: R['context']['greedy'][2000]['tokens'])[0]))
put('Rfulltok', ci(ms(lambda R: R['full_tokens'])[0])); put('Rfulltokpf', ci(ms(lambda R: R['full_tokens_p95'])[0]))
CR = sorted(Rs[0]['evr'])
for cr in CR:
    put(f'Revrfault{T(cr)}', f3(ms(lambda R: R['evr'][cr]['fault_rate_records'])[0]))
    for mode in ['snapshot', 'without', 'discard', 'with']:
        for k, s in [('contra', 'c'), ('rec', 'r'), ('prim', 'p'), ('tokens', 't'), ('n_chains', 'n')]:
            v = ms(lambda R: R['evr'][cr][mode][k])[0]
            put(f'Revr{mode}{T(cr)}{s}', ci(v) if k == 'tokens' else (f'{v:.1f}' if k == 'n_chains' else f3(v)))
# repair-or-truncate vs discard at the default and the highest inconsistency
for cr in CR:
    put(f'Revrgain{T(cr)}', f'{ms(lambda R: R["evr"][cr]["with"]["rec"] - R["evr"][cr]["discard"]["rec"])[0]:+.3f}')

# ======================================================================= verification
L = []
PH = [0, .1, .3]
for p in PH:
    for j, (nm, lab) in enumerate([('none', 'None'), ('reference', 'Record-ID existence'), ('predicate', 'BETA predicates')]):
        r = lambda R: R['verify'][f'{p}|evr|{nm}']
        far = ms(lambda R: r(R)['far']); frr = ms(lambda R: r(R)['frr']); pr = ms(lambda R: r(R)['prec']); cv = ms(lambda R: r(R)['cov'])
        n = sum(r(R)['n'] for R in Rs); nu = sum(r(R)['n_unsup'] for R in Rs)
        pre = f'\\multirow{{3}}{{*}}{{{p}}}' if j == 0 else ''
        L.append(f'{pre} & {lab} & {far[0]:.3f} & {frr[0]:.3f} & {pr[0]:.3f} & {cv[0]:.3f} & {n:,} / {nu:,} \\\\')
        for k_, v_ in [('far', far), ('frr', frr), ('prec', pr), ('cov', cv)]:
            put(f'Rv{nm}{k_}{T(p)}', f3(v_[0]))
        if 'n_rel_false' in r(Rs[0]):
            put(f'Rv{nm}relfalse{T(p)}', ci(sum(r(R)['n_rel_false'] for R in Rs)))
            put(f'Rv{nm}rel{T(p)}', ci(sum(r(R)['n_rel'] for R in Rs)))
    if p != PH[-1]:
        L.append(r'\midrule')
open(f'{OUT}/tab_verify.tex', 'w', newline='\n').write('\n'.join(L))
put('Rvmaxsd', f3(max(ms(lambda R: R['verify'][f'{p}|evr|predicate'][k])[1] for p in PH for k in ['far', 'frr', 'prec'])))
put('Rvpredminprec', f3(min(ms(lambda R: R['verify'][f'{p}|evr|predicate']['prec'])[0] for p in [0, .05, .1, .2, .3])))
CT = ['transfer', 'order', 'continuity', 'terminal', 'label', 'intent']
CTN = {'transfer': 'Transfer', 'order': 'Order', 'continuity': 'Asset continuity', 'terminal': 'Terminal',
       'label': 'Entity label', 'intent': 'Intent'}
L = []
tot = dict(n=0, u=0, q=0, ru=0, an=0, ar=0)
for t in CT:
    n = sum(R['claim_breakdown'][t]['n'] for R in Rs); u = sum(R['claim_breakdown'][t]['unsup'] for R in Rs)
    ru = sum(R['claim_breakdown'][t]['released_unsup'] for R in Rs); q = sum(R['claim_breakdown'][t]['qualified'] for R in Rs)
    adv_n = sum(R['adversarial']['by_type'][t]['n'] for R in Rs); adv_r = sum(R['adversarial']['by_type'][t]['released_false'] for R in Rs)
    L.append(f'{CTN[t]} & {n:,} & {u:,} & {q:,} & {ru:,} & {adv_n:,} & {adv_r:,} \\\\')
    for k_, v_ in zip(['n', 'u', 'q', 'ru', 'an', 'ar'], [n, u, q, ru, adv_n, adv_r]):
        tot[k_] += v_
    put(f'Rcl{t}relunsup', ci(ru)); put(f'Rcl{t}advrel', ci(adv_r))
L.append(r'\midrule')
L.append(f'All & {tot["n"]:,} & {tot["u"]:,} & {tot["q"]:,} & {tot["ru"]:,} & {tot["an"]:,} & {tot["ar"]:,} \\\\')
open(f'{OUT}/tab_claims.tex', 'w', newline='\n').write('\n'.join(L))
put('Rclaimsn', ci(tot['n'])); put('Rclaimsrelunsup', ci(tot['ru']))
nfalse = sum(R['adversarial']['n_false'] for R in Rs)
put('Radvn', ci(sum(R['adversarial']['n'] for R in Rs))); put('Radvfalse', ci(nfalse))
put('Radvrelfalse', ci(sum(R['adversarial']['released_false'] for R in Rs)))
put('Radvtrusted', ci(sum(R['adversarial']['trusted_src_errors'] for R in Rs)))
put('Radvrefrelfalse', ci(sum(R['adversarial']['reference_released_false'] for R in Rs)))
put('Radvrefrate', pct(sum(R['adversarial']['reference_released_false'] for R in Rs) / nfalse))
put('Radvrate', f"{sum(R['adversarial']['released_false'] for R in Rs) / nfalse:.4f}")
# Theorem 3 checked per seed: false releases never exceed trusted-source errors
viol = [R['seed'] for R in Rs if R['adversarial']['released_false'] > R['adversarial']['trusted_src_errors']]
assert not viol, f'Theorem 3 bound violated on seeds {viol}'
put('Rthmthreeseeds', str(sum(1 for R in Rs if R['adversarial']['released_false'] <= R['adversarial']['trusted_src_errors'])))
for t in ['transfer', 'order', 'terminal', 'intent']:
    assert sum(R['claim_breakdown'][t]['released_unsup'] for R in Rs) == 0, t

# ======================================================================= machine-checked invariants
if INV:
    put('Rinvnseeds', str(len(INV))); put('Rinvseedrange', seed_range([I['seed'] for I in INV]))
    for scan, tg in [('material', 'mat'), ('chrono', 'chr')]:
        q = [I['queries'][scan] for I in INV]
        put(f'Rinv{tg}queries', ci(sum(x['n_queries'] for x in q)))
        put(f'Rinv{tg}chains', ci(sum(x['n_chains'] for x in q)))
        put(f'Rinv{tg}bad', ci(sum(x['n_inadmissible'] for x in q)))
        put(f'Rinv{tg}maxreads', ci(max(x['max_reads'] for x in q)))
        put(f'Rinv{tg}meanreads', ci(np.mean([x['mean_reads'] for x in q])))
        put(f'Rinv{tg}minbound', ci(min(x['bound'] for x in q)))
        put(f'Rinv{tg}over', ci(sum(x['n_over_bound'] for x in q)))
        put(f'Rinv{tg}maxfrac', pct(max(x['max_reads'] / x['bound'] for x in q), 1))
        put(f'Rinv{tg}gamma', str(max(x['Gamma'] for x in q)))
    e = [I['queries']['evr'] for I in INV]
    put('Rinvevrchains', ci(sum(x['n_chains'] for x in e))); put('Rinvevrbad', ci(sum(x['n_inadmissible'] for x in e)))
    put('Rinvevrorph', ci(sum(x['n_orphan'] for x in e)))
    put('Rinvevrraw', ci(sum(x['n_cache_chains_inadmissible_on_snapshot'] for x in e)))
    put('Rinvevrmaxreads', ci(max(x['max_reads'] for x in e))); put('Rinvevrminbound', ci(min(x['bound'] for x in e)))
    Dz = [I['dust'] for I in INV if 'dust' in I]
    if Dz:
        put('Rinvdustseeds', str(len(Dz)))
        for k, tg in [('n_hops', 'hops'), ('material_in', 'in'), ('material_exempt', 'exempt'),
                      ('material_violations', 'viol'), ('chrono_in', 'chrin')]:
            put(f'Rinvdust{tg}', ci(sum(x[k] for x in Dz)))
        put('Rinvdustchrpct', pct(sum(x['chrono_in'] for x in Dz) / max(sum(x['n_hops'] for x in Dz), 1), 1))
    tot_bad = sum(I['queries'][s]['n_inadmissible'] + I['queries'][s]['n_over_bound'] for I in INV for s in ('material', 'chrono'))
    tot_bad += sum(x['n_inadmissible'] + x['n_orphan'] for x in e) + sum(x['material_violations'] for x in Dz)
    assert tot_bad == 0, f'invariant violations: {tot_bad}'
    # the same checks on the ledgers of R1 and on their versions with 256 dust records (exp_real_checks.py)
    RV = [pickle.load(open(f, 'rb')) for f in (f'{RES}/real_inv_seed{s}.pkl' for s in range(3)) if os.path.exists(f)]
    if len(RV) not in (0, 3):
        print(f'WARNING: only {len(RV)} of 3 real_inv results')
    assert not any(I['queries'][s][k] for I in RV for s in ('material', 'chrono') for k in ('n_inadmissible', 'n_over_bound'))
    assert not any(I['queries']['evr'][k] for I in RV for k in ('n_inadmissible', 'n_orphan')) and not any(I['dust']['material_violations'] for I in RV)

    def inv_cells(V):
        """instances of the nine rows of the table for one kind of ledger"""
        if not V:
            return ['---'] * 8
        m, c, e_, z = [I['queries']['material'] for I in V], [I['queries']['chrono'] for I in V], [I['queries']['evr'] for I in V], [I['dust'] for I in V if 'dust' in I]
        return [f'{sum(x["n_chains"] for x in m):,} chains', f'{sum(x["n_chains"] for x in c):,} chains', f'{sum(x["n_queries"] for x in m):,} queries',
                f'{max(x["max_reads"] for x in m):,} / {min(x["bound"] for x in m):,}', f'{sum(x["n_hops"] for x in z):,} hops',
                f'{sum(x["material_in"] for x in z):,} / {sum(x["chrono_in"] for x in z):,}', f'{sum(x["n_chains"] for x in e_):,} chains',
                f'{sum(x["n_cache_chains_inadmissible_on_snapshot"] for x in e_):,} chains']
    if RV:
        put('Ethinvqueries', ci(sum(I['queries']['material']['n_queries'] for I in RV)))
        for s, t in (('material', 'mat'), ('chrono', 'chr')):
            put(f'Ethinv{t}maxfrac', pct(max(I['queries'][s]['max_reads'] / I['queries'][s]['bound'] for I in RV), 1))
        put('Ethinvgamma', str(max(I['queries']['material']['Gamma'] for I in RV)))
        put('Ethinvdusthops', ci(sum(I['dust']['n_hops'] for I in RV))); put('Ethinvdustexempt', ci(sum(I['dust']['material_exempt'] for I in RV)))
        put('Ethinvdustin', ci(sum(I['dust']['material_in'] for I in RV))); put('Ethinvdustchrin', ci(sum(I['dust']['chrono_in'] for I in RV)))
        put('Ethinvevrraw', ci(sum(I['queries']['evr']['n_cache_chains_inadmissible_on_snapshot'] for I in RV)))
    nb = [f'{RES}/real_budget_seed{s}.pkl' for s in range(3)]                       # Theorem 3 on real traffic: R4's adversarial claims
    nb = [pickle.load(open(f, 'rb'))['claims']['adversarial']['released_false'] for f in nb if os.path.exists(f)]
    assert not any(nb)
    names = ['Def.~\\ref{def:adm} on returned chains, material-first (Thm.~\\ref{thm:adm})', 'Def.~\\ref{def:adm} on returned chains, execution-order (Thm.~\\ref{thm:adm})',
             'Reads per query $\\le(H-1)b(d+\\Gamma)$ (Prop.~\\ref{prop:cost})', '\\quad largest query / smallest bound',
             'Material route hops under 256 dust (Thm.~\\ref{thm:dust})', '\\quad kept as candidates: material-first / execution-order',
             'Validated chains on a 30\\% faulty cache (EVR)', '\\quad raw cache chains inadmissible on $G$', 'False releases $\\le$ trusted-source errors (Thm.~\\ref{thm:sound})']
    c1, c2 = inv_cells(INV) + [f'{len(Rs)} datasets'], inv_cells(RV) + [f'{len(nb)} runs' if nb else '---']
    L = [f'{n} & {x} & {y} & ' + ('---' if n.startswith('\\quad') else '0') + ' \\\\' for n, x, y in zip(names, c1, c2)]
    open(f'{OUT}/tab_inv.tex', 'w', newline='\n').write('\n'.join(L))

# ======================================================================= adaptive attacks
if As:
    put('Rnatktest', ci(sum(A['diversion'][0.0]['n'] for A in As)))
    for z in sorted(As[0]['diversion']):
        for m, t in [('TRG-L', 'TRGL'), ('TRG-L guard 0.5', 'GH'), ('TRG-L guard 1.0', 'GO'), ('TRG-L saturating', 'SAT'),
                     ('TRG-R', 'TRGR'), ('Haircut', 'HC'), ('FIFO', 'FIFO'), ('TTR', 'TTR'), ('Value-guided beam', 'VAL')]:
            for k in ['final_hit', 'top3', 'diverted', 'rec', 'f1']:
                vals = [A['diversion'][z][m][k] for A in As]
                put(f'Rdiv{t}{k.replace("_", "")}{T(z)}', f3(np.mean(vals)))
                put(f'Rdiv{t}{k.replace("_", "")}{T(z)}ci', f3(ci95(vals)))
        zs = [A['diversion'][z]['cert']['zstar'] for A in As]
        put(f'Rzstar{T(z)}', f3(np.nanmean(zs)))
        put(f'Rprimmimic{T(z)}', f3(np.mean([A['diversion'][z]['cert']['primary_is_mimic'] for A in As])))
    W_ = np.array([A['diversion'][0.3]['w_rob'] for A in As if 0.3 in A['diversion']])
    for j, c in enumerate('ITBRC'):
        put(f'Rwrob{c}', f2(W_[:, j].mean()))
    for nd in sorted(As[0]['dust']):
        for m, t in [('TRG-L (material scan)', 'MAT'), ('TRG-L (chronological scan)', 'CHR'), ('BFS', 'BFS'), ('Haircut', 'HC'), ('TTR', 'TTR')]:
            put(f'Rdust{t}rec{T(nd)}', f3(np.mean([A['dust'][nd][m]['rec'] for A in As])))
            put(f'Rdust{t}fin{T(nd)}', f3(np.mean([A['dust'][nd][m]['final_hit'] for A in As])))
            put(f'Rdust{t}scan{T(nd)}', ci(np.mean([A['dust'][nd][m]['scanned'] for A in As])))
            put(f'Rdust{t}ms{T(nd)}', f2(np.mean([A['dust'][nd][m]['time_ms'] for A in As])))
    for dm in sorted(As[0]['slow']):
        for m, t in [('TRG-L W=7d', 'TRGseven'), ('TRG-L W=30d', 'TRGthirty'), ('Haircut W=7d', 'HCseven'),
                     ('Haircut W=30d', 'HCthirty'), ('TTR W=7d', 'TTRseven'), ('TTR W=30d', 'TTRthirty')]:
            put(f'Rslow{t}rec{T(dm)}', f3(np.mean([A['slow'][dm][m]['rec'] for A in As])))
            put(f'Rslow{t}fin{T(dm)}', f3(np.mean([A['slow'][dm][m]['final_hit'] for A in As])))
            put(f'Rslow{t}scan{T(dm)}', ci(np.mean([A['slow'][dm][m]['scanned'] for A in As])))
            put(f'Rslow{t}ms{T(dm)}', f2(np.mean([A['slow'][dm][m]['time_ms'] for A in As])))
        put(f'Rslowspan{T(dm)}', f'{np.mean([A["slow"][dm]["span_days"]["mean"] for A in As]):.1f}')
        put(f'Rslowover{T(dm)}', pct(np.mean([A['slow'][dm]['span_days']['frac_over7'] for A in As]), 0))

# ======================================================================= slow laundering with re-fitted weights
if SLs:
    put('Rnslowseeds', str(len(SLs)))
    for dm in sorted(SLs[0]['slow']):
        for m, t in [('TRG (W=7 weights)', 'SWseven'), ('TRG (W=30 weights)', 'SWthirty'), ('TRG-R', 'SR'), ('Haircut', 'SHC'), ('TTR', 'STTR')]:
            put(f'Rslr{t}rec{T(dm)}', f3(np.mean([S_['slow'][dm][m]['rec'] for S_ in SLs])))
            put(f'Rslr{t}fin{T(dm)}', f3(np.mean([S_['slow'][dm][m]['final_hit'] for S_ in SLs])))
            put(f'Rslr{t}scan{T(dm)}', ci(np.mean([S_['slow'][dm][m]['scanned'] for S_ in SLs])))
        Wr = np.array([S_['slow'][dm]['w_r'] for S_ in SLs])
        for j, c in enumerate('ITBRC'):
            put(f'Rslrw{c}{T(dm)}', f2(Wr[:, j].mean()))
        # recall gap to haircut (W=30) for the static (clean, W=7 weights) and the adaptive (TRG-R) defender
        for g, m in [('static', 'TRG (W=7 weights)'), ('adapt', 'TRG-R')]:
            put(f'Rslrgap{g}{T(dm)}', f3(np.mean([S_['slow'][dm]['Haircut']['rec'] - S_['slow'][dm][m]['rec'] for S_ in SLs])))

# ======================================================================= robustness sweeps
for knob, tk in [('omega', 'om'), ('n_decoys', 'dec'), ('undecoded_swap_rate', 'und'), ('p_lowrisk', 'lr'), ('ev_per_acct', 'ev')]:
    f = f'{RES}/sweep_{knob}.pkl'
    if not os.path.exists(f):
        print('WARNING: missing', f)
        continue
    S = pickle.load(open(f, 'rb'))
    for v in S:
        for m, t in [('TRG-L', 'TRGL'), ('Haircut', 'HC'), ('TTR', 'TTR'), ('FIFO', 'FIFO'), ('Risk-guided beam', 'RISK'),
                     ('TRG-U', 'TRGU'), ('Value-guided beam', 'VAL'), ('BFS', 'BFS')]:
            for k in ['f1', 'final_hit', 'rec']:
                put(f'Rsw{tk}{T(v)}{t}{k.replace("_", "")}', f3(np.mean([S[v][s]['m'][m][k] for s in S[v]])))
            put(f'Rsw{tk}{T(v)}{t}scan', ci(np.mean([S[v][s]['m'][m]['scanned'] for s in S[v]])))
            put(f'Rsw{tk}{T(v)}{t}ms', f2(np.mean([S[v][s]['m'][m]['time_ms'] for s in S[v]])))
        for j, c in enumerate('ITBRC'):
            put(f'Rsw{tk}{T(v)}w{c}', f2(np.mean([S[v][s]['w'][j] for s in S[v]])))
        put(f'Rsw{tk}{T(v)}M', ci(np.mean([S[v][s]['M'] for s in S[v]])))
        put(f'Rsw{tk}{T(v)}ntest', ci(np.mean([S[v][s]['n_test'] for s in S[v]])))
        put(f'Rsw{tk}{T(v)}det', f3(np.mean([S[v][s]['det']['prauc'] for s in S[v]])))
    for m, t in [('TRG-L', 'TRGL'), ('Haircut', 'HC'), ('TTR', 'TTR'), ('Value-guided beam', 'VAL')]:
        fh = [np.mean([S[v][s]['m'][m]['final_hit'] for s in S[v]]) for v in S]
        f1 = [np.mean([S[v][s]['m'][m]['f1'] for s in S[v]]) for v in S]
        put(f'Rsw{tk}min{t}finalhit', f3(min(fh))); put(f'Rsw{tk}min{t}fone', f3(min(f1))); put(f'Rsw{tk}max{t}fone', f3(max(f1)))

# ======================================================================= held-out typologies
f = f'{RES}/typology.pkl'
if os.path.exists(f):
    TY = pickle.load(open(f, 'rb'))
    for wn in ['all', 'base', 'new', 'uniform']:
        for grp in ['base', 'new']:
            v = [TY[s][(wn, grp)] for s in TY if (wn, grp) in TY[s]]
            if v:
                wsum = sum(x['n'] for x in v)
                for k, s_ in [('f1', 'f'), ('final_hit', 'h'), ('rec', 'r')]:
                    put(f'Rho{wn}{grp}{s_}', f3(sum(x[k] * x['n'] for x in v) / max(wsum, 1)))
    put('Rhonnew', ci(sum(TY[s][('all', 'new')]['n'] for s in TY)))
    put('Rhonbase', ci(sum(TY[s][('all', 'base')]['n'] for s in TY)))
    put('Rhonseeds', str(len(TY)))

# ======================================================================= development seeds (design choices only)
f = f'{RES}/dev.pkl'
if os.path.exists(f):
    DV = pickle.load(open(f, 'rb'))
    dseeds = sorted({k[0] for k in DV})
    def dev(atk, scan, kappa, delta, key):
        return float(np.mean([DV[(s, atk, scan, kappa, delta)]['m'][key] for s in dseeds]))
    for scan, kappa, delta, tg in [('chrono', 0.25, 0.01, 'chrsat'), ('chrono', 1.0, 0.01, 'chr'), ('material', 1.0, 0.003, 'matAAAD'),
                                   ('material', 1.0, 0.01, 'matAAB'), ('material', 1.0, 0.03, 'matAAD'), ('material', 0.25, 0.03, 'matsat')]:
        put(f'Rdev{tg}fone', f3(dev('clean', scan, kappa, delta, 'f1')))
        put(f'Rdev{tg}scan', ci(dev('clean', scan, kappa, delta, 'scanned')))
        put(f'Rdev{tg}dustrec', f3(dev('dust64', scan, kappa, delta, 'rec')))
    put('Rdevkappacost', f3(dev('clean', 'material', 0.25, 0.03, 'f1') - dev('clean', 'material', 1.0, 0.03, 'f1')))
    best = max(((sc, ka, de) for (_, a, sc, ka, de) in DV if a == 'clean'), key=lambda c: dev('clean', *c, 'f1'))
    put('Rdevbest', f"{'material-first' if best[0] == 'material' else 'execution-order'}, $\\kappa={best[1]:g}$, $\\delta={best[2]:g}$")
f = f'{RES}/dev_guard.pkl'
if os.path.exists(f):
    DG = pickle.load(open(f, 'rb'))
    dseeds = sorted({k[0] for k in DG})
    for z in sorted({k[1] for k in DG}):
        for g in [0.0, 0.5, 0.8, 1.0]:
            put(f'Rdevguard{T(z)}g{T(g)}', f3(np.mean([DG[(s, z)][g]['final_hit'] for s in dseeds])))

f = f'{RES}/dev_dedup.pkl'
if os.path.exists(f):
    DD = pickle.load(open(f, 'rb'))
    cells = sorted({k[:2] for k in DD})
    put('Rdevdedupmaxdiff', f3(max(abs(DD[c + (True,)][k] - DD[c + (False,)][k]) for c in cells
                                   for k in ('prec', 'rec', 'f1', 'final_hit', 'top3'))))
    put('Rdevdedupedges', f2(max(DD[c + (True,)]['n_edges'] - DD[c + (False,)]['n_edges'] for c in cells)))
    put('Rdevdedupncells', str(len(cells)))

# ======================================================================= release guarantee
f = f'{RES}/release.pkl'
if os.path.exists(f):
    REL = pickle.load(open(f, 'rb'))
    put('Rrelncal', ci(REL['n_cal'])); put('Rrelncalfall', ci(REL['n_cal_fallible'])); put('Rrelcalacc', f3(REL['cal_fallible_acc']))
    put('Rrelthr', 'none' if REL['thr'] is None else f2(REL['thr']))
    ps = REL['per_seed']
    nrel = sum(r['guaranteed']['n_rel'] for r in ps); nunc = sum(r['guaranteed']['n_unc'] for r in ps)
    err = sum(r['guaranteed']['n_rel'] * (r['guaranteed']['err'] if r['guaranteed']['n_rel'] else 0) for r in ps) / max(nrel, 1)
    put('Rrelnrel', ci(nrel)); put('Rrelnunc', ci(nunc)); put('Rrelfrac', pct(nrel / max(nunc, 1), 0)); put('Rrelerr', f3(err))
    put('Rrelprec', f3(1 - err)); put('Rrelnseeds', str(len(ps)))
    # exact (Clopper-Pearson) 95% interval of the pooled realized error of the released fallible test claims
    from scipy.stats import beta as _beta
    kerr = int(round(err * nrel))
    put('Rrelnerr', ci(kerr))
    put('Rrelerrlo', f3(_beta.ppf(0.025, kerr, nrel - kerr + 1) if kerr > 0 else 0.0))
    put('Rrelerrhi', f3(_beta.ppf(0.975, kerr + 1, nrel - kerr) if kerr < nrel else 1.0))
    put('Rrelseedsok', str(sum(1 for r in ps if r['guaranteed']['n_rel'] == 0 or r['guaranteed']['err'] <= 0.05)))
    put('Rrelmaxerr', f3(max((r['guaranteed']['err'] for r in ps if r['guaranteed']['n_rel']), default=0)))
    put('Rrelunacc', f3(np.nanmean([r['guaranteed']['unc_acc'] for r in ps])))
    put('Rrelfinalprec', f3(np.mean([r['guaranteed']['final_prec'] for r in ps])))
    put('Rrelfinalcov', f3(np.mean([r['guaranteed']['final_cov'] for r in ps])))
    put('Rrelfinalcovdet', f3(np.mean([R['release_claims']['det'][R['release_claims']['y']].mean() for R in Rs])))
    nn = sum(r['naive']['n_rel'] for r in ps)
    en = sum(r['naive']['n_rel'] * (r['naive']['err'] if r['naive']['n_rel'] else 0) for r in ps) / max(nn, 1)
    put('Rrelnaivenrel', ci(nn)); put('Rrelnaiveerr', f3(en))
    for frac in REL['validity']:
        tr = REL['validity'][frac]
        put(f'Rvalidok{T(frac)}', pct(np.mean([t['err'] <= 0.05 for t in tr]), 1))
        put(f'Rvalidnaiveok{T(frac)}', pct(np.mean([t['err_naive'] <= 0.05 for t in tr]), 1))
        put(f'Rvalidnrel{T(frac)}', f'{np.mean([t["n_rel"] for t in tr]):.0f}')
        put(f'Rvalidnaivenrel{T(frac)}', f'{np.mean([t["n_rel_naive"] for t in tr]):.0f}')
        put(f'Rvalidnone{T(frac)}', pct(np.mean([t['thr'] is None for t in tr]), 0))
        put(f'Rvalidmederr{T(frac)}', f3(np.median([t['err'] for t in tr if t['n_rel']])))
        put(f'Rvalidnaivemederr{T(frac)}', f3(np.median([t['err_naive'] for t in tr if t['n_rel_naive']])))
    put('Rnsplits', ci(len(REL['validity'][1.0])))
    for k in ['raw', 'platt', 'isotonic']:
        put(f'Rece{k}', f3(REL['calib'][k + '_fallible']['ece'])); put(f'Rbrier{k}', f3(REL['calib'][k + '_fallible']['brier']))
        put(f'Receall{k}', f3(REL['calib'][k]['ece']))
    put('Rntestfall', ci(REL['n_test_fallible'])); put('Rtestfallacc', f3(REL['test_fallible_acc']))
    for eps, v in REL['eps_sweep'].items():
        put(f'Reps{T(eps)}nrel', ci(v['n_rel']) if v['n_rel'] else 'no'); put(f'Reps{T(eps)}err', f3(v['err']))

# ======================================================================= real Ethereum data (Section VI-I)
# R1: incidents injected into nine days of real Ethereum mainnet.  The background is the same real window in every run;
# a run fixes the injected incidents, the validation/test split and the learned weights.  With three runs a seed-level
# test cannot reach significance, so paired comparisons are incident-level over the pooled test incidents: the mean
# difference with a 95% percentile bootstrap interval over incidents (10,000 resamples), a two-sided Wilcoxon
# signed-rank test (continuous metrics) or exact McNemar test (binary metrics), Holm-corrected over the comparisons.
import glob as _glob, csv as _csv
RI = [pickle.load(open(f, 'rb')) for f in sorted(_glob.glob(f'{RES}/real_inject_seed*.pkl'))]
RMETH = ['BFS', 'Random walk', 'Poison', 'FIFO', 'Haircut', 'APPR', 'TTR', 'Value-guided beam', 'TRG-U', 'TRG-L (sim)', 'TRG-L']
RTAG = dict(TAG, **{'TRG-L (sim)': 'TRGS', 'TRG-L (no dedup)': 'TRGND'})
SHORT = {'BFS': 'Chron.\\ BFS', 'Random walk': 'Random walk', 'Poison': 'Poison taint', 'FIFO': 'FIFO taint',
         'Haircut': 'Haircut taint', 'APPR': 'APPR', 'TTR': 'TTR', 'Value-guided beam': 'Value beam',
         'TRG-U': 'TRG, uniform $\\mathbf{w}$', 'TRG-L (sim)': 'TRG, Syn.\\ $\\mathbf{w}$', 'TRG-L': '\\textbf{TRG}'}
RNAME = SHORT


def kcount(x):
    """compact record count: 662, 56.9k, 7.14M"""
    return f'{x / 1e6:.2f}M' if x >= 1e6 else (f'{x / 1e3:.1f}k' if x >= 1e4 else f'{x:,.0f}')
_lab = os.path.join(_ROOT, 'data', 'eth_labels.csv')
if os.path.exists(_lab):
    rows_ = list(_csv.DictReader(open(_lab)))
    put('Ethlabels', ci(len(rows_)))
    for kd in ['exchange', 'bridge', 'mixer', 'ofac']:
        put(f'Ethlab{kd}', ci(sum(1 for r in rows_ if kd in r['kinds'].split(';'))))
if RI:
    d = RI[0]['data']
    put('Ethnruns', str(len(RI))); put('Ethseedrange', seed_range([R['seed'] for R in RI]))
    put('Ethdays', str(len(d['days']))); put('Ethfirstday', d['days'][0]); put('Ethlastday', d['days'][-1])
    put('EthM', ci(d['M_real'])); put('EthN', ci(d['N_real'])); put('Ethtrav', ci(d['trav']))
    put('EthMmillion', f"{d['M_real'] / 1e6:.1f}"); put('EthNmillion', f"{d['N_real'] / 1e6:.1f}")
    put('Ethaccounts', ci(d['kinds']['account'])); put('Ethexch', ci(d['kinds']['exchange']))
    put('Ethbridge', ci(d['kinds']['bridge'])); put('Ethcontract', ci(d['kinds']['contract']))
    put('Ethfailed', ci(d['failed'])); put('Ethfailedpct', pct(d['failed'] / d['M_real'], 1))
    put('Ethdeposits', ci(d['deposits'])); put('Ethbridgerec', ci(d['bridges']))
    put('Ethninc', ci(RI[0]['n_val'] + RI[0]['n_test'])); put('Ethnval', str(RI[0]['n_val'])); put('Ethntest', str(RI[0]['n_test']))
    put('Ethntestpooled', ci(sum(R['n_test'] for R in RI)))
    put('Ethinj', ci(np.mean([R['data']['injected'] for R in RI])))
    put('Ethinjpct', f"{100 * np.mean([R['data']['injected'] / R['data']['M'] for R in RI]):.2f}\\%")
    put('Ethgtmean', f"{np.mean(np.concatenate([R['gt_len'] for R in RI])):.1f}")
    put('Ethmules', ci(np.mean([R['data']['mules'] for R in RI])))
    mo = np.concatenate([np.asarray(R['data']['mule_real_out'], float) for R in RI])
    put('Ethmuleoutmed', f'{np.median(mo):.0f}'); put('Ethmuleoutmax', ci(mo.max())); put('Ethmulereal', ci(len(mo) / len(RI)))
    put('Ethwin', ci(np.mean(np.concatenate([R['window'] for R in RI]))))
    put('Ethwinmillion', f"{np.mean(np.concatenate([R['window'] for R in RI])) / 1e6:.1f}")
    Wr = np.array([R['w'] for R in RI])
    for j, c in enumerate('ITBRC'):
        put(f'Ethw{c}', f2(Wr[:, j].mean()))
    put('Ethnpairs', ci(np.mean([R['n_pairs'] for R in RI])))

    def rpool(m, k):
        return np.concatenate([np.asarray(R['rows'][m][k], float) for R in RI])

    def rms(m, k):
        a = np.array([R['paths'][m][k] for R in RI], float)
        return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)

    RK = ['prec', 'rec', 'f1', 'final_hit', 'top3', 'lr_rec', 'decoy', 'real', 'scanned', 'time_ms', 'n_edges']
    for m in RMETH + ['TRG-L (no dedup)']:
        if m not in RI[0]['paths']:
            continue
        for k in RK:
            mu = rms(m, k)[0]
            put(f'Eth{RTAG[m]}{k.replace("_", "")}', ci(mu) if k == 'scanned' else (f2(mu) if k in ('time_ms', 'n_edges') else f3(mu)))
    hc, tg = rms('Haircut', 'scanned')[0], rms('TRG-L', 'scanned')[0]
    put('EthScanRatio', ci(hc / tg)); put('EthScanPct', f'{100 * tg / hc:.3f}\\%')
    put('EthtimeRatio', ci(rms('Haircut', 'time_ms')[0] / rms('TRG-L', 'time_ms')[0]))
    put('EthHCtimes', f"{rms('Haircut', 'time_ms')[0] / 1e3:.1f}"); put('EthFIFOtimes', f"{rms('FIFO', 'time_ms')[0] / 1e3:.1f}")
    # incident-level paired comparisons with TRG-L
    rrng = np.random.default_rng(1)
    rcomp = [m for m in RMETH if m != 'TRG-L']
    rpv = {}
    for k, kt in MK.items():
        a = rpool('TRG-L', k)
        for m in rcomp:
            b = rpool(m, k); D = a - b
            bs = D[rrng.integers(0, len(D), (10000, len(D)))].mean(1)
            put(f'Ethdiff{kt}{RTAG[m]}', sd3(D.mean()))
            put(f'Ethdiff{kt}{RTAG[m]}lo', sd3(np.percentile(bs, 2.5))); put(f'Ethdiff{kt}{RTAG[m]}hi', sd3(np.percentile(bs, 97.5)))
            if k in ('final_hit', 'top3'):
                n10 = int(np.sum((a == 1) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
                rpv[(k, m)] = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                put(f'Ethdisc{kt}{RTAG[m]}a', ci(n10)); put(f'Ethdisc{kt}{RTAG[m]}b', ci(n01))
            else:
                rpv[(k, m)] = wilcoxon(a, b, zero_method='zsplit').pvalue if np.any(a != b) else 1.0
            # consistency across runs: in how many runs TRG's mean is at least the baseline's
            put(f'Ethruns{kt}{RTAG[m]}', str(sum(1 for R in RI if np.mean(R['rows']['TRG-L'][k]) >= np.mean(R['rows'][m][k]) - 1e-12)))
    radj = {}
    for k, kt in MK.items():
        adj = holm({m: rpv[(k, m)] for m in rcomp})
        for m in rcomp:
            radj[(k, m)] = adj[m]; put(f'Ethp{kt}{RTAG[m]}', pfmt(adj[m]))
        better = [m for m in rcomp if radj[(k, m)] < 0.05 and np.mean(rpool('TRG-L', k) - rpool(m, k)) > 0]
        worse = [m for m in rcomp if radj[(k, m)] < 0.05 and np.mean(rpool('TRG-L', k) - rpool(m, k)) < 0]
        put(f'Ethnsigbetter{kt}', str(len(better))); put(f'Ethnsigworse{kt}', str(len(worse)))
    put('Ethncomp', str(len(rcomp)))
    # diagnostic: route de-duplication on the injected incidents
    if 'TRG-L (no dedup)' in RI[0]['rows']:
        for k, kt in MK.items():
            D = rpool('TRG-L', k) - rpool('TRG-L (no dedup)', k)
            put(f'Ethdedup{kt}', sd3(D.mean()))
            bs = D[rrng.integers(0, len(D), (10000, len(D)))].mean(1)
            put(f'Ethdedup{kt}lo', sd3(np.percentile(bs, 2.5))); put(f'Ethdedup{kt}hi', sd3(np.percentile(bs, 97.5)))
    # per typology, pooled
    RTYP = [t for t in ['peel', 'fan', 'mixed', 'cycle', 'stack', 'gather'] if t in set(RI[0]['rows']['TRG-L']['typology'])]
    for m in ['TRG-L', 'Haircut', 'TTR', 'FIFO', 'APPR']:
        ty = np.concatenate([np.asarray(R['rows'][m]['typology']) for R in RI])
        for t in RTYP:
            sel = ty == t
            put(f'Ethtyp{RTAG[m]}{t}', f2(rpool(m, 'f1')[sel].mean())); put(f'Ethtyp{RTAG[m]}{t}h', f2(rpool(m, 'final_hit')[sel].mean()))
            if m == 'TRG-L':
                put(f'Ethntyp{t}', ci(sel.sum()))
    # when a method misses the primary cash-out, is its top-ranked cash-out another cash-out of the same incident?
    for m in ['Haircut', 'TTR']:
        h, th = rpool(m, 'final_hit'), rpool(m, 'term_hit')
        miss = h == 0
        put(f'Eth{RTAG[m]}missn', ci(miss.sum()))
        put(f'Eth{RTAG[m]}missother', pct(np.mean(th[miss] == 1), 0) if miss.any() else '--')
    # table: pooled means over the test incidents of all runs (equal to the mean of the run means)
    keys = [('prec', 2), ('rec', 2), ('f1', 2), ('final_hit', 2), ('top3', 2), ('decoy', 2), ('real', 2)]
    bestv = {k: max(rms(m, k)[0] for m in RMETH) for k, _ in keys}
    for k in ('decoy', 'real'):          # composition of the false records: descriptive, not bolded (poison taint's
        bestv[k] = None                  # decoy share is lowest because nearly all its records are real ones)
    put('Ethmaxrunsd', f2(max(rms(m, k)[1] for m in RMETH for k, _ in keys)))
    L = []
    for m in RMETH:
        if m in ('Poison', 'Value-guided beam'):
            L.append(r'\midrule')
        cells = []
        for k, dd in keys:
            mu = rms(m, k)[0]
            cell = f'{mu:.{dd}f}'
            if bestv[k] is not None and abs(round(mu, dd) - round(bestv[k], dd)) < 1e-9:
                cell = f'\\textbf{{{cell}}}'
            if m in rcomp and k in ('f1', 'final_hit') and radj[(k, m)] < 0.05:
                cell += '$^{\\ast}$'
            cells.append(cell)
        sc = rms(m, 'scanned')[0]; tm = rms(m, 'time_ms')[0]
        cells += [kcount(sc), f'{tm:,.0f}' if tm >= 100 else (f'{tm:.1f}' if tm >= 10 else f'{tm:.2f}')]
        L.append(f'{RNAME[m]} & ' + ' & '.join(cells) + r' \\')
    open(f'{OUT}/tab_real.tex', 'w', newline='\n').write('\n'.join(L))

# R1 diagnostic on the test incidents of run 0: where TRG's real records leave the route, and TRG with a wider beam
# (b=64) or a larger answer set (k=20) against haircut taint and TTR with the same number of returned records
f = f'{RES}/real_diag_seed0.pkl'
if os.path.exists(f):
    RDIAG = pickle.load(open(f, 'rb'))
    put('Ethdiagn', ci(RDIAG['n_test']))
    o = RDIAG['origin']; tot = max(o['route'] + o['beyond'], 1)
    put('Ethdiagroute', pct(o['route'] / tot, 0)); put('Ethdiagbeyond', pct(o['beyond'] / tot, 0))
    drng = np.random.default_rng(2)
    for v, vt in {'TRG-L': 'D', 'TRG-L (b=64)': 'DB', 'TRG-L (k=20)': 'DK'}.items():
        for m, mt in {'TRG': 'TRG', 'Haircut': 'HC', 'TTR': 'TTR'}.items():
            r = RDIAG['rows'][v][m]
            for k in ['prec', 'rec', 'f1', 'final_hit', 'top3', 'real']:
                put(f'Ethdiag{vt}{mt}{k.replace("_", "")}', f3(np.mean(r[k])))
            put(f'Ethdiag{vt}{mt}nedges', f'{np.mean(r["n_edges"]):.1f}')
        put(f'Ethdiag{vt}TRGscanned', ci(np.mean(RDIAG['rows'][v]['TRG']['scanned'])))
        D = np.asarray(RDIAG['rows'][v]['TRG']['f1']) - np.asarray(RDIAG['rows'][v]['Haircut']['f1'])
        bs = D[drng.integers(0, len(D), (10000, len(D)))].mean(1)
        put(f'Ethdiag{vt}diffF', sd3(D.mean()))
        put(f'Ethdiag{vt}diffFlo', sd3(np.percentile(bs, 2.5))); put(f'Ethdiag{vt}diffFhi', sd3(np.percentile(bs, 97.5)))

# R2: the Ronin bridge theft on the unmodified ledger
f = f'{RES}/real_ronin.pkl'
if os.path.exists(f):
    RO = pickle.load(open(f, 'rb'))
    sd_ = RO['seed']
    put('Ethcaseutc', sd_['utc']); put('Ethcaseblock', ci(sd_['block'])); put('Ethcaseeth', ci(sd_['eth']))
    put('Ethcasetx', sd_['tx'][:10] + '\\ldots'); put('Ethcaseexploiter', sd_['dst'][:10] + '\\ldots')
    put('Ethcasetrail', ci(RO['trail_n'])); put('Ethcaseouts', ci(RO['trail_outs']))
    put('Ethcaseethout', ci(RO['trail_eth_out'])); put('Ethcasehopone', ci(RO['hop1_eth']))
    put('Ethcasewin', ci(RO['window_records'])); put('Ethcasewinmillion', f"{RO['window_records'] / 1e6:.1f}")
    tr = RO['trail']
    put('Ethcasehops', str(max(x['hop'] for x in tr)))
    put('Ethcaseaddr', ci(len({x['dst'] for x in tr} | {x['src'] for x in tr})))
    # cash-outs on the trail, by exchange
    import collections as _col
    byx = _col.defaultdict(lambda: [0, 0.0])
    for x in tr:
        if x['dst_kind'] != 0 and x['dst_name']:
            fam = x['dst_name'].split(' ')[0].rstrip(':')
            byx[fam][0] += 1; byx[fam][1] += x['eth']
    for fam, (n, eth) in byx.items():
        tg_ = ''.join(ch for ch in fam if ch.isalpha())
        put(f'Ethcase{tg_}n', ci(n)); put(f'Ethcase{tg_}eth', ci(eth))
    RMR = [m for m in ['BFS', 'Random walk', 'Poison', 'FIFO', 'Haircut', 'APPR', 'TTR', 'Value-guided beam', 'TRG-U',
                       'TRG-L', 'TRG-L (real)'] if m in RO['methods']]
    DIAG = [m for m in ['TRG-L (no dedup)', 'TRG-L (wide)', 'Haircut (wide)', 'TTR (wide)', 'APPR (wide)'] if m in RO['methods']]
    RNM = dict(SHORT, **{'TRG-L': '\\textbf{TRG}', 'TRG-L (real)': 'TRG, R1 $\\mathbf{w}$',
                         'TRG-L (no dedup)': 'TRG, no route de-dup.', 'TRG-L (wide)': 'TRG, $b{=}256$, $k{=}50$',
                         'Haircut (wide)': 'Haircut, same output', 'TTR (wide)': 'TTR, same output',
                         'APPR (wide)': 'APPR, same output'})
    RT = {'TRG-L': 'TRGL', 'TRG-L (real)': 'TRGR', 'TRG-L (no dedup)': 'TRGND', 'TRG-L (wide)': 'TRGW',
          'Haircut (wide)': 'HCW', 'TTR (wide)': 'TTRW', 'APPR (wide)': 'APPRW'}
    put('Ethcasenb', ci(RO.get('nb', RO['methods']['TRG-L']['n']))); put('Ethcasenbwide', ci(RO.get('nb_wide', 0)))

    def topname(r):
        if not r['terms']:
            return '--'
        x = r['terms'][0]
        nm = x['dst_name'] or 'unlabeled'
        return nm.replace('Exchange ', '').replace('_', '\\_')

    L = []
    for m in RMR + DIAG:
        r = RO['methods'][m]
        tg_ = RT.get(m, TAG.get(m))
        put(f'Ethron{tg_}n', ci(r['n'])); put(f'Ethron{tg_}on', ci(r['on_trail'])); put(f'Ethron{tg_}prec', f2(r['prec']))
        put(f'Ethron{tg_}outrec', pct(r['out_rec'], 0)); put(f'Ethron{tg_}outs', ci(r['outs_found']))
        put(f'Ethron{tg_}topthree', str(r['top3_out'])); put(f'Ethron{tg_}scanned', ci(r['scanned']))
        put(f'Ethron{tg_}ms', f"{r['time_ms']:,.0f}" if r['time_ms'] >= 1000 else
            f"{r['time_ms']:.1f}" if r['time_ms'] >= 10 else f"{r['time_ms']:.2f}")
        put(f'Ethron{tg_}eth', ci(r['eth_on_trail']))
        put(f'Ethron{tg_}top', topname(r))
        E_ = set(r['edges'])                                       # trail cash-outs returned, by exchange
        for fam in byx:
            put(f"Ethron{tg_}outs{''.join(ch for ch in fam if ch.isalpha())}",
                ci(sum(1 for x in tr if x['eid'] in E_ and x['dst_kind'] != 0 and x['dst_name'].startswith(fam))))
        if m in ('TRG-L (no dedup)', 'TRG-L (wide)'):
            L.append(r'\midrule')
        tms = f"{r['time_ms']:,.0f}" if r['time_ms'] >= 100 else (f"{r['time_ms']:.1f}" if r['time_ms'] >= 10 else f"{r['time_ms']:.2f}")
        L.append(f"{RNM[m]} & {r['n']} & {r['on_trail']} & {pct(r['out_rec'], 0)} & {r['outs_found']} & "
                 f"{r['top3_out']} & {kcount(r['scanned'])} & {tms} \\\\")
    open(f'{OUT}/tab_ronin.tex', 'w', newline='\n').write('\n'.join(L))
    f2_ = f'{RES}/real_trail_check.pkl'
    if os.path.exists(f2_):
        TC = pickle.load(open(f2_, 'rb'))
        hop1 = {x['dst'] for x in RO['trail'] if x['hop'] == 1}
        ex_ = TC['exploiter']
        put('Ethcaseacctn', ci(len(TC['accounts']) - 1)); put('Ethcasecleann', ci(len(TC['clean'])))
        put('Ethcaseexothereth', ci(TC['ex_other_eth'])); put('Ethcaseexothern', ci(TC['ex_other_n']))
        helpers = sorted({a for a, _ in TC['other'][ex_] if a in hop1})
        put('Ethcasehelpern', ci(len(helpers)))
        put('Ethcasehelpereth', ci(sum(e for a, e in TC['other'][ex_] if a in hop1)))
        put('Ethcaseexrest', f"{TC['ex_other_eth'] - sum(e for a, e in TC['other'][ex_] if a in hop1):.1f}")
        put('Ethcaseexrestn', ci(sum(1 for a, _ in TC['other'][ex_] if a not in hop1)))
    _dg = globals().get('RDIAG')                                 # R1 runs, R2 and the R1 diagnostic
    RT1 = sum(R['runtime_s'] for R in RI) + RO['runtime_s'] + (_dg['runtime_s'] if _dg else 0)
    put('EthRuntimeH', f'{RT1 / 3600:.1f}' if RI else '--')
    hc = RO['methods']['Haircut']; tl = RO['methods']['TRG-L']
    put('EthronScanRatio', ci(hc['scanned'] / max(tl['scanned'], 1)))
    put('EthronTimeRatio', ci(hc['time_ms'] / max(tl['time_ms'], 1e-9)))

# ======================================================================= RQ3-RQ6 on real Ethereum traffic, documented thefts
# Unit of analysis as in R1: the test incidents of all runs are pooled (the real background is the same in every run);
# 95% intervals are percentile bootstraps over incidents and paired comparisons are incident-level.
RUNS = [0, 1, 2]


def real_runs(prefix):
    R_ = [pickle.load(open(f, 'rb')) for f in (f'{RES}/{prefix}_seed{s}.pkl' for s in RUNS) if os.path.exists(f)]
    if len(R_) not in (0, len(RUNS)):
        print(f'WARNING: only {len(R_)} of {len(RUNS)} {prefix} results')
    return R_


def pooled(Rs_, get):
    """Per-incident values get(R) of all runs, concatenated."""
    return np.concatenate([np.asarray(get(R), float) for R in Rs_])


def boot_ci(x, seed=0, B=10000):
    x = np.asarray(x, float); g = np.random.default_rng(seed)
    b = np.concatenate([x[g.integers(0, len(x), (1000, len(x)))].mean(1) for _ in range(B // 1000)])
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def reads(x):
    """Record counts in running text: 662; 56,900; 1.03 million."""
    return f'{x / 1e6:.2f} million' if x >= 1e6 else ci(x)


ATT = {'mimicry': ('div', [('TRG-L', 'TRGL'), ('TRG-L guard 0.5', 'GH'), ('TRG-L guard 1.0', 'GO'), ('TRG-L saturating', 'SAT'),
                           ('TRG-R', 'TRGR'), ('Haircut', 'HC'), ('FIFO', 'FIFO'), ('TTR', 'TTR'), ('Value-guided beam', 'VAL')]),
       'dust': ('dust', [('TRG-L (material scan)', 'MAT'), ('TRG-L (chronological scan)', 'CHR'), ('BFS', 'BFS'), ('Haircut', 'HC'),
                         ('TTR', 'TTR')]),
       'slow': ('slow', [('TRG-L', 'TRG'), ('TRG-R', 'TRGR'), ('Haircut', 'HC'), ('TTR', 'TTR')])}
for part, (pt, meths_) in ATT.items():
    RA = real_runs(f'real_attack_{part}')
    if not RA:
        continue
    lev = sorted(set.intersection(*[set(R['levels']) for R in RA]))
    put(f'Eth{pt}n', ci(sum(R['n_test'] for R in RA)))
    for x in lev:
        for m, t in meths_:
            for k in ['final_hit', 'rec', 'f1', 'prec'] + (['diverted', 'top3'] if part == 'mimicry' else []):
                v = pooled(RA, lambda R: R['levels'][x]['rows'][m][k])
                put(f'Eth{pt}{t}{k.replace("_", "")}{T(x)}', f3(v.mean()))
                if k in ('final_hit', 'rec') and x in (lev[0], 0.3, 0.45, lev[-1]):
                    lo, hi = boot_ci(v)
                    put(f'Eth{pt}{t}{k.replace("_", "")}{T(x)}lo', f3(lo)); put(f'Eth{pt}{t}{k.replace("_", "")}{T(x)}hi', f3(hi))
            v = pooled(RA, lambda R: R['levels'][x]['rows'][m]['touched'])
            if not np.isnan(v).any():
                put(f'Eth{pt}{t}reads{T(x)}', reads(v.mean()))
        W_ = [R['levels'][x].get('w_rob') for R in RA]
        if W_[0] is not None:
            for j, c in enumerate('ITBRC'):
                put(f'Eth{pt}w{c}{T(x)}', f2(np.mean([w_[j] for w_ in W_])))
        if part == 'mimicry':
            put(f'Ethprimmimic{T(x)}', f3(pooled(RA, lambda R: R['levels'][x]['primary_is_mimic']).mean()))
            # how much of the evidence TRG had found where the mimic still wins against the value guard
            g_ = lambda k: pooled(RA, lambda R: R['levels'][x]['rows']['TRG-L guard 1.0'][k])
            dv = g_('diverted') == 1
            put(f'EthdivGOnum{T(x)}', ci(dv.sum()))
            if dv.any():
                put(f'EthdivGOlost{T(x)}', f3(g_('rec')[dv].mean())); put(f'EthdivGOkept{T(x)}', f3(g_('rec')[~dv].mean()))
            ty_ = np.concatenate([R['typology'] for R in RA])
            for m, t in [('TRG-L guard 1.0', 'GO'), ('Haircut', 'HC')]:
                h_ = pooled(RA, lambda R: R['levels'][x]['rows'][m]['final_hit'])
                for k in ('peel', 'fan'):
                    put(f'Ethdiv{t}{k}h{T(x)}', f3(h_[ty_ == k].mean()))
            # value guard against haircut taint and against ranking by chain score, exact McNemar over incidents
            a = pooled(RA, lambda R: R['levels'][x]['rows']['TRG-L guard 1.0']['final_hit'])
            for m, t in [('Haircut', 'HC'), ('TRG-L', 'TRGL')]:
                b = pooled(RA, lambda R: R['levels'][x]['rows'][m]['final_hit'])
                n10, n01 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
                put(f'EthdivGO{t}p{T(x)}', pfmt(binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0))
                put(f'EthdivGO{t}a{T(x)}', ci(n10)); put(f'EthdivGO{t}b{T(x)}', ci(n01))
        if part == 'slow':
            sp = pooled(RA, lambda R: R['levels'][x]['span_days'])
            put(f'Ethslowspan{T(x)}', f'{sp.mean():.1f}'); put(f'Ethslowover{T(x)}', pct(np.mean(sp > 7), 0))
    if part == 'mimicry':                                          # taint on the clean ledger, event-driven (Table VI, note)
        for m, t in [('Haircut', 'HC'), ('FIFO', 'FIFO')]:
            put(f'Ethevent{t}', reads(pooled(RA, lambda R: R['levels'][0.0]['rows'][m]['touched']).mean()))

RB = real_runs('real_budget')
if RB:
    for name, pt in [('beam', 'beam'), ('depth', 'depth'), ('scanbudget', 'scan')]:
        for x in RB[0][name]:
            for k, kt in [('f1', 'f'), ('final_hit', 'h'), ('rec', 'r'), ('scanned', 'scn')]:
                v = pooled(RB, lambda R: R[name][x][k]).mean()
                put(f'Eth{pt}{kt}{T(x)}', ci(v) if k == 'scanned' else f3(v))
    for c in RB[0]['ablation']:
        for k, kt in [('f1', 'f'), ('final_hit', 'h')]:
            put(f"Ethab{c.replace('-', '')}{kt}", f3(pooled(RB, lambda R: R['ablation'][c][k]).mean()))
    for m in RB[0]['context']:
        for bd in RB[0]['context'][m]:
            put(f'Ethctx{m}{T(bd)}', f3(pooled(RB, lambda R: R['context'][m][bd]['rec']).mean()))
    put('Ethctxgreedytok', ci(pooled(RB, lambda R: R['context']['greedy'][2000]['tokens']).mean()))
    hood = pooled(RB, lambda R: R['hood'])
    put('Ethhoodmed', ci(np.median(hood))); put('Ethhoodmean', reads(hood.mean()))
    for cr in RB[0]['evr']:
        for m in RB[0]['evr'][cr]:
            for k, kt in [('contra', 'c'), ('rec', 'r'), ('prim', 'p')]:
                v = pooled(RB, lambda R: R['evr'][cr][m][k]).mean()
                put(f'Ethevr{m}{T(cr)}{kt}', pct(v) if k in ('contra', 'prim') else f3(v))
    bad_ = max(pooled(RB, lambda R: R['evr'][cr][m]['contra']).max() for cr in RB[0]['evr'] for m in ('with', 'discard'))
    assert bad_ == 0, 'a contradicted record passed snapshot validation'
    for m, t in [('TRG-L', 'TRGL'), ('TTR', 'TTR'), ('Haircut', 'HC')]:
        for mr in RB[0]['missing']:
            for k, kt in [('rec', 'r'), ('final_hit', 'h')]:
                put(f'Ethmiss{t}{T(mr)}{kt}', f3(pooled(RB, lambda R: R['missing'][mr][m][k]).mean()))
    for g in ('scripted', 'adversarial'):
        for k in ('claims', 'false', 'by_id', 'released_false'):
            put(f"Ethclaims{g}{k.replace('_', '')}", ci(sum(R['claims'][g][k] for R in RB)))

# run time of all tests on real traffic: R1 and the Ronin case one at a time, R3, R4 and the checks two jobs at a time
RT2 = [R['runtime_s'] for p in ('real_attack_mimicry', 'real_attack_dust', 'real_attack_slow', 'real_budget', 'real_inv') for R in real_runs(p)]
if RT2:
    put('EthRuntimeAllH', f'{(RT1 + sum(RT2) / 2) / 3600:.0f}')

f = f'{RES}/real_thefts.pkl'
if os.path.exists(f):
    TH = pickle.load(open(f, 'rb'))
    TT = {'ronin': 'ron', 'arthur': 'art', 'revest': 'rev'}
    share = lambda v: pct(v, 0 if v > 0.99999 else 1)                  # 100% only if nothing is missing
    for key, r in TH['cases'].items():
        p = f'Eththeft{TT[key]}'
        put(p + 'utc', r['seed']['utc']); put(p + 'seed', f"{r['seed']['eth']:,.1f}"); put(p + 'inflow', f"{r['inflow_eth']:,.1f}")
        put(p + 'addr', r['addr'][:6] + '\\ldots'); put(p + 'trail', ci(r['trail_n'])); put(p + 'outs', ci(r['trail_outs']))
        put(p + 'outeth', ci(r['trail_eth_out'])); put(p + 'win', f"{r['window_records'] / 1e6:.1f}")
        put(p + 'nb', ci(r['nb'])); put(p + 'nbwide', ci(r['nb_wide'])); put(p + 'hops', str(max(x['hop'] for x in r['trail'])))
        for m, t in [('TRG-L', 'TRGL'), ('TRG-L (wide)', 'TRGW'), ('Haircut', 'HC'), ('TTR', 'TTR'), ('BFS', 'BFS')]:
            x = r['methods'][m]
            put(p + t + 'n', ci(x['n'])); put(p + t + 'on', ci(x['on_trail'])); put(p + t + 'outrec', share(x['out_rec']))
            put(p + t + 'outs', ci(x['outs_found'])); put(p + t + 'reads', ci(x['scanned']))
            put(p + t + 'ms', f"{x['time_ms']:.1f}" if x['time_ms'] >= 1 else f"{x['time_ms']:.2f}")
    # the two smaller thefts, every method: records on the trail / returned, share of the cash-out value, records read
    L = []
    for m in ['BFS', 'Random walk', 'Poison', 'FIFO', 'Haircut', 'APPR', 'TTR', 'Value-guided beam', 'TRG-U', 'TRG-L', 'TRG-L (wide)',
              'Haircut (wide)']:
        if m == 'TRG-L (wide)':
            L.append(r'\midrule')
        nm = {'TRG-L (wide)': 'TRG, $b{=}256$, $k{=}50$', 'Haircut (wide)': 'Haircut, same output'}.get(m) or SHORT[m]
        cells = []
        for key in ('arthur', 'revest'):
            x = TH['cases'][key]['methods'][m]
            cells += [f"{x['on_trail']}/{x['n']}", share(x['out_rec']), kcount(x['scanned'])]
        L.append(f'{nm} & ' + ' & '.join(cells) + r' \\')
    open(f'{OUT}/tab_thefts.tex', 'w', newline='\n').write('\n'.join(L))

# ======================================================================= scalability
f = f'{RES}/scale.pkl'
if os.path.exists(f):
    SC = pickle.load(open(f, 'rb'))
    L = []
    for N in sorted(SC):
        r = SC[N]
        L.append(f"{N:,} & {r['M']:,} & {r['feat_s']:.2f} & {r['sage_inf_s']:.2f} & {r['trg'][0]:.2f} / {r['trg'][1]:.2f} & "
                 f"{r['ttr'][0]:.2f} / {r['ttr'][1]:.2f} & {r['haircut'][0]:.1f} / {r['haircut'][1]:.1f} & "
                 f"{r['fifo'][0]:.1f} / {r['fifo'][1]:.1f} & {r['evr'][0]:.1f} & {r['trg_peak_kb']:.0f} \\\\")
    open(f'{OUT}/tab_scale.tex', 'w', newline='\n').write('\n'.join(L))
    Ns = sorted(SC)
    put('RscMlo', ci(SC[Ns[0]]['M'])); put('RscMhi', ci(SC[Ns[-1]]['M']))
    put('RscTRGlo', f2(min(SC[n]['trg'][0] for n in Ns))); put('RscTRGhi', f2(max(SC[n]['trg'][0] for n in Ns)))
    put('RscHClo', f2(SC[Ns[0]]['haircut'][0])); put('RscHChi', f'{SC[Ns[-1]]["haircut"][0]:.0f}')
    put('RscFIFOhi', f'{SC[Ns[-1]]["fifo"][0]:.0f}'); put('RscTTRhi', f2(SC[Ns[-1]]['ttr'][0]))
    put('RscEVRhi', f2(SC[Ns[-1]]['evr'][0])); put('RscFEAThi', f2(SC[Ns[-1]]['feat_s'])); put('RscSAGEhi', f2(SC[Ns[-1]]['sage_inf_s']))
    put('RscGenhi', f'{SC[Ns[-1]]["gen_s"]:.0f}'); put('RscIdxhi', f2(SC[Ns[-1]]['index_s'])); put('RscIdxMB', f'{SC[Ns[-1]]["index_mb"]:.0f}')
    put('RscWinhi', ci(SC[Ns[-1]]['window_records'])); put('RscWinlo', ci(SC[Ns[0]]['window_records']))
    put('RscNhi', ci(Ns[-1])); put('RscNlo', ci(Ns[0]))
    put('RscHCgrowth', f'{SC[Ns[-1]]["haircut"][0] / SC[Ns[0]]["haircut"][0]:.0f}')
    put('RscMgrowth', f'{SC[Ns[-1]]["M"] / SC[Ns[0]]["M"]:.0f}')
    put('RscTRGpeakmax', ci(max(SC[n]['trg_peak_kb'] for n in Ns)))

with open(f'{OUT}/macros.tex', 'w', newline='\n') as fh:
    fh.write('% generated by code/tables.py from results/*.pkl -- do not edit by hand\n')
    for k in sorted(mac):
        fh.write(f'\\newcommand{{\\{k}}}{{{mac[k]}}}\n')
print(len(mac), 'macros')

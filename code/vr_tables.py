"""Tables and macros of Value Reconciliation (R6, RQ2, RQ3), and the eight documented thefts (R2).
Usage: python vr_tables.py  ->  tables/macros_vr.tex, tab_vr.tex, tab_vr_syn.tex, tab_vr_attacks.tex, tab_paths_vr.tex, tab_cases.tex, tab_vr_dev.tex
Real traffic: the pooled test incidents of the three runs; exact McNemar tests (cash-out) and Wilcoxon signed-rank tests (recall, F1),
Holm-corrected within each metric over all attack levels and both comparisons (TRG alone, haircut taint).  SynLedger: means over seeds;
paired Wilcoxon signed-rank tests over the per-seed means."""
import os, pickle
import numpy as np
from scipy.stats import wilcoxon, binomtest
import common as C

RES = C.RES
OUT = os.environ.get('BETA_PAPER', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'paper')) + '/tables'
mac = {}
METH = {'TRG-L': 'T', 'BETA': 'B', 'BETA (same n)': 'BN', 'VR': 'V', 'VR (lifo)': 'VL', 'VR (haircut)': 'VH', 'Haircut': 'H', 'Haircut (cut)': 'HC'}
NAME = {'TRG-L': 'TRG alone', 'BETA': r'\textbf{BETA (TRG + VR)}', 'BETA (same n)': r'BETA, as many records as TRG', 'VR': 'VR alone', 'VR (lifo)': 'VR, LIFO only',
        'VR (haircut)': 'VR, haircut only', 'Haircut': 'Haircut taint', 'Haircut (cut)': r'Haircut taint, 3\% cut'}
f3 = lambda x: f'{x:.3f}'
f2 = lambda x: f'{x:.2f}'
ci = lambda x: f'{x:,.0f}'
pct = lambda x, d=1: f'{100 * x:.{d}f}\\%'


def T(x):
    s = f'{x}'.replace('.', '').replace('-', 'm')
    return ''.join('ABCDEFGHIJ'[int(c)] if c.isdigit() else c for c in s)


def put(k, v):
    k = k.replace('f1', 'fone').replace('_', '').replace('top3', 'topthree')
    assert k.isalpha(), k
    assert k not in mac or mac[k] == v, k
    mac[k] = v.replace('-', r'\ensuremath{-}', 1) if v[:1] == '-' and v[1:2].isdigit() else v


def pfmt(p):
    return r'\ensuremath{<}0.001' if p < 1e-3 else f'\\ensuremath{{=}}{p:.3f}'


def holm(d):
    run, out = 0.0, {}
    for i, (p, k) in enumerate(sorted((p, k) for k, p in d.items())):
        run = max(run, min(1.0, (len(d) - i) * p)); out[k] = run
    return out


def boot(x, seed=0, B=10000):
    x = np.asarray(x, float); g = np.random.default_rng(seed)
    b = np.concatenate([x[g.integers(0, len(x), (1000, len(x)))].mean(1) for _ in range(B // 1000)])
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def kc(x):
    return f'{x / 1e6:.2f}M' if x >= 1e6 else (f'{x / 1e3:.1f}k' if x >= 1e4 else f'{x:,.0f}')


def write(name, rows):
    open(f'{OUT}/{name}.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(rows))


# ------------------------------------------------------------------------------------------------- real traffic (R6)
PART = dict(mimicry='div', dust='dust', slow='slow')
RV = {p: [pickle.load(open(f'{RES}/real_vr_{p}_seed{s}.pkl', 'rb')) for s in range(3)] for p in PART}
pool = lambda p, x, m, k: np.concatenate([np.asarray(R['levels'][x][m][k], float) for R in RV[p]])
LEV = {p: sorted(set.intersection(*[set(R['levels']) for R in RV[p]])) for p in PART}
raw = {}
chk = low = up = cert = wrong = blind = 0
for p, pt in PART.items():
    for x in LEV[p]:
        for m, t in METH.items():
            for k in ('prec', 'rec', 'f1', 'final_hit', 'top3', 'scanned', 'n_edges', 'decoy', 'real', 'diverted'):
                v = pool(p, x, m, k).mean(); put(f'Vr{pt}{t}{k}{T(x)}', ci(v) if k == 'scanned' else (f'{v:.1f}' if k == 'n_edges' else f3(v)))
        for m, t, b in (('TRG-L', 'T', 'BETA'), ('Haircut', 'H', 'BETA')):
            a, h = pool(p, x, b, 'final_hit'), pool(p, x, m, 'final_hit')
            n10, n01 = int(((a == 1) & (h == 0)).sum()), int(((a == 0) & (h == 1)).sum())
            put(f'Vr{pt}win{t}{T(x)}', ci(n10)); put(f'Vr{pt}lose{t}{T(x)}', ci(n01))
            raw.setdefault('h', {})[p, x, t] = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            lo, hi = boot(a - h); put(f'Vr{pt}dh{t}{T(x)}', f'{(a - h).mean():+.3f}'); put(f'Vr{pt}dh{t}lo{T(x)}', f'{lo:+.3f}'); put(f'Vr{pt}dh{t}hi{T(x)}', f'{hi:+.3f}')
            for k, kt in (('rec', 'r'), ('f1', 'f')):
                a_, h_ = pool(p, x, 'BETA (same n)', k), pool(p, x, m, k)
                raw.setdefault(kt, {})[p, x, t] = wilcoxon(a_, h_, zero_method='zsplit').pvalue if np.any(a_ != h_) else 1.0
                lo, hi = boot(a_ - h_); put(f'Vr{pt}d{kt}{t}{T(x)}', f'{(a_ - h_).mean():+.3f}'); put(f'Vr{pt}d{kt}{t}lo{T(x)}', f'{lo:+.3f}'); put(f'Vr{pt}d{kt}{t}hi{T(x)}', f'{hi:+.3f}')
        B = {k: pool(p, x, 'bounds', k) for k in ('n', 'low_ok', 'up_ok', 'cert', 'cert_right', 'visible', 'width', 'ms', 'unresolved')}
        chk += B['n'].sum(); low += B['low_ok'].sum(); up += B['up_ok'].sum(); cert += B['cert'].sum()
        w = (B['cert'] == 1) & (B['cert_right'] == 0); wrong += (w & (B['visible'] == 1)).sum(); blind += (w & (B['visible'] == 0)).sum()
        put(f'Vr{pt}cert{T(x)}', pct(B['cert'].mean(), 0)); put(f'Vr{pt}width{T(x)}', f3(np.nanmean(B['width']))); put(f'Vr{pt}vis{T(x)}', pct(B['visible'].mean(), 0))
adj = {k: holm(v) for k, v in raw.items()}
for k, d in adj.items():
    for (p, x, t), v in d.items():
        put(f'Vr{PART[p]}p{k}{t}{T(x)}', pfmt(v))
put('Vrchecks', ci(chk)); put('Vrlowok', ci(low)); put('Vrupok', ci(up)); put('Vrcertn', ci(cert)); put('Vrcertwrong', ci(wrong)); put('Vrcertblind', ci(blind))
put('Vrqueries', ci(sum(len(pool(p, x, 'BETA', 'rec')) for p in PART for x in LEV[p])))
put('Vrms', f"{pool('mimicry', 0.0, 'VR', 'time_ms').mean():.1f}"); put('Vrboundsms', f"{pool('mimicry', 0.0, 'bounds', 'ms').mean():.0f}")
put('Vrmaxreads', ci(max(pool(p, x, 'VR', 'scanned').max() for p in PART for x in LEV[p])))
typ = np.concatenate([R['typology'] for R in RV['mimicry']])
for m, t in (('TRG-L', 'T'), ('BETA', 'B'), ('Haircut', 'H')):
    for y in ('peel', 'fan'):
        put(f'Vrtyp{t}{y}', f2(pool('mimicry', 0.0, m, 'final_hit')[typ == y].mean()))
# the rows of the stored runs of R1 and R3 must come out again
for p, m0 in (('mimicry', 'TRG-L guard 1.0'), ('slow', 'TRG-L'), ('dust', 'TRG-L (material scan)')):
    for s in range(3):
        R0 = pickle.load(open(f'{RES}/real_attack_{p}_seed{s}.pkl', 'rb'))
        for x in RV[p][s]['levels']:
            for m, mm in (('TRG-L', m0), ('Haircut', 'Haircut')):
                for k in ('final_hit', 'rec', 'f1'):
                    assert np.allclose(RV[p][s]['levels'][x][m][k], R0['levels'][x]['rows'][mm][k]), (p, s, x, m, k)
print('TRG and haircut rows equal those of the stored attack runs')
SHOW = ['Haircut', 'Haircut (cut)', 'TRG-L', 'VR', 'VR (lifo)', 'VR (haircut)', 'BETA (same n)', 'BETA']
COL = [('mimicry', 0.0), ('mimicry', 0.3), ('mimicry', 0.45), ('dust', 256), ('slow', 2), ('slow', 4), ('slow', 16)]
rows = []
for m in SHOW:
    if m in ('TRG-L', 'BETA (same n)'):
        rows.append(r'\midrule')
    c = []
    for k in ('prec', 'rec', 'f1'):
        c.append(f2(pool('mimicry', 0.0, m, k).mean()))
    for p, x in COL:
        v = pool(p, x, m, 'final_hit').mean(); best = max(round(pool(p, x, q, 'final_hit').mean(), 3) for q in SHOW)
        c.append(f'\\textbf{{{v:.3f}}}' if round(v, 3) == best else f3(v))
    rows.append(f'{NAME[m]} & ' + ' & '.join(c) + f" & {kc(pool('mimicry', 0.0, m, 'scanned').mean())} \\\\")
write('tab_vr', rows)
rows = []
for p, x in [(p, x) for p in PART for x in LEV[p]]:
    tag = {'mimicry': f'$\\zeta={x}$', 'dust': f'{x} dust', 'slow': f'delay $\\times{x}$'}[p]
    c = [f3(pool(p, x, m, k).mean()) for k in ('final_hit', 'rec', 'f1') for m in ('Haircut', 'TRG-L', 'BETA (same n)', 'BETA')]
    rows.append((r'\midrule' + '\n' if rows and x == LEV[p][0] else '') + tag + ' & ' + ' & '.join(c) + f" & {mac['Vr' + PART[p] + 'cert' + T(x)]} \\\\")
write('tab_vr_attacks', rows)

# ------------------------------------------------------------------------------------------------- SynLedger
VS = [pickle.load(open(f'{RES}/vr_seed{s}.pkl', 'rb')) for s in C.EVAL_SEEDS]
MS = ('TRG-L', 'BETA', 'BETA (same n)', 'VR', 'Haircut')
sm = lambda get, m, k, S=VS: np.array([np.nanmean(get(R)[m][k]) for R in S])
for s, R in enumerate(VS):
    M = pickle.load(open(f'{RES}/main_seed{s}.pkl', 'rb'))
    assert abs(np.mean(R['clean']['TRG-L']['f1']) - M['paths']['TRG-L']['f1']) < 1e-9 and abs(np.mean(R['clean']['Haircut']['f1']) - M['paths']['Haircut']['f1']) < 1e-9
cl = lambda R: R['clean']
for m in MS:
    for k in ('prec', 'rec', 'f1', 'final_hit', 'top3', 'lr_rec', 'decoy', 'scanned', 'n_edges'):
        v = sm(cl, m, k).mean(); put(f'Vs{METH[m]}{k}', ci(v) if k == 'scanned' else (f'{v:.1f}' if k == 'n_edges' else f3(v)))
for m in ('TRG-L', 'Haircut'):
    for b, k, kt in (('BETA', 'final_hit', 'h'), ('BETA', 'f1', 'f'), ('BETA', 'rec', 'r'), ('BETA (same n)', 'f1', 'nf'), ('BETA (same n)', 'rec', 'nr')):
        d = sm(cl, b, k) - sm(cl, m, k); put(f'Vsd{kt}{METH[m]}', f'{d.mean():+.3f}'); put(f'Vsp{kt}{METH[m]}', pfmt(wilcoxon(d).pvalue if np.any(d) else 1.0))
        lo, hi = boot(d); put(f'Vsd{kt}{METH[m]}lo', f'{lo:+.3f}'); put(f'Vsd{kt}{METH[m]}hi', f'{hi:+.3f}')
AS = [R for R in VS if 'slow' in R]
cn = cw = cb = 0
for R in VS:
    for r in [R['clean']] + ([r for q in ('diversion', 'dust', 'slow') for r in R[q].values()] if 'slow' in R else []):
        b = {k: np.array(v) for k, v in r['bounds'].items()}; w = (b['cert'] == 1) & (b['right'] == 0)
        cn += b['cert'].sum(); cw += (w & (b['visible'] == 1)).sum(); cb += (w & (b['visible'] == 0)).sum()
put('Vscertn', ci(cn)); put('Vscertwrong', ci(cw)); put('Vscertblind', ci(cb)); put('Vscert', pct(np.mean([np.mean(R['clean']['bounds']['cert']) for R in VS]), 0))
rows = []
for q, pt in (('diversion', 'div'), ('dust', 'dust'), ('slow', 'slow')):
    for x in AS[0][q]:
        tg = T(x) if not isinstance(x, tuple) else T(x[0]) + ('W' if x[1] == 30 else '')
        for m in MS:
            for k in ('final_hit', 'rec', 'f1'):
                put(f'Vs{pt}{METH[m]}{k}{tg}', f3(sm(lambda R: R[q][x], m, k, AS).mean()))
        lab = {'diversion': f'$\\zeta={x}$', 'dust': f'{x} dust', 'slow': f'delay $\\times{x[0]}$, {x[1]} days' if q == 'slow' else ''}[q]
        rows.append((r'\midrule' + '\n' if rows and x == list(AS[0][q])[0] else '') + lab + ' & ' + ' & '.join(
            f3(sm(lambda R: R[q][x], m, k, AS).mean()) for k in ('final_hit', 'rec', 'f1') for m in ('Haircut', 'TRG-L', 'BETA (same n)', 'BETA')) + r' \\')
write('tab_vr_syn', rows)
sd = lambda m, k: sm(cl, m, k).std(ddof=1)
rows = []
for m in ('BETA (same n)', 'BETA'):
    c = [f'{sm(cl, m, k).mean():.2f}$\\pm${sd(m, k):.2f}' for k in ('prec', 'rec', 'f1', 'final_hit', 'top3', 'lr_rec', 'decoy')]
    ms = sm(cl, m, 'time_ms'); p95 = np.mean([np.percentile(R['clean'][m]['time_ms'], 95) for R in VS])
    rows.append(f"{ {'BETA (same n)': 'BETA, as many records as TRG', 'BETA': NAME['BETA']}[m]} & " + ' & '.join(c) + f" & {sm(cl, m, 'scanned').mean():,.0f} & {ms.mean():.2f} / {p95:.2f} \\\\")
write('tab_paths_vr', rows)

# ------------------------------------------------------------------------------------------------- documented thefts (R2)
KEYS = ['ronin', 'harmony', 'deribit', 'lcx', 'revest', 'arthur', 'cream', 'upbit']
rows = []
CS = {k: pickle.load(open(f'{RES}/real_case_{k}.pkl', 'rb')) for k in KEYS}
for k, r in CS.items():
    a, p = r['methods'], r['parts']; b, h = p['methods']['BETA'], p['methods']['Haircut']; t = f'Vt{k}'
    put(t + 'eth', ci(p['eth'])); put(t + 'parts', ci(p['n'])); put(t + 'trail', ci(p['trail_n'])); put(t + 'outs', ci(p['trail_outs'])); put(t + 'outeth', ci(p['trail_eth_out']))
    for q, z in (('B', b), ('H', h)):
        put(t + q + 'n', ci(z['n'])); put(t + q + 'rec', pct(z['rec'], 0)); put(t + q + 'out', pct(z['out_rec'], 0)); put(t + q + 'outs', ci(z['outs_found'])); put(t + q + 'prec', pct(z['prec'], 0)); put(t + q + 'reads', ci(z['reads']))
    put(t + 'ms', f"{b['ms']:.1f}"); put(t + 'Bon', ci(b['on_trail'])); put(t + 'rep', ci(r['reported_seen'])); put(t + 'repB', ci(b['reported']))
    put(t + 'Tout', pct(a['TRG-L']['out_rec'], 0)); put(t + 'Twout', pct(a['TRG-L (wide)']['out_rec'], 0)); put(t + 'win', f"{r['window_records'] / 1e6:.1f}")
    rows.append(f"{r['name'].replace('_', chr(92) + '_')} & {r['seed']['utc'][:10]} & {p['eth']:,.0f} & {p['trail_n']} & {p['trail_outs']} & {p['trail_eth_out']:,.0f} & "
                f"{pct(a['TRG-L (wide)']['out_rec'], 0)} & {b['n']} & {pct(b['prec'], 0)} & {pct(b['rec'], 0)} & {pct(b['out_rec'], 0)} & {pct(h['rec'], 0)} & {pct(h['out_rec'], 0)} & {b['reads']:,} \\\\")
write('tab_cases', rows)
put('Vtmaxms', f"{max(r['parts']['methods']['BETA']['ms'] for r in CS.values()):.1f}"); put('Vtmaxreads', ci(max(r['parts']['methods']['BETA']['reads'] for r in CS.values())))
put('Vtfull', ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'][sum(r['parts']['methods']['BETA']['out_rec'] > .99 for r in CS.values())])

for m, t in (('BETA', 'B'), ('Haircut', 'H')):                       # as percentages, for the abstract and the conclusion
    put(f'Vpcthit{t}', pct(pool('mimicry', 0.0, m, 'final_hit').mean()))
    put(f'Vpctrec{t}', pct(pool('mimicry', 0.0, 'BETA (same n)' if t == 'B' else m, 'rec').mean()))
put('Vrcertwrongtext', 'None' if int(cw) + int(wrong) == 0 else ci(cw + wrong))
put('Vtmaxwin', f"{max(r['window_records'] for r in CS.values()) / 1e6:.0f}")

# ------------------------------------------------------------------------------------------------- development window
import exp_dev_vr as DV
DR = [pickle.load(open(f'{RES}/dev_vr_seed{s}.pkl', 'rb')) for s in (100, 101, 102)]
dm = lambda c, m, k: np.mean([R[c][m][k] for R in DR])               # k: precision, recall, F1, cash-out accuracy
day = lambda d: f"{int(d[8:])} {dict(zip(('05', '06'), ('May', 'June')))[d[5:7]]} {d[:4]}"
put('Vdevfirst', day(DV.DAYS[0])); put('Vdevlast', day(DV.DAYS[-1]))
SET = [('Haircut', 'Haircut taint'), ('TRG', 'TRG alone'), None, ('lifo gamma=0.95', r'LIFO, $\gamma_v{=}0.95$'), ('haircut gamma=0.95', r'Haircut, $\gamma_v{=}0.95$'),
       ('max gamma=0.95', r'\textbf{Larger of both, $\gamma_v{=}0.95$}'), ('max gamma=0.9', r'Larger of both, $\gamma_v{=}0.9$'), ('max gamma=1.0', r'Larger of both, $\gamma_v{=}1$'), None,
       ('max tau=0.01', r'Larger of both, $\tau_v{=}0.01$'), ('max tau=0.03', r'\textbf{Larger of both, $\tau_v{=}0.03$}'), ('max tau=0.05', r'Larger of both, $\tau_v{=}0.05$')]
write('tab_vr_dev', [r'\midrule' if x is None else f'{x[1]} & ' + ' & '.join(f3(dm(c, x[0], 3)) for c, _ in DV.CONDS) + f" & {dm('clean', x[0], 2):.3f} \\\\" for x in SET])

if __name__ == '__main__':
    with open(f'{OUT}/macros_vr.tex', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('% generated by vr_tables.py\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(mac.items())))
    print(len(mac), 'macros')

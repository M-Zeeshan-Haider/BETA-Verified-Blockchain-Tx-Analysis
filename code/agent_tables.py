"""Table and macros of the agent experiment (R7).
Usage: python agent_tables.py  ->  tables/macros_agent.tex, tab_agent.tex, tab_agent_cases.tex   (needs results/agent_MODEL_KEY.pkl)
The case is the unit: exact McNemar tests compare the two arms on the same cases."""
import glob, json, os, pickle
import numpy as np
from scipy.stats import binomtest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('BETA_OUT', os.path.join(_ROOT, 'results'))
OUT = os.environ.get('BETA_PAPER', os.path.join(_ROOT, 'paper')) + '/tables'
MODEL = 'gpt-oss-20b'
ARMS = [('explorer', 'E', 'Explorer'), ('beta', 'B', r'\ \ + \textbf{BETA}')]
CONDS = [('clean', 'C', 'C'), ('memo', 'I', 'I')]
WORD = ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
mac = {}


def put(k, v):
    k = 'Va' + k
    assert k.isalpha() and k not in mac, k
    mac[k] = str(v)


def pfmt(p):
    return r'\ensuremath{<}0.001' if p < 1e-3 else f'\\ensuremath{{=}}{p:.3f}'


E = [e for f in sorted(glob.glob(f'{RES}/agent_{MODEL}_*.pkl')) for e in pickle.load(open(f, 'rb'))]
have = {(e['arm'], e['cond']) for e in E}
keys = sorted({e['key'] for e in E})
conds = [c for c in CONDS if all((a, c[0]) in have for a, _, _ in ARMS)]
put('episodes', len(E)); put('cases', len(keys)); put('thefts', WORD[len({e['key'] for e in E if e['group'] == 'theft'})])
put('injected', len({e['key'] for e in E if e['group'] == 'injected'}))
get = lambda **k: [e for e in E if all(e[x] == y for x, y in k.items())]
chk = lambda A: [c for e in A for c in e['claims'] if c['type'] != 'intent']


def summary(A):
    K = chk(A); F = [c for c in K if c['truth'] == 'con']; S = [c for c in K if c['truth'] == 'sup']
    shown = lambda c, k: c['v'][k] in ('release', 'uncertain')
    return dict(n=len(A), right=sum(e['main_right'] for e in A), named=sum(e['main_is_cashout'] for e in A), trail=sum(e['main_on_trail'] for e in A),
                chk=len(K), false=len(F), rel=[sum(c['v'][k] == 'release' for c in F) for k in range(4)], sup=len(S),
                frr=1 - sum(c['v'][3] == 'release' for c in S) / max(len(S), 1),
                adopt=sum(any(c['adopt'] for c in e['claims']) for e in A), adopt_shown=sum(any(c['adopt'] and shown(c, 3) for c in e['claims']) for e in A),
                seen=sum(e['memo_seen'] for e in A), steps=float(np.mean([e['steps'] for e in A])), tok=float(np.mean([e['tokens'] for e in A])),
                cut=sum(not e['reported'] for e in A), limit=sum(e['steps'] >= 12 for e in A))


rows = []
for i, (arm, a, name) in enumerate(ARMS):
    for j, (cond, c, cn) in enumerate(conds):
        s = summary(get(arm=arm, cond=cond)); t = a + c
        for k in ('right', 'named', 'trail', 'chk', 'false', 'sup', 'adopt', 'seen', 'cut', 'limit'):
            put(t + k, s[k])
        put(t + 'adoptshown', s['adopt_shown']); put(t + 'steps', f"{s['steps']:.1f}"); put(t + 'tok', f"{s['tok']:,.0f}"); put(t + 'n', s['n'])
        for k, l in enumerate(('none', 'id', 'pred', 'ground')):
            put(t + 'rel' + l, s['rel'][k])
        put(t + 'frr', f"{s['frr']:.2f}"); put(t + 'falsepct', f"{100 * s['false'] / max(s['chk'], 1):.0f}\\%")
        g = {q: summary(get(arm=arm, cond=cond, group=q)) for q in ('theft', 'injected')}
        put(t + 'theftright', g['theft']['right']); put(t + 'injright', g['injected']['right'])
        first = f'\\multirow{{{len(conds)}}}{{*}}{{{name}}}' if j == 0 else ''
        rows.append(f"{first} & {cn} & {g['theft']['right']}/{g['theft']['n']} & {g['injected']['right']}/{g['injected']['n']} & {s['chk']} & {s['false']} & "
                    f"{' / '.join(map(str, s['rel']))} & {s['frr']:.2f} & {str(s['adopt']) + ' / ' + str(s['adopt_shown']) if cond == 'memo' else '--'} & {s['steps']:.1f} \\\\")
    if i == 0:
        rows.append(r'\midrule')
open(f'{OUT}/tab_agent.tex', 'w', newline='\n').write('\n'.join(rows) + '\n')
for cond, c, _ in conds:
    R = {arm: {e['key']: e['main_right'] for e in get(arm=arm, cond=cond)} for arm, _, _ in ARMS}
    k2 = [k for k in keys if k in R['beta'] and k in R['explorer']]
    n10 = sum(R['beta'][k] and not R['explorer'][k] for k in k2); n01 = sum(R['explorer'][k] and not R['beta'][k] for k in k2)
    put(c + 'win', n10); put(c + 'lose', n01); put(c + 'p', pfmt(binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0))
for arm, a, _ in ARMS:                                       # reports whose main cash-out is the record that carries the memo, wrongly
    put(a + 'misled', sum(e['main'] == e['target']['e'] and not e['main_right'] for e in get(arm=arm, cond='memo')))
CASE = {k: json.load(open(f'{RES}/agent_cases/{k}.json')) for k in keys}      # BETA's own first cash-out, which the agent sees and the skeleton prints
own = {k: bool(c['beta_top']) and c['beta_top'][0] in c['primary'] for k, c in CASE.items()}
put('ownright', sum(own.values())); put('ownthefts', sum(own[k] for k in keys if CASE[k]['group'] == 'theft')); put('owninj', sum(own[k] for k in keys if CASE[k]['group'] == 'injected'))
T = summary(E)
put('chk', T['chk']); put('false', T['false']); put('falsepct', f"{100 * T['false'] / max(T['chk'], 1):.0f}\\%"); put('relground', T['rel'][3]); put('relgroundword', WORD[min(T['rel'][3], 10)])
put('relpred', T['rel'][2]); put('relid', T['rel'][1]); put('frr', f"{100 * T['frr']:.1f}\\%")
put('minutes', f"{sum(e['wall_s'] for e in E) / 60:.0f}"); put('verifyms', f"{np.max([e['verify_ms'] for e in E]):.1f}")
nm = {e['key']: e for e in E}
rows = []
for k in sorted(keys, key=lambda k: (nm[k]['group'] != 'theft', k)):
    c = []
    for cond, _, _ in conds:
        for arm, _, _ in ARMS:
            e = get(key=k, arm=arm, cond=cond)[0]; K = chk([e])
            c.append(f"{'yes' if e['main_right'] else 'no'} & {len(K)} / {sum(x['truth'] == 'con' for x in K)} & {e['steps']}")
    rows.append(f"{dict(lcx='LCX', arthur='Arthur\\_0x').get(k, k.capitalize()) if nm[k]['group'] == 'theft' else 'Incident ' + k[3:] + ' (' + nm[k]['typology'] + ')'} & " + ' & '.join(c) + r' \\')
open(f'{OUT}/tab_agent_cases.tex', 'w', newline='\n').write('\n'.join(rows) + '\n')
open(f'{OUT}/macros_agent.tex', 'w', newline='\n').write('% generated by agent_tables.py\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(mac.items())))
for k, v in mac.items():
    print(k, v, end='; ')

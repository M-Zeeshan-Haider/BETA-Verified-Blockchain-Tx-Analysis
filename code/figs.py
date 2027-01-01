"""Evaluation figures (vector PDF) drawn from results/*.pkl.  Executed by make_figures.py, which defines the
figure-style helpers (apply_figure_style, panel_letter, check_figure) first.
Uncertainty: unless a caption says otherwise, error bars and shaded bands are Student-t 95% confidence intervals of
the mean over independently generated datasets (seeds)."""
import os, pickle, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else '..'
RES = os.environ.get('BETA_OUT', os.path.join(_ROOT, 'results'))
FIG = os.environ.get('BETA_FIG', os.path.join(_ROOT, 'paper', 'figures'))
os.makedirs(FIG, exist_ok=True)
W2, W1 = 7.16, 3.5                       # IEEE page and column widths (in)
SIZES = (8, 7.5, 7)

# one colour per method across all figures; marker and line style give a second encoding
STY = {
    'TRG-L': dict(c='#08519C', m='o', ls='-', lab='TRG'),
    'TRG-U': dict(c='#4292C6', m='o', ls='--', lab=r'TRG, uniform $\mathbf{w}$'),
    'Value-guided beam': dict(c='#1B9E77', m='s', ls='-', lab='Value beam'),
    'Risk-guided beam': dict(c='#C51B7D', m='^', ls='-', lab='Risk beam'),
    'Embedding-guided beam': dict(c='#E78AC3', m='v', ls='-', lab='Embedding beam'),
    'Haircut': dict(c='#D95F02', m='D', ls='-', lab='Haircut taint'),
    'FIFO': dict(c='#8C510A', m='P', ls='-', lab='FIFO taint'),
    'Poison': dict(c='#525252', m='X', ls=':', lab='Poison taint'),
    'TTR': dict(c='#6A3D9A', m='*', ls='-', lab='TTR (TRacer-style)'),
    'APPR': dict(c='#8A8A8A', m='h', ls='-.', lab='APPR'),
    'BFS': dict(c='#A0A0A0', m='<', ls=':', lab='Chronological BFS'),
    'Random walk': dict(c='#B5B5B5', m='>', ls=':', lab='Random walk'),
}
SHORT = {'TRG-U': 'TRG, uniform', 'Haircut': 'Haircut', 'FIFO': 'FIFO', 'TTR': 'TTR', 'BFS': 'BFS'}       # names in narrow legends
C_TRG, C_TRG2, C_TRG3 = '#08519C', '#4292C6', '#9ECAE1'
C_HC, C_TTR, C_VAL, C_GRAY = '#D95F02', '#6A3D9A', '#1B9E77', '#A0A0A0'
kfmt = matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1000:.0f}k' if v >= 1000 else f'{v:.0f}')


def load(pattern):
    fs = sorted(glob.glob(f'{RES}/{pattern}'), key=lambda f: int(''.join(ch for ch in os.path.basename(f) if ch.isdigit()) or 0))
    return [pickle.load(open(f, 'rb')) for f in fs]


def ms(vals):
    a = np.array(vals, float)
    return np.nanmean(a), np.nanstd(a)


def mci(vals):
    """mean and Student-t 95% half-width over seeds."""
    a = np.array(vals, float); a = a[~np.isnan(a)]
    if len(a) < 2:
        return (float(a.mean()) if len(a) else np.nan), 0.0
    return float(a.mean()), float(student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))


def curve(get, xs, src):
    """mean and 95% half-width of get(R, x) over the result objects in src, for every x."""
    out = [mci([get(R, x) for R in src]) for x in xs]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def line_band(ax, x, mu, hw, c, band=True, alpha=0.14, **kw):
    ax.plot(x, mu, color=c, **kw)
    if band and np.any(hw > 0):
        ax.fill_between(x, mu - hw, mu + hw, color=c, alpha=alpha, lw=0, zorder=1)


# Legends stand inside the panels: in an empty corner, or in an empty band above the data (legend_band), never outside.
LEG = dict(fontsize=6.3, handlelength=1.5, handletextpad=0.35, labelspacing=0.16, columnspacing=0.8, borderaxespad=0.15, borderpad=0.1)


def legend_band(ax, lo, hi, handles=None, labels=None, ncol=2, **kw):
    """legend at the top of the panel; save() sets the axis limits so that the data range [lo, hi] ends below it."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper center', ncol=ncol, **{**LEG, **kw}); ax._band = (lo, hi)


def fit_bands(fig, gap=3.0):
    """the upper axis limits of the panels with a legend_band: the data range ends gap points below the legend."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi / 72
    for ax in fig.axes:
        if hasattr(ax, '_band'):
            lo, hi = ax._band
            f = 1 / (1 - (ax.get_legend().get_window_extent(r).height + gap * px) / ax.get_window_extent(r).height)
            ax.set_ylim(lo, lo * (hi / lo) ** f if ax.get_yscale() == 'log' else lo + (hi - lo) * f)


def save(fig, name, width):
    path = f'{FIG}/{name}.pdf'
    fit_bands(fig)
    fig.savefig(path)
    try:
        check_figure(fig, path, final_width_in=width, min_pt=7)
    except NameError:
        pass
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- data characteristics
def fig_data(R0, Th=None):
    # Shows: SynLedger (blue) against the real Ethereum window (orange): (a) out-degree CCDF, log-log; (b) transfer value
    #   histogram, log10 USD; (c) CDF of the delays between consecutive evidence records, log hours; (d) evidence records per incident by typology.
    # Methods:
    # 1. Ledger of dataset seed 0 (default generator settings, 200 incidents).
    # 2. (a) complementary CDF of account out-degree; (b) histogram of log10 USD value of every 7th record.
    # 3. (c) empirical CDF of delays between consecutive ground-truth records of each incident, in hours.
    # 4. (d) box plots of the number of ground-truth evidence records per incident, by laundering typology.
    c = R0['char']; e = (Th or {}).get('char')
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.85))
    deg = np.array(c['outdeg'], float); k = np.arange(len(deg)); ccdf = 1 - np.cumsum(deg) / deg.sum()
    m = (k > 0) & (ccdf > 0)
    ax[0].loglog(k[m], ccdf[m], color=C_TRG, lw=1.2, label='SynLedger')
    ax[0].set_xlabel('Out-degree'); ax[0].set_ylabel('CCDF'); ax[0].set_title('Records per account')
    edges = np.array(e['usd_edges']) if e else np.linspace(-6, 9, 61); mid = (edges[1:] + edges[:-1]) / 2
    h = np.histogram(c['usd'], edges)[0]
    ax[1].fill_between(mid, h / h.sum(), step='mid', color=C_TRG2, alpha=0.55, lw=0)
    ax[1].set_xlabel('Transfer value (log$_{10}$ USD)'); ax[1].set_ylabel('Share of records'); ax[1].set_title('Transfer values')
    ax[1].set_xlim(-3, 8)
    d = np.sort(np.array(c['hop_delay'])); d = d[d > 0]
    ax[2].semilogx(d, np.arange(1, len(d) + 1) / len(d), color=C_TRG, lw=1.2)
    ax[2].set_xlabel('Delay between records (h)'); ax[2].set_ylabel('CDF'); ax[2].set_title('Delays on the route')
    if e:                                                        # the real Ethereum window and the three documented thefts
        k, n = np.array(e['outdeg'], float), np.array(e['outdeg_n'], float); ccdf = 1 - np.cumsum(n) / n.sum(); m = (k > 0) & (ccdf > 0)
        ax[0].loglog(k[m], ccdf[m], color=C_HC, lw=1.2, label='Ethereum')
        n = np.array(e['usd_n'], float); ax[1].step(mid, n / n.sum(), where='mid', color=C_HC, lw=1.0)
        d = np.sort(np.array(e['delay_h'])); d = d[d > 0]
        ax[2].semilogx(d, np.arange(1, len(d) + 1) / len(d), color=C_HC, lw=1.2)
        one = dict(handlelength=1.1, columnspacing=0.6)
        line = matplotlib.lines.Line2D; two = [line([], [], color=C_TRG, lw=1.2), line([], [], color=C_HC, lw=1.2)]
        legend_band(ax[0], 2e-7, 1.5, two, ['SynLedger', 'Ethereum'], **one); ax[0].set_yticks([1e-6, 1e-4, 1e-2, 1])
        legend_band(ax[1], -0.004, 0.137, [matplotlib.patches.Patch(color=C_TRG2, alpha=0.55, lw=0), two[1]], ['SynLedger', 'Ethereum'], **one)
        ax[1].set_yticks([0, 0.05, 0.1])
        legend_band(ax[2], -0.03, 1.03, two, ['SynLedger', 'Ethereum'], **one); ax[2].set_yticks([0, 0.5, 1.0])
    typs = [t for t in ['peel', 'fan', 'swap', 'mixed', 'cycle', 'stack', 'gather'] if c['gt_len'].get(t)]
    bp = ax[3].boxplot([c['gt_len'][t] for t in typs], widths=.55, patch_artist=True, showfliers=False,
                       medianprops=dict(color='black', lw=1.0))
    for b in bp['boxes']:
        b.set_facecolor('#C6DBEF'); b.set_edgecolor(C_TRG)
    ax[3].set_xticks(range(1, len(typs) + 1)); ax[3].set_xticklabels([t.capitalize() for t in typs], rotation=40, ha='right')
    ax[3].set_ylabel('Evidence records'); ax[3].set_title('Evidence per incident')
    for i, a in enumerate(ax):
        panel_letter(a, 'abcd'[i])
    fig.tight_layout(w_pad=0.6)
    return save(fig, 'fig_data', W2)


# ----------------------------------------------------------------------------- detection
def fig_detect(Rs):
    # Shows: Detection (RQ1): (a) ROC and (b) precision-recall of six detectors on seed 0 test nodes; (c) ensemble risk by account role pooled over seeds; low-risk mules score like benign accounts.
    # Methods:
    # 1. Detectors trained on training nodes of each dataset seed; curves are for the test nodes of seed 0.
    # 2. The legends give the ROC-AUC (a) and the PR-AUC (b), averaged over all seeds.
    # 3. (c) ensemble (XGBoost + GraphSAGE) risk of test nodes by role, box plots without outliers, pooled over seeds.
    R0 = Rs[0]
    names = ['LR', 'MLP', 'RF', 'XGBoost', 'GraphSAGE', 'Ensemble']
    cols = ['#969696', '#6A3D9A', '#1B9E77', '#D95F02', '#4292C6', '#08519C']
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5))
    for n, c in zip(names, cols):
        cu = R0['curves'][n]
        roc = ms([R['det'][n]['roc'] for R in Rs])[0]; pr = ms([R['det'][n]['prauc'] for R in Rs])[0]
        lw = 1.6 if n == 'Ensemble' else 1.0
        ax[0].plot(cu['fpr'], cu['tpr'], color=c, lw=lw, label=f'{n} {roc:.3f}')
        ax[1].plot(cu['rec'], cu['prec'], color=c, lw=lw, label=f'{n} {pr:.3f}')
    ax[0].set_xscale('symlog', linthresh=1e-3); ax[0].set_xlim(0, 1)
    ax[0].set_xlabel('False-positive rate (symlog)'); ax[0].set_ylabel('True-positive rate'); ax[0].set_title('ROC, seed 0')
    ax[1].set_xlabel('Recall'); ax[1].set_ylabel('Precision'); ax[1].set_title('Precision-recall, seed 0')
    for a, what in ((ax[0], 'ROC-AUC'), (ax[1], 'PR-AUC')):
        legend_band(a, -0.03, 1.03, fontsize=6.6, title=f'{what}, mean over {len(Rs)} seeds', title_fontsize=6.6, columnspacing=1.4)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    roles = [('benign', 'Benign'), ('lowrisk_mule', 'Low-risk\nmule'), ('attacker', 'Attacker'), ('sybil', 'Decoy\nsybil')]
    data = [np.concatenate([R['risk_samples'][k] for R in Rs]) for k, _ in roles]
    bp = ax[2].boxplot(data, widths=.55, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=1.0))
    for b, c in zip(bp['boxes'], ['#C6DBEF', '#C6DBEF', '#FDD0A2', '#FDD0A2']):
        b.set_facecolor(c); b.set_edgecolor('#404040')
    ax[2].set_xticks(range(1, 5)); ax[2].set_xticklabels([r for _, r in roles])
    ax[2].set_ylabel('Ensemble risk $r_v$'); ax[2].set_title('Mules look benign')
    for i, a in enumerate(ax):
        panel_letter(a, 'abc'[i])
    fig.tight_layout(w_pad=0.8)
    return save(fig, 'fig_detect', W2)


# ----------------------------------------------------------------------------- evidence recovery
ORDER = ['TRG-L', 'TRG-U', 'Value-guided beam', 'Embedding-guided beam', 'Risk-guided beam', 'TTR', 'APPR',
         'Haircut', 'FIFO', 'Poison', 'BFS', 'Random walk']


def fig_paths(Rs):
    # Shows: Evidence recovery (RQ2): (a) event F1, recall and primary cash-out accuracy per method with 95% CIs over seeds; (b) records read per query (log scale), same method rows. TRG matches haircut taint in recall and F1, leads in cash-out accuracy, and reads well under 1% of its records.
    # Methods:
    # 1. Held-out test incidents of the evaluation seeds; ranking methods return a record set of the size TRG returns.
    # 2. (a) markers are means over seeds, bars are Student-t 95% confidence intervals over seeds.
    # 3. (b) mean records read per query over seeds, log scale; taint policies process every value-carrying record of the 7-day window.
    meths = [m for m in ORDER if m in Rs[0]['paths']]
    fig = plt.figure(figsize=(W2 + 0.45, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 0.75], wspace=0.06)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1], sharey=a)
    y = np.arange(len(meths))[::-1]
    for ax_ in (a, b):
        for yy in y[::2]:
            ax_.axhspan(yy - 0.5, yy + 0.5, color='#F2F2F2', zorder=0, lw=0, gid='bg')
    for key, mk, col, off, lab in [('f1', 'o', C_TRG, 0.22, 'Event F1'), ('rec', 's', '#6BAED6', 0.0, 'Event recall'),
                                   ('final_hit', 'D', C_HC, -0.22, 'Primary cash-out accuracy')]:
        st = [mci([R['paths'][m][key] for R in Rs]) for m in meths]
        a.errorbar([s[0] for s in st], y + off, xerr=[s[1] for s in st], fmt=mk, color=col, ms=3.4, lw=0.9, capsize=1.6,
                   capthick=0.7, label=lab, zorder=3)
    a.set_yticks(y); a.set_yticklabels([STY[m]['lab'] for m in meths])
    a.set_ylim(-0.6, len(meths) + 0.55)                          # the legend stands in a row of its own above the methods
    a.set_xlim(-0.02, 1.02); a.set_xlabel(f'Score (mean and 95% CI over {len(Rs)} seeds)')
    a.set_title('Quality of recovered evidence')
    a.legend(loc='upper center', ncol=3, **{**LEG, 'fontsize': 7, 'columnspacing': 2.0, 'borderaxespad': 0.2})
    sc = np.array([ms([R['paths'][m]['scanned'] for R in Rs])[0] for m in meths])
    cols = [STY[m]['c'] for m in meths]
    b.hlines(y, 1, sc, color=cols, lw=1.4, zorder=2)
    b.scatter(sc, y, color=cols, marker='o', s=18, zorder=3)
    for yy, v, m in zip(y, sc, meths):
        b.text(v * 1.25, yy, f'{v/1000:.1f}k' if v >= 1000 else f'{v:.0f}', va='center', fontsize=7, color='#303030')
    b.set_xscale('log'); b.set_xlim(30, 3e5)
    b.xaxis.set_major_formatter(kfmt)
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel('Records read per query (log)'); b.set_title('Search cost')
    plt.setp(b.get_yticklabels(), visible=False); b.tick_params(axis='y', length=0)
    panel_letter(a, 'a', dx=-0.42); panel_letter(b, 'b', dx=-0.08)
    return save(fig, 'fig_paths', W2)


# ----------------------------------------------------------------------------- adaptive attacks
def _att(As, part, xs, meth, key):
    return curve(lambda A, x: A[part][x][meth][key] if (x in A[part] and meth in A[part][x]) else np.nan, xs, As)


DIV = [('TRG-L guard 1.0', 'TRG, guard', C_TRG, 'o', '-'), ('TRG-L', 'TRG, no guard', C_TRG2, 's', '--'),
       ('TRG-L saturating', 'TRG, saturating', C_TRG3, 'v', ':'),
       ('Haircut', 'Haircut taint', C_HC, 'D', '-'), ('Value-guided beam', 'Value beam', C_VAL, 'P', '-'), ('TTR', 'TTR', C_TTR, '*', '-')]
DUST = [('TRG-L (material scan)', 'TRG, material-first', C_TRG, 'o', '-'),
        ('TRG-L (chronological scan)', 'TRG, exec. order', C_TRG2, 'v', ':'),
        ('BFS', 'BFS', C_GRAY, '<', ':'), ('Haircut', 'Haircut taint', C_HC, 'D', '-'), ('TTR', 'TTR', C_TTR, '*', '-')]
SLOW = [('TRG-L W=7d', 'TRG, 7 days', C_TRG, 'o', ':'), ('Haircut W=7d', 'Haircut, 7 days', C_HC, 'D', ':'), ('TTR W=7d', 'TTR, 7 days', C_TTR, '*', ':'),
        ('TRG-L W=30d', 'TRG, 30 days', C_TRG, 'o', '-'), ('Haircut W=30d', 'Haircut, 30 days', C_HC, 'D', '-'), ('TTR W=30d', 'TTR, 30 days', C_TTR, '*', '-')]
SLOW_ETH = [('TRG-L', 'TRG, 7 days', C_TRG, 'o', ':'), ('Haircut', 'Haircut, 7 days', C_HC, 'D', ':'), ('TTR', 'TTR, 7 days', C_TTR, '*', ':')]   # real window: 7 days


C_BETA = '#111111'                                               # BETA = TRG + VR (exp_vr.py, exp_real_vr.py)


def _vr_line(ax, xs, x, V, part, key, lab, meth, W=None, **kw):
    """BETA on SynLedger (list of vr_seed files) at the attack levels xs: mean over the attack seeds with a Student-t band."""
    def f(R, d):
        lv = R[part]; k = d if W is None else (d, W)
        return np.nanmean((lv[k] if k in lv else R['clean'])[meth][key])         # the ledger without attack is stored once
    mu, hw = curve(f, xs, V)
    line_band(ax, x, mu, hw, C_BETA, label=lab, **kw)


def _vr_eth(VR, part, meth, key):
    X = sorted(set.intersection(*[set(E['levels']) for E in VR[part]])); x0 = 1 if part == 'slow' else 0
    get = lambda E, E0, x: (E['levels'][x] if x in E['levels'] else E0['levels'][0.0])[meth][key]
    X = X if x0 in X else [x0] + X
    q = np.array([boot_band(np.concatenate([np.asarray(get(E, E0, x), float) for E, E0 in zip(VR[part], VR['mimicry'])])) for x in X])
    return X, q[:, 0], q[:, 1], q[:, 2]


def boot_band(x, seed=0, B=10000):
    """mean and 95% percentile bootstrap interval over pooled incidents."""
    x = np.asarray(x, float); g = np.random.default_rng(seed)
    b = np.concatenate([x[g.integers(0, len(x), (1000, len(x)))].mean(1) for _ in range(B // 1000)])
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def _eth(Es, meth, key):
    """levels, mean, lower and upper bound of a metric over the pooled test incidents of the real-traffic runs Es."""
    X = sorted(set.intersection(*[set(E['levels']) for E in Es]))
    q = np.array([boot_band(np.concatenate([E['levels'][x]['rows'][meth][key] for E in Es])) for x in X])
    return X, q[:, 0], q[:, 1], q[:, 2]


def eth_line(ax, x, q, c, **kw):
    ax.plot(x, q[1], color=c, **kw)
    ax.fill_between(x, q[2], q[3], color=c, alpha=0.14, lw=0, zorder=1)


def _dust_x(ND):
    xd = np.array(ND, float); xd[xd == 0] = 4                    # zero dust at the left end of the log axis
    return xd


def _axes_attacks(ax, ND, DM):
    """x axes of the three attacks (columns of ax)."""
    for a in ax[:, 1]:
        a.set_xscale('log', base=2); a.set_xticks(_dust_x(ND)); a.set_xticklabels(['0'] + [str(int(v)) for v in ND[1:]])
    for a in ax[:, 2]:
        a.set_xscale('log', base=2); a.set_xticks(DM); a.set_xticklabels([str(d) for d in DM])
    for a in ax[:, 1:].ravel():
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[-1, 0].set_xlabel(r'Value fraction on the mimic branch $\zeta$')
    ax[-1, 1].set_xlabel('Dust records per route account'); ax[-1, 2].set_xlabel('Hop-delay multiplier')


def _legends_attacks(ax, lims):
    """a legend in every panel, in the empty band above its data range; the bands of a column are equally high."""
    for i in range(2):
        for j in range(3):                                       # three curves (f): one column, as high as the legend above
            legend_band(ax[i, j], *lims[i][j], ncol=2 if len(ax[i, j].get_legend_handles_labels()[1]) > 3 else 1, handlelength=1.4, columnspacing=0.6)


def fig_attacks(As, E, VS=None, VR=None):
    # Shows: Adaptive attacks, SynLedger (top) and incidents injected into real Ethereum traffic (bottom). (a, d) value-split
    #   mimicry: primary cash-out accuracy vs value fraction of the mimic branch; (b, e) scan-budget exhaustion: event recall vs
    #   dust records per route account; (c, f) slow laundering: event recall vs hop-delay multiplier.
    # Methods:
    # 1. Attacked ledgers share background and incident skeletons with the clean ledger of the same seed; detector and TRG weights are those of the clean ledger.
    # 2. Top: means over the attack seeds, shaded bands Student-t 95% confidence intervals; held-out test incidents only.
    # 3. Bottom: means over the pooled test incidents of the runs, bands 95% bootstrap intervals over incidents; the real window
    #    covers nine days, so only the 7-day analysis window is tested there.
    Z = sorted(As[0]['diversion']); ND = sorted(As[0]['dust']); DM = sorted(As[0]['slow']); xd = _dust_x(ND)
    fig, ax = plt.subplots(2, 3, figsize=(W2, 3.4), sharex='col')
    kw = lambda mk, ls: dict(marker=mk, ls=ls, ms=3.4, lw=1.15)
    for m, lab, c, mk, ls in DIV:
        zo = 5 if m == 'TRG-L guard 1.0' else 3
        mu, hw = _att(As, 'diversion', Z, m, 'final_hit')
        line_band(ax[0, 0], Z, mu, hw, c, label=lab, zorder=zo, **kw(mk, ls))
        q = _eth(E['mimicry'], m, 'final_hit')
        eth_line(ax[1, 0], q[0], q, c, label=lab, zorder=zo, **kw(mk, ls))
    for m, lab, c, mk, ls in DUST:
        mu, hw = _att(As, 'dust', ND, m, 'rec')
        line_band(ax[0, 1], xd, mu, hw, c, label=lab, **kw(mk, ls))
        q = _eth(E['dust'], m, 'rec')
        eth_line(ax[1, 1], _dust_x(q[0]), q, c, label=lab, **kw(mk, ls))
    for m, lab, c, mk, ls in SLOW:
        mu, hw = _att(As, 'slow', DM, m, 'rec')
        line_band(ax[0, 2], DM, mu, hw, c, label=lab, **kw(mk, ls))
    for m, lab, c, mk, ls in SLOW_ETH:
        q = _eth(E['slow'], m, 'rec')
        eth_line(ax[1, 2], q[0], q, c, label=lab, **kw(mk, ls))
    if VS and all(VR.values()):                                  # recall with as many records as TRG returns, like haircut taint
        k = dict(ms=3.0, lw=1.15, marker='X', zorder=6); n = 'BETA (same n)'
        _vr_line(ax[0, 0], Z, Z, VS, 'diversion', 'final_hit', 'BETA', 'BETA', ls='-', **k)
        _vr_line(ax[0, 1], ND, xd, VS, 'dust', 'rec', 'BETA', n, ls='-', **k)
        _vr_line(ax[0, 2], DM, DM, VS, 'slow', 'rec', 'BETA, 7 days', n, W=7, ls=':', **k)
        _vr_line(ax[0, 2], DM, DM, VS, 'slow', 'rec', 'BETA, 30 days', n, W=30, ls='-', **k)
        for j, (p, m, key, ls, lab) in enumerate([('mimicry', 'BETA', 'final_hit', '-', 'BETA'), ('dust', n, 'rec', '-', 'BETA'), ('slow', n, 'rec', ':', 'BETA, 7 days')]):
            q = _vr_eth(VR, p, m, key)
            eth_line(ax[1, j], _dust_x(q[0]) if p == 'dust' else q[0], q, C_BETA, label=lab, ls=ls, **k)
    _axes_attacks(ax, ND, DM)
    for j, t in enumerate(['Mimicry', 'Dust', 'Slow laundering']):
        ax[0, j].set_title(t + ', SynLedger'); ax[1, j].set_title(t + ', real Ethereum traffic')
    for a in ax[:, 0]:
        a.set_ylabel('Cash-out accuracy')
    for a in ax[:, 1:].ravel():
        a.set_ylabel('Event recall')
    for i, a in enumerate(ax.ravel()):
        a.set_yticks([0, 0.5, 1.0]); panel_letter(a, 'abcdef'[i], dx=0)
    _legends_attacks(ax, [[(-0.04, 1.04)] * 3] * 2)
    fig.tight_layout(h_pad=0.5, w_pad=0.9)
    return save(fig, 'fig_attacks', W2)


def fig_attack_cost(As, E):
    # Shows: What the attacks of fig_attacks do to attribution and cost; SynLedger (top), real Ethereum traffic (bottom).
    #   (a, d) share of incidents whose top-ranked cash-out is the mimic's but not the primary one; (b, e) records read per query
    #   under dust; (c, f) records read per query under slow laundering (log scale).
    # Methods: as in fig_attacks.  On real traffic, haircut taint is event-driven (real_lean.py) and the count holds only the
    #   records of accounts that carry taint; on SynLedger, a pass processes every record of its window.
    Z = sorted(As[0]['diversion']); ND = sorted(As[0]['dust']); DM = sorted(As[0]['slow']); xd = _dust_x(ND)
    fig, ax = plt.subplots(2, 3, figsize=(W2, 3.9), sharex='col')
    kw = lambda mk, ls: dict(marker=mk, ls=ls, ms=3.4, lw=1.15)
    for m, lab, c, mk, ls in DIV:
        zo = 5 if m == 'TRG-L guard 1.0' else 3
        mu, hw = _att(As, 'diversion', Z, m, 'diverted')
        line_band(ax[0, 0], Z, mu, hw, c, label=lab, zorder=zo, **kw(mk, ls))
        q = _eth(E['mimicry'], m, 'diverted')
        eth_line(ax[1, 0], q[0], q, c, label=lab, zorder=zo, **kw(mk, ls))
    for m, lab, c, mk, ls in DUST:
        mu, hw = _att(As, 'dust', ND, m, 'scanned')
        line_band(ax[0, 1], xd, mu, hw, c, label=lab, **kw(mk, ls))
        q = _eth(E['dust'], m, 'touched' if m == 'Haircut' else 'scanned')
        eth_line(ax[1, 1], _dust_x(q[0]), q, c, label=lab, **kw(mk, ls))
    for m, lab, c, mk, ls in SLOW:
        mu, hw = _att(As, 'slow', DM, m, 'scanned')
        line_band(ax[0, 2], DM, mu, hw, c, label=lab, **kw(mk, ls))
    for m, lab, c, mk, ls in SLOW_ETH:
        q = _eth(E['slow'], m, 'touched' if m == 'Haircut' else 'scanned')
        eth_line(ax[1, 2], q[0], q, c, label=lab, **kw(mk, ls))
    _axes_attacks(ax, ND, DM)
    for j, t in enumerate(['Mimicry', 'Dust', 'Slow laundering']):
        ax[0, j].set_title(t + ', SynLedger'); ax[1, j].set_title(t + ', real Ethereum traffic')
    big = matplotlib.ticker.FuncFormatter(lambda v, p: f'{v / 1e6:g}M' if v >= 1e6 else f'{v / 1e3:g}k' if v >= 1e3 else f'{v:g}')
    for a in ax[:, 0]:
        a.set_ylabel('Diverted to mimic'); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for a in ax[:, 1:].ravel():
        a.set_ylabel('Records read'); a.set_yscale('log')
        a.yaxis.set_major_formatter(big); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for i, a in enumerate(ax.ravel()):
        panel_letter(a, 'abcdef'[i], dx=0)
    _legends_attacks(ax, [[(-0.04, 1.05), (60, 1.1e5), (50, 1.1e5)], [(-0.04, 1.05), (150, 5e6), (250, 1.7e6)]])
    for a, top in ((ax[0, 1], 5), (ax[0, 2], 5), (ax[1, 1], 6), (ax[1, 2], 6)):
        a.set_yticks([10 ** k for k in range(2 if top == 5 else 3, top + 1)]); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.tight_layout(h_pad=0.5, w_pad=0.9)
    return save(fig, 'fig_attack_cost', W2)


# ----------------------------------------------------------------------------- RQ4 and RQ5 on real traffic
def fig_real_budget(Rb):
    # Shows: RQ4 and RQ5 on the incidents injected into real Ethereum traffic: (a) recall and cash-out accuracy of TRG vs beam width
    #   and vs scan budget; (b) recall with missing records; (c) evidence recall vs context budget; (d) evidence recall when TRG
    #   searches a faulty cache of the real ledger.
    # Methods: means over the pooled test incidents of the runs, bands 95% bootstrap intervals over incidents (exp_real_budget.py).
    pool = lambda get: boot_band(np.concatenate([np.asarray(get(R), float) for R in Rb]))
    line = lambda get, xs: (xs, *np.array([pool(lambda R: get(R, x)) for x in xs]).T)
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.1))
    kw = lambda mk, ls: dict(marker=mk, ls=ls, ms=3.2, lw=1.15)
    a = ax[0]
    for nm, xs, c, mk, ls, lab in [('beam', sorted(Rb[0]['beam']), C_TRG, 'o', '-', 'Beam $b$'),
                                   ('scanbudget', sorted(Rb[0]['scanbudget']), C_TRG2, 's', '--', 'Scan budget $d$')]:
        eth_line(a, xs, line(lambda R, x: R[nm][x]['rec'], xs), c, label=f'{lab}, recall', **kw(mk, ls))
    xs = sorted(Rb[0]['beam'])
    eth_line(a, xs, line(lambda R, x: R['beam'][x]['final_hit'], xs), C_DARK, label='Beam $b$, cash-out', **kw('D', ':'))
    a.set_xscale('log', base=2); a.set_xticks([1, 4, 16, 64]); a.set_xticklabels(['1', '4', '16', '64'])
    a.set_xlabel('Beam width or scan budget'); a.set_ylabel('Recall / cash-out acc.'); a.set_title('Search budgets')
    a = ax[1]
    xs = sorted(Rb[0]['missing'])
    for m, c, mk, ls, lab in [('TRG-L', C_TRG, 'o', '-', 'TRG'), ('Haircut', C_HC, 'D', '-', 'Haircut taint'), ('TTR', C_TTR, '*', '-', 'TTR')]:
        eth_line(a, xs, line(lambda R, x: R['missing'][x][m]['rec'], xs), c, label=lab, **kw(mk, ls))
    a.set_xlabel('Share of records missing'); a.set_ylabel('Event recall'); a.set_title('Missing records')
    a = ax[2]
    xs = [250, 500, 1000, 2000, 4000, 8000]
    for m, lab, c, mk, ls in [('greedy', 'EVR (BETA)', C_TRG, 'o', '-'), ('topk', 'Top-$k$', C_TRG2, 's', '--'),
                              ('proximity', 'Proximity', C_ALT, 'd', '-'), ('dump', 'Dump', C_DARK, 'x', '-.')]:
        eth_line(a, xs, line(lambda R, x: R['context'][m][x]['rec'], xs), c, label=lab, **kw(mk, ls))
    a.set_xscale('log'); a.set_xticks([250, 1000, 4000]); a.set_xticklabels(['250', '1k', '4k'])
    a.set_xlabel('Context budget $L$ (tokens)'); a.set_ylabel('Evidence recall'); a.set_title('Context budget')
    a = ax[3]
    xs = sorted(Rb[0]['evr'])
    for m, lab, c, mk, ls in [('snapshot', 'Snapshot', C_DARK, 'x', ':'), ('without', 'No validation', C_ALT, 'd', '-'),
                              ('discard', 'Discard chain', C_MID, 'v', '--'), ('with', 'Repair/truncate', C_TRG, 'o', '-')]:
        eth_line(a, xs, line(lambda R, x: R['evr'][x][m]['rec'], xs), c, label=lab, **kw(mk, ls))
    a.set_xticks([0, 0.1, 0.2, 0.3]); a.set_xlabel('Cache fault rate'); a.set_ylabel('Evidence recall'); a.set_title('Faulty cache')
    for i, a in enumerate(ax):
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_ylim(0, 1.04); a.set_yticks([0, 0.5, 1.0])
        if i == 2:
            legend_band(a, 0, 0.92, handlelength=1.3, columnspacing=0.5)
        else:
            a.legend(loc=['lower right', 'lower left', None, 'lower left'][i], **LEG)
        panel_letter(a, 'abcd'[i])
    fig.tight_layout(w_pad=0.6)
    return save(fig, 'fig_real_budget', W2)


# ----------------------------------------------------------------------------- robustness knobs
def fig_robust(S):
    # Shows: Robustness to generator knobs (2x4): event F1 (top) and primary cash-out accuracy (bottom) against commingling/obfuscation, decoys, low-risk mules and activity density (records per account).
    # Methods:
    # 1. For every knob value, independently generated ledgers (sweep seeds); detectors and TRG weights retrained on each.
    # 2. Lines are means over the sweep seeds on held-out test incidents; shaded bands are Student-t 95% CIs for TRG and haircut taint.
    knobs = [('omega', r'Commingling/obfuscation $\omega$'), ('n_decoys', 'Decoys per incident'),
             ('p_lowrisk', 'Low-risk mule fraction'), ('ev_per_acct', 'Records per account (density)')]
    knobs = [k for k in knobs if k[0] in S]
    meths = ['TRG-L', 'TRG-U', 'Value-guided beam', 'Risk-guided beam', 'Haircut', 'FIFO', 'TTR', 'BFS']
    fig, ax = plt.subplots(2, len(knobs), figsize=(W2, 4.1), sharex='col', sharey='row', squeeze=False)
    for j, (k, lab) in enumerate(knobs):
        xs = sorted(S[k])
        for m in meths:
            st = STY[m]
            for i, key in enumerate(['f1', 'final_hit']):
                out = [mci([S[k][x][s]['m'][m][key] for s in S[k][x]]) for x in xs]
                mu = np.array([o[0] for o in out]); hw = np.array([o[1] for o in out])
                line_band(ax[i, j], xs, mu, hw, st['c'], band=m in ('TRG-L', 'Haircut'), alpha=0.16, marker=st['m'], ls=st['ls'],
                          ms=3.2, lw=1.0 if m != 'TRG-L' else 1.6, label=SHORT.get(m, st['lab']), zorder=5 if m == 'TRG-L' else 3)
        ax[1, j].set_xlabel(lab)
    ax[0, 0].set_ylabel('Event F1'); ax[1, 0].set_ylabel('Cash-out accuracy')
    for i, a in enumerate(ax.ravel()):
        legend_band(a, 0 if i < len(knobs) else -0.03, 0.92 if i < len(knobs) else 1.05); panel_letter(a, 'abcdefgh'[i], dx=0)
    for a in ax[:, 0]:
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8] + ([] if a is ax[0, 0] else [1.0]))
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    return save(fig, 'fig_robust', W2)


# ----------------------------------------------------------------------------- budgets, weights, ablation
def fig_budget(Rs):
    # Shows: Search budgets and components: (a) quality vs beam width; (b) quality vs scan budget d; (c) quality vs hop limit; (d) event F1 and primary cash-out accuracy when one score component is removed, learned vs uniform weights.
    # Methods:
    # 1. TRG with weights learned per seed, held-out test incidents of the evaluation seeds; lines are means, bands 95% CIs over seeds.
    # 2. (d) a component's weight set to zero and the others renormalised; bars are means, whiskers 95% CIs over seeds; diamonds: cash-out accuracy with learned weights.
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.95))
    for a, key, xs, lab, ticks in [(ax[0], 'beam', [1, 2, 4, 8, 16, 32, 64, 128], 'Beam width $b$', [1, 4, 16, 64]),
                                   (ax[1], 'scanbudget', [4, 8, 16, 32, 64, 128], 'Scan budget $d$', [4, 16, 64]),
                                   (ax[2], 'depth', [3, 4, 6, 8, 10, 12], 'Hop limit $H$', [3, 6, 9, 12])]:
        for k_, c, mk, nm in [('rec', '#6BAED6', 's', 'Recall'), ('f1', C_TRG, 'o', 'F1'), ('final_hit', C_HC, 'D', 'Cash-out acc.')]:
            mu, hw = curve(lambda R, x: R[key][x][k_], xs, Rs)
            line_band(a, xs, mu, hw, c, marker=mk, ms=3, lw=1.1, label=nm)
        if key != 'depth':
            a.set_xscale('log', base=2)
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks(ticks); a.set_xticklabels([str(x) for x in ticks])
        a.set_xlabel(lab); a.set_ylim(0, 1.04)
    ax[0].set_ylabel('Score')
    for a in ax[:3]:
        a.legend(loc='lower right', **LEG)
    ax[0].set_title('Beam width'); ax[1].set_title('Scan budget'); ax[2].set_title('Hop limit')
    ab = ['none', 'I', 'T', 'B', 'R', 'C']
    v = [mci([R['ablation'][f'learned-{c}']['f1'] for R in Rs]) for c in ab]
    vu = [mci([R['ablation'][f'uniform-{c}']['f1'] for R in Rs]) for c in ab]
    vh = [mci([R['ablation'][f'learned-{c}']['final_hit'] for R in Rs]) for c in ab]
    xx = np.arange(len(ab))
    ekw = dict(lw=0.7, capsize=1.2, capthick=0.6, ecolor='#303030')
    ax[3].bar(xx - 0.2, [x[0] for x in v], 0.38, yerr=[x[1] for x in v], color=C_TRG, label='F1, learned', error_kw=ekw)
    ax[3].bar(xx + 0.2, [x[0] for x in vu], 0.38, yerr=[x[1] for x in vu], color='#9ECAE1', edgecolor=C_TRG2, linewidth=0.5,
              label='F1, uniform', error_kw=ekw)
    ax[3].errorbar(xx - 0.2, [x[0] for x in vh], yerr=[x[1] for x in vh], fmt='D', color=C_HC, ms=3, lw=0.8, capsize=1.2,
                   label='Cash-out', zorder=4)
    ax[3].set_xticks(xx); ax[3].set_xticklabels(['all'] + [f'$-{c}$' for c in ab[1:]])
    ax[3].set_ylabel('Score'); ax[3].set_title('Remove one component'); ax[3].set_yticks([0, 0.5, 1.0])
    legend_band(ax[3], 0, 1.05, handlelength=1.0)
    for i, a in enumerate(ax):
        panel_letter(a, 'abcd'[i], dx=-0.26)
    fig.tight_layout(w_pad=0.5)
    return save(fig, 'fig_budget', W2)


# ----------------------------------------------------------------------------- context and EVR
def fig_context(Rs):
    # Shows: Evidence context (RQ5): (a) evidence recall vs token budget per context builder; (b) contradicted share of the context vs cache fault rate; (c) evidence recall at 2,000 tokens and (d) share of incidents whose primary cash-out record is in the context, under the same faults.
    # Methods:
    # 1. Held-out test incidents of the evaluation seeds; lines are means, bands 95% CIs over seeds.
    # 2. (a) budgeted coverage over TRG chains vs top-k chains, random chains, a 3-hop neighbourhood dump and a temporal-proximity retriever.
    # 3. (b-d) TRG searches an indexer cache in which a fraction of records is faulty (orphaned block, amount, status, endpoint); the chains are used as served (no validation), discarded if they contain a fault, or repaired/truncated against the snapshot; the snapshot line searches the canonical ledger.
    B = [250, 500, 1000, 2000, 4000, 8000]
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.15))
    for m, lab, c, mk, ls in [('greedy', 'EVR (BETA)', C_TRG, 'o', '-'), ('topk', 'Top-$k$', C_TRG2, 's', '--'),
                              ('random', 'Random', C_GRAY, 'v', ':'), ('proximity', 'Proximity', C_TTR, '*', '-'),
                              ('dump', 'Dump', C_HC, 'D', '-')]:
        mu, hw = curve(lambda R, b: R['context'][m][b]['rec'], B, Rs)
        line_band(ax[0], B, mu, hw, c, marker=mk, ls=ls, ms=3.0, lw=1.1, label=lab)
    ft = ms([R['full_tokens'] for R in Rs])[0]
    ax[0].plot([ft, ft], [0.6, 1.03], color='#6B6B6B', lw=0.9, ls=':')       # ends above the legend
    ax[0].set_xscale('log'); ax[0].set_xlabel('Context budget $L$ (tokens)'); ax[0].set_ylabel('Evidence recall')
    ax[0].set_title('Token budget'); ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[0].set_ylim(0, 1.04); ax[0].legend(loc='lower right', **LEG)
    ax[0].set_xticks([250, 1000, 4000]); ax[0].set_xticklabels(['250', '1k', '4k'])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    CR = sorted(Rs[0]['evr'])
    modes = [('snapshot', 'Snapshot', '#6B6B6B', 'x', ':'), ('without', 'No validation', C_HC, 'D', '-'),
             ('discard', 'Discard chain', C_GRAY, 'v', '--'), ('with', 'Repair/truncate', C_TRG, 'o', '-')]
    for m, lab, c, mk, ls in modes:
        for a, key in [(ax[1], 'contra'), (ax[2], 'rec'), (ax[3], 'prim')]:
            if key == 'contra' and m == 'snapshot':
                continue
            mu, hw = curve(lambda R, x: R['evr'][x][m][key], CR, Rs)
            line_band(a, CR, mu, hw, c, marker=mk, ls=ls, ms=3.0, lw=1.1, label=lab, zorder=5 if m == 'with' else 3)
    for a in ax[1:]:
        a.set_xlabel('Cache fault rate'); a.set_xticks([0, 0.1, 0.2, 0.3])
    ax[1].set_ylabel('Contradicted fraction'); ax[1].set_title('Contamination')
    ax[2].set_ylabel('Evidence recall ($L$=2k)'); ax[2].set_title('Evidence kept')
    ax[3].set_ylabel('Cash-out in context'); ax[3].set_title('Cash-out kept')
    for a, loc in zip(ax[1:], ['upper left', 'lower left', 'lower left']):
        a.legend(loc=loc, **LEG)
    ax[1].set_ylim(-0.01, None); ax[2].set_ylim(0, 1.04); ax[3].set_ylim(0, 1.04)
    for i, a in enumerate(ax):
        panel_letter(a, 'abcd'[i], dx=-0.26)
    fig.tight_layout(w_pad=0.45)
    return save(fig, 'fig_context', W2)


# ----------------------------------------------------------------------------- verification and release
def fig_verify(Rs, Rel):
    # Shows: Verification (RQ6): (a) precision of released claims vs injected fault rate per verifier; (b) reliability of calibrated confidence on fallible-source claims; (c) realized error of released fallible claims over random calibration splits, guaranteed vs naive threshold.
    # Methods:
    # 1. (a) claims of the scripted generator on validated EVR contexts of the held-out test incidents, faults injected at rate p_h; means and 95% CIs over seeds.
    # 2. (b) confidence = Platt scaling + isotonic regression fitted on a separate calibration ledger; test claims pooled over seeds; 10 bins.
    # 3. (c) each split: half of the calibration incidents fits the confidence model, half selects the threshold (eps = 0.05, delta = 0.1).
    PH = [0, .05, .1, .2, .3]
    fig, ax = plt.subplots(1, 3, figsize=(W2 - 0.18, 2.05))
    for nm, lab, c, mk in [('none', 'No verification', C_GRAY, 'v'), ('reference', 'Record-ID existence', C_HC, 'D'),
                           ('predicate', 'BETA predicates', C_TRG, 'o')]:
        mu, hw = curve(lambda R, p: R['verify'][f'{p}|evr|{nm}']['prec'], PH, Rs)
        line_band(ax[0], PH, mu, hw, c, marker=mk, ms=3.2, lw=1.1, label=lab)
    ax[0].set_xlabel('Injected fault rate $p_h$'); ax[0].set_ylabel('Released precision'); ax[0].set_title('Only predicates hold precision')
    ax[0].legend(loc='lower left', **{**LEG, 'fontsize': 6.8}); ax[0].set_ylim(0.6, 1.02)
    for k, lab, c, mk in [('raw_fallible', 'Tier score', C_GRAY, 'v'), ('platt_fallible', 'Platt', C_TRG2, 's'),
                          ('isotonic_fallible', '+ isotonic', C_TRG, 'o')]:
        rel = [r for r in Rel['calib'][k]['rel'] if r[2] >= 10]
        if rel:
            ax[1].plot([r[0] for r in rel], [r[1] for r in rel], color=c, marker=mk, ms=3.2, lw=1.1,
                       label=f"{lab}, ECE {Rel['calib'][k]['ece']:.3f}")
    ax[1].plot([0, 1], [0, 1], color='#6B6B6B', lw=0.8, ls=':')
    ax[1].set_xlabel('Predicted confidence'); ax[1].set_ylabel('Observed accuracy'); ax[1].set_title('Calibrated fallible claims')
    legend_band(ax[1], -0.03, 1.04, ncol=1, fontsize=6.8); ax[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    tr = Rel['validity'][1.0]
    eg = np.array([t['err'] for t in tr if t['n_rel'] > 0]); en = np.array([t['err_naive'] for t in tr if t['n_rel_naive'] > 0])
    hi = float(np.max(np.r_[eg, en, 0.06]))
    bins = np.arange(0, hi + 0.005 + 1e-9, 0.005)
    ax[2].hist([eg, en], bins=bins, color=[C_TRG, C_HC], label=['Guaranteed (BETA)', 'Naive'],
               rwidth=0.92, edgecolor='white', linewidth=0.3)          # side by side per bin, no overlap
    top = ax[2].get_ylim()[1]
    ax[2].plot([0.05, 0.05], [0, top], color='black', lw=0.9, ls='--', label=r'Target $\varepsilon$')
    ax[2].set_xlabel('Realized error of released fallible claims'); ax[2].set_ylabel('Calibration splits')
    ax[2].set_title(f'Error over {len(tr)} calibration splits')
    ax[2].set_xlim(0, hi + 0.01)
    h, l = ax[2].get_legend_handles_labels(); o = [l.index(x) for x in ('Guaranteed (BETA)', 'Naive', r'Target $\varepsilon$')]
    legend_band(ax[2], 0, top, [h[i] for i in o], [l[i] for i in o], fontsize=6.8, handlelength=1.3); ax[2].set_yticks([0, 50, 100, 150, 200, 250])
    for i, a in enumerate(ax):
        panel_letter(a, 'abc'[i])
    fig.tight_layout(w_pad=0.8)
    return save(fig, 'fig_verify', W2)


# ----------------------------------------------------------------------------- scalability
def fig_scale(Sc):
    # Shows: Scalability: median per-query latency against ledger records (log-log); TRG stays flat while taint propagation grows with the records in the window.
    # Methods:
    # 1. One ledger per size (5k to 160k base accounts), generator seed 3; 40 queries each, one CPU core.
    # 2. Median latency per query; EVR + verification includes repair, context selection, scripted claims and predicate checks.
    Ns = sorted(Sc); M = np.array([Sc[n]['M'] for n in Ns])
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for k, lab, c, mk, ls in [('trg', 'TRG, material-first', C_TRG, 'o', '-'), ('trg_chrono', 'TRG, execution-order', C_TRG2, 'v', ':'),
                              ('ttr', 'TTR', C_TTR, '*', '-'), ('haircut', 'Haircut taint', C_HC, 'D', '-'),
                              ('fifo', 'FIFO taint', '#8C510A', 'P', '-'), ('evr', 'EVR + verification', C_VAL, 's', '--')]:
        ax.plot(M, [Sc[n][k][0] for n in Ns], color=c, marker=mk, ls=ls, ms=3.2, lw=1.1, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Ledger records $|E|$'); ax.set_ylabel('Median latency per query (ms)')
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1e6:.0f}M' if v >= 1e6 else f'{v/1e3:.0f}k'))
    lo = min(min(Sc[n][k][0] for n in Ns) for k in ['trg', 'trg_chrono', 'ttr', 'evr'])
    hi = max(Sc[n]['fifo'][0] for n in Ns)
    ax.set_ylim(min(0.2, lo / 2), max(5000, hi * 8))
    ax.legend(fontsize=7, loc='upper left', handlelength=1.6, labelspacing=0.15, ncol=2, columnspacing=0.8, borderaxespad=0.1)
    ax.set_title('Taint cost grows; TRG and TTR stay flat')
    fig.tight_layout()
    return save(fig, 'fig_scale', W1)


# ----------------------------------------------------------------------------- SynLedger results at a glance (main paper)
OVW_METHODS = ['TRG-L', 'TRG-U', 'Value-guided beam', 'Embedding-guided beam', 'Risk-guided beam', 'TTR', 'APPR', 'Haircut',
               'FIFO', 'Poison', 'BFS', 'Random walk']
C_ALT, C_DARK, C_MID = '#B2182B', '#252525', '#9E9E9E'     # alternatives in panels with their own legend (d-g)


def fig_overview(Rs, S, Rel, Sc, eps=0.05, delta=0.1):
    # Shows: The SynLedger experiments at a glance: (a) RQ1 ensemble risk by account role; (b) RQ2 event F1 and primary cash-out
    #   accuracy of every method; (c) RQ4 cash-out accuracy against obfuscation intensity; (d) RQ4 F1 and cash-out accuracy with
    #   one score component removed; (e) RQ5 evidence recall against the context budget; (f) RQ5 evidence recall when TRG searches
    #   a faulty indexer cache; (g) RQ6 share of calibration splits whose released fallible claims meet the error target, and
    #   share in which nothing is released, against the calibration corpus; (h) latency against ledger size.
    # Methods:
    # 1. Condensed from Figs. S2-S9 and S12 of the supplementary material and drawn from the same result files.
    # 2. (a) ensemble risk of test nodes, box plots without outliers, pooled over the evaluation seeds; (b, d-f) means and
    #    Student-t 95% CIs over the evaluation seeds; (c) means over the sweep seeds, bands are 95% CIs for TRG and haircut.
    # 3. (g) per corpus fraction, random splits of the calibration incidents (half fits the confidence model, half selects
    #    the threshold; eps = 0.05, delta = 0.1); (h) one ledger per size, median latency over the queries.
    # Every panel has its own legend, inside the panel.
    fam = {'axes.labelsize': 7.5, 'axes.titlesize': 7.5, 'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8}
    with plt.rc_context(fam):
        fig, axs = plt.subplots(2, 4, figsize=(W2, 3.6), gridspec_kw=dict(width_ratios=[0.95, 0.95, 1.1, 1.0]))
        narrow = dict(handlelength=1.2, columnspacing=0.45, handletextpad=0.3)
        ax = axs.ravel()

        # (a) RQ1: detector risk by account role (horizontal boxes, first role on top)
        a = ax[0]
        roles = [('benign', 'Benign'), ('lowrisk_mule', 'Low-risk\nmule'), ('attacker', 'Attacker'), ('sybil', 'Decoy\nsybil')]
        data = [np.concatenate([R['risk_samples'][k] for R in Rs]) for k, _ in roles]
        pos = np.arange(len(roles), 0, -1)
        bp = a.boxplot(data, positions=pos, orientation='horizontal', widths=.55, patch_artist=True, showfliers=False,
                       medianprops=dict(color='black', lw=1.0), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
        for b, c in zip(bp['boxes'], ['#C6DBEF', '#C6DBEF', '#FDD0A2', '#FDD0A2']):
            b.set_facecolor(c); b.set_edgecolor('#404040'); b.set_linewidth(0.8)
        a.set_yticks(pos); a.set_yticklabels([r for _, r in roles], fontsize=6.5, linespacing=0.95)
        a.set_xlim(-0.03, 1.03); a.set_xticks([0, 0.5, 1.0]); a.tick_params(axis='y', length=0)
        a.set_xlabel('Ensemble risk $r_v$'); a.set_title('RQ1: mules look benign')

        # (b) RQ2: evidence quality and attribution, every method (one row each, the legend in a row of its own on top)
        a = ax[1]
        meths = [m for m in OVW_METHODS if m in Rs[0]['paths']]; y = np.arange(len(meths))[::-1]
        for yy in y[::2]:
            a.axhspan(yy - 0.5, yy + 0.5, color='#F2F2F2', zorder=0, lw=0, gid='bg')
        for key, mk, c, off, lab in [('f1', 'o', C_TRG, 0.16, 'F1'), ('final_hit', 'D', C_HC, -0.16, 'Cash-out acc.')]:
            st = [mci([R['paths'][m][key] for R in Rs]) for m in meths]
            a.errorbar([s[0] for s in st], y + off, xerr=[s[1] for s in st], fmt=mk, color=c, ms=2.7, lw=0.7, capsize=0, label=lab, zorder=3)
        ylab = {'Embedding-guided beam': 'Embed. beam', 'BFS': 'Chron. BFS', 'TTR': 'TTR'}
        a.set_yticks(y); a.set_yticklabels([ylab.get(m, STY[m]['lab']) for m in meths], fontsize=6.0); a.tick_params(axis='y', length=0, pad=2)
        a.set_ylim(-0.6, len(meths) + 0.85); a.set_xlim(-0.03, 1.05); a.set_xticks([0, 0.5, 1.0])
        a.legend(*a.get_legend_handles_labels(), loc='upper center', ncol=2, **{**LEG, 'handlelength': 1.0, 'columnspacing': 0.7})
        a.set_xlabel('Score'); a.set_title('RQ2: all methods')

        # (c) RQ4: cash-out accuracy under commingling and timing obfuscation
        a = ax[2]
        k = 'omega'; xs = sorted(S[k])
        for m in ['TRG-L', 'TRG-U', 'Value-guided beam', 'Risk-guided beam', 'Haircut', 'FIFO', 'TTR', 'BFS']:
            st = STY[m]
            out = [mci([S[k][x][s]['m'][m]['final_hit'] for s in S[k][x]]) for x in xs]
            line_band(a, xs, np.array([o[0] for o in out]), np.array([o[1] for o in out]), st['c'], band=m in ('TRG-L', 'Haircut'),
                      alpha=0.16, marker=st['m'], ls=st['ls'], ms=3.0, lw=1.6 if m == 'TRG-L' else 1.0, label=SHORT.get(m, st['lab']),
                      zorder=5 if m == 'TRG-L' else 3)
        legend_band(a, -0.03, 1.04, **narrow); a.set_yticks([0, 0.5, 1.0]); a.set_xticks([0, 0.5, 1.0])
        a.set_xlabel(r'Obfuscation intensity $\omega$'); a.set_ylabel('Cash-out acc.'); a.set_title('RQ4: obfuscation')

        # (d) RQ4: remove one score component
        a = ax[3]
        ab = ['none', 'I', 'T', 'B', 'R', 'C']
        v = [mci([R['ablation'][f'learned-{c}']['f1'] for R in Rs]) for c in ab]
        vu = [mci([R['ablation'][f'uniform-{c}']['f1'] for R in Rs]) for c in ab]
        vh = [mci([R['ablation'][f'learned-{c}']['final_hit'] for R in Rs]) for c in ab]
        xx = np.arange(len(ab))
        ekw = dict(lw=0.7, capsize=1.2, capthick=0.6, ecolor='#303030')
        a.bar(xx - 0.2, [x[0] for x in v], 0.38, yerr=[x[1] for x in v], color=C_TRG, label='F1, learned', error_kw=ekw)
        a.bar(xx + 0.2, [x[0] for x in vu], 0.38, yerr=[x[1] for x in vu], color='#9ECAE1', edgecolor=C_TRG2, linewidth=0.5,
              label='F1, uniform', error_kw=ekw)
        a.errorbar(xx - 0.2, [x[0] for x in vh], yerr=[x[1] for x in vh], fmt='D', color=C_DARK, ms=2.8, lw=0.8, capsize=1.2,
                   label='Cash-out', zorder=4)
        a.set_xticks(xx); a.set_xticklabels(['all'] + [f'$-{c}$' for c in ab[1:]]); a.set_yticks([0, 0.5, 1.0])
        legend_band(a, 0, 1.05, **{**narrow, 'handlelength': 0.8})
        a.set_xlabel('Score component removed'); a.set_ylabel('Score'); a.set_title('RQ4: components')

        # (e) RQ5: evidence recall against the context budget
        a = ax[4]
        Bs = [250, 500, 1000, 2000, 4000, 8000]
        for mm, lab, c, mk, ls in [('greedy', 'EVR (BETA)', C_TRG, 'o', '-'), ('topk', 'Top-$k$', C_TRG2, 's', '--'),
                                   ('proximity', 'Proximity', C_ALT, 'd', '-'), ('dump', 'Dump', C_DARK, 'x', '-.')]:
            mu, hw = curve(lambda R, b: R['context'][mm][b]['rec'], Bs, Rs)
            line_band(a, Bs, mu, hw, c, marker=mk, ls=ls, ms=3.0, lw=1.4 if mm == 'greedy' else 1.0, label=lab,
                      zorder=5 if mm == 'greedy' else 3)
        a.set_xscale('log'); a.set_xticks([250, 1000, 4000]); a.set_xticklabels(['250', '1k', '4k'])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_ylim(0, 1.04); a.set_yticks([0, 0.5, 1.0])
        a.set_xlabel('Context budget $L$ (tokens)'); a.set_ylabel('Evidence recall'); a.set_title('RQ5: context budget')
        a.legend(loc='lower right', **LEG)

        # (f) RQ5: evidence kept when TRG searches a faulty indexer cache
        a = ax[5]
        CR = sorted(Rs[0]['evr'])
        for mm, lab, c, mk, ls in [('snapshot', 'Snapshot', C_DARK, 'x', ':'), ('without', 'No validation', C_ALT, 'd', '-'),
                                   ('discard', 'Discard chain', C_MID, 'v', '--'), ('with', 'Repair/truncate', C_TRG, 'o', '-')]:
            mu, hw = curve(lambda R, x: R['evr'][x][mm]['rec'], CR, Rs)
            line_band(a, CR, mu, hw, c, marker=mk, ls=ls, ms=3.0, lw=1.4 if mm == 'with' else 1.0, label=lab,
                      zorder=5 if mm == 'with' else 3)
        a.set_xticks([0, 0.1, 0.2, 0.3]); a.set_ylim(0, 1.04); a.set_yticks([0, 0.5, 1.0])
        a.set_xlabel('Cache fault rate'); a.set_ylabel('Evidence recall'); a.set_title('RQ5: faulty cache')
        a.legend(loc='lower left', **LEG)

        # (g) RQ6: guaranteed release over random calibration splits
        a = ax[6]
        fr = sorted(Rel['validity']); xx = np.arange(len(fr))
        ok = [np.mean([t['err'] <= eps for t in Rel['validity'][f]]) for f in fr]
        okn = [np.mean([t['err_naive'] <= eps for t in Rel['validity'][f]]) for f in fr]
        none = [np.mean([t['thr'] is None for t in Rel['validity'][f]]) for f in fr]
        a.plot(xx, ok, color=C_TRG, marker='o', ms=3.2, lw=1.4, label=r'BETA, error $\leq\varepsilon$', zorder=5)
        a.plot(xx, okn, color=C_ALT, marker='d', ms=3.2, lw=1.0, label=r'Naive, error $\leq\varepsilon$', zorder=4)
        a.axhline(1 - delta, color='#6B6B6B', lw=0.8, ls='--', label=r'Target $1-\delta_r$', zorder=1)
        a.bar(xx, none, 0.42, color='#DEEBF7', edgecolor=C_TRG2, linewidth=0.5, label='None released', zorder=2)
        a.set_xticks(xx); a.set_xticklabels([{0.25: '1/4', 0.5: '1/2', 1.0: 'all'}.get(f, f'{f:g}') for f in fr])
        a.set_xlim(-0.45, len(fr) - 0.55); a.set_ylim(0, 1.05); a.set_yticks([0, 0.5, 1.0])
        a.set_xlabel('Calibration corpus used'); a.set_ylabel('Share of splits'); a.set_title('RQ6: guaranteed release')
        a.legend(loc='lower right', bbox_to_anchor=(1.0, 0.2), **LEG)

        # (h) scalability: per-query latency against ledger size
        a = ax[7]
        Ns = sorted(Sc); M = np.array([Sc[n]['M'] for n in Ns])
        for kk, m in [('haircut', 'Haircut'), ('fifo', 'FIFO'), ('trg', 'TRG-L'), ('ttr', 'TTR')]:
            st = STY[m]
            a.plot(M, [Sc[n][kk][0] for n in Ns], color=st['c'], marker=st['m'], ls=st['ls'], ms=3.0, label=SHORT.get(m, st['lab']),
                   lw=1.6 if m == 'TRG-L' else 1.0, zorder=5 if m == 'TRG-L' else 3)
        a.set_xscale('log'); a.set_yscale('log')
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1e6:.0f}M' if v >= 1e6 else f'{v/1e3:.0f}k'))
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        legend_band(a, 0.1, 400, **{**narrow, 'handlelength': 1.0}); a.set_yticks([0.1, 1, 10, 100]); a.set_yticklabels(['0.1', '1', '10', '100'])
        a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_xlabel('Ledger records $|E|$'); a.set_ylabel('Latency (ms)'); a.set_title('Scalability')

        for i, a_ in enumerate(ax):
            panel_letter(a_, 'abcdefgh'[i], dx=-0.3)
        fig.tight_layout(h_pad=0.6, w_pad=0.5)
        return save(fig, 'fig_overview', W2)


# ------------------------------------------------------------------------------------------------- real data (RQ7)
def fig_ronin(RO, min_eth=50.0):
    """The Ronin reference trail, aggregated per address pair (pairs carrying less than min_eth in total are left
    out), with the pairs of which TRG returns at least one record: default budget (dark) and b=256, k=50 (light)."""
    import collections
    from matplotlib.patches import FancyArrowPatch
    tr = RO['trail']
    pairs = collections.OrderedDict()
    for x in tr:
        a = pairs.setdefault((x['src'], x['dst']), dict(n=0, eth=0.0, hop=x['hop'], eids=set(), name=x['dst_name'],
                                                        kind=x['dst_kind'], t=[]))
        a['n'] += 1; a['eth'] += x['eth']; a['eids'].add(x['eid']); a['t'].append(x['utc'])
    pairs = {k: v for k, v in pairs.items() if v['eth'] >= min_eth}
    seed = RO['seed']; ex = seed['dst']
    default = set(RO['methods']['TRG-L']['edges'])
    wide_key = 'TRG-L (wide)' if 'TRG-L (wide)' in RO['methods'] else None
    wide = set(RO['methods'][wide_key]['edges']) if wide_key else set()
    # columns: first hop at which an address receives stolen funds
    col = {ex: 0}
    for (s, d), a in sorted(pairs.items(), key=lambda kv: kv[1]['hop']):
        col.setdefault(d, a['hop'])
    names = {x['dst']: x['dst_name'] for x in tr}
    # vertical order: follow the parents, keep pairs that end at the same wallet adjacent
    children = collections.defaultdict(list)
    for (s, d), a in pairs.items():
        children[s].append((min(x for x in a['t']), d))
    order = {0: [ex]}
    for c in range(1, max(col.values()) + 1):
        seen = []
        for p in order.get(c - 1, []) + [v for v in col if col[v] == c and v not in order.get(c - 1, [])]:
            for _, d in sorted(children.get(p, [])):
                if col[d] == c and d not in seen:
                    seen.append(d)
        order[c] = seen
    # reorder hop 1 so that routes into the same exchange wallet are adjacent
    def sink(v, depth=0):
        for (s, d), a in pairs.items():
            if s == v and depth < 4:
                if a['kind'] != 0:
                    return a['name']
                r = sink(d, depth + 1)
                if r:
                    return r
        return 'zz'
    order[1] = sorted(order[1], key=lambda v: (sink(v), order[1].index(v)))
    order[2] = sorted(order[2], key=lambda v: (min([order[1].index(s) for (s, d) in pairs if d == v and s in order[1]] or [99]),
                                                 order[2].index(v)))
    last = max(order)
    order[last] = sorted(order[last], key=lambda v: (min([order[last - 1].index(s) for (s, d) in pairs
                                                          if d == v and s in order[last - 1]] or [99]), order[last].index(v)))
    pos = {}
    for c, vs in order.items():
        n = len(vs)
        for i, v in enumerate(vs):
            pos[v] = (c, (n - 1) / 2 - i)
    ys = [p[1] for p in pos.values()]; ytop = max(ys) + 0.75
    fig, ax = plt.subplots(figsize=(W1, 2.42)); fig.subplots_adjust(0, 0, 1, 1)
    ax.set_axis_off(); ax.set_xlim(-0.36, last + 0.98); ax.set_ylim(min(ys) - 0.75, ytop + 0.72)
    maxeth = max(a['eth'] for a in pairs.values())

    def lab(v):
        if v == ex:
            return 'Exploiter\n' + v[:6] + '…'
        nm = names.get(v, '')
        if nm:
            return nm.replace('Exchange ', '')
        return v[:6] + '…'
    # boxes first; the arrows then start and end at their borders
    box = {}; r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    for v, (x, y) in pos.items():
        isx = col[v] == last and names.get(v)
        tx = ax.text(x, y, lab(v), fontsize=6.4, ha='center', va='center', zorder=5, gid='on',
                     fontweight='bold' if isx else 'normal',
                     bbox=dict(boxstyle='round,pad=0.18', fc='#F7F7F7' if not isx else '#FFF3E0', ec='#9E9E9E', lw=0.4))
        tx.draw(r); box[v] = tx.get_bbox_patch().get_window_extent(r).transformed(inv)
        if col[v] == last:
            got = sum(a['eth'] for (s, d), a in pairs.items() if d == v)
            ax.text(x + 0.33, y, f'{got:,.0f} ETH', fontsize=6.3, ha='left', va='center', color='#404040')
    unit = ax.transData.transform((1, 1)) - ax.transData.transform((0, 0)); pt = 72 / fig.dpi * unit       # points per data unit
    # several arrows at one box: spread over its height
    dy = {}
    for k, side in ((0, 1), (1, 0)):
        for v in pos:
            es = sorted((e for e in pairs if e[k] == v and pos[e[0]][0] != pos[e[1]][0]), key=lambda e: -pos[e[side]][1])
            for e, o in zip(es, np.linspace(0.3, -0.3, len(es)) if len(es) > 1 else [0]):
                dy[e, k] = o * box[v].height
    used = set()
    for (s, d), a in pairs.items():
        x0, y0 = pos[s]; x1, y1 = pos[d]
        hit = a['eids'] & default; hitw = a['eids'] & wide
        c = C_TRG if hit else (C_TRG3 if hitw else '#C8C8C8')
        used.add(c)
        lw = 0.6 + 2.4 * a['eth'] / maxeth
        if x0 == x1:                                         # within a column: vertical arrow between the boxes
            p0, p1 = ((x0, box[s].y1), (x1, box[d].y0)) if y1 > y0 else ((x0, box[s].y0), (x1, box[d].y1))
        else:
            p0, p1 = (box[s].x1, y0 + dy[(s, d), 0]), (box[d].x0 - 0.015, y1 + dy[(s, d), 1])
        arr = FancyArrowPatch(p0, p1, arrowstyle='-|>,head_length=0.32,head_width=0.2', mutation_scale=7 + 1.2 * lw, lw=lw, color=c,
                              zorder=1 if c == '#C8C8C8' else 2, shrinkA=0, shrinkB=0, joinstyle='miter')
        ax.add_patch(arr)
        if a['n'] >= 5:                                      # number of transfers: beside the arrow, not on it
            q = np.array([(p1[0] - p0[0]) * pt[0], (p1[1] - p0[1]) * pt[1]]); q /= np.hypot(*q); nrm = np.array([-q[1], q[0]])
            off = nrm * (3.6 * abs(nrm[1]) + 5.4 * abs(nrm[0]) + lw / 2 + 0.8) / pt
            ax.text(0.57 * p0[0] + 0.43 * p1[0] + off[0], 0.57 * p0[1] + 0.43 * p1[1] + off[1], f"{a['n']}×", fontsize=6.2, ha='center', va='center_baseline',
                    color='#404040', zorder=4)
    import datetime as _dt
    d0 = _dt.datetime.strptime(seed['utc'], '%Y-%m-%d %H:%M')
    def span(h):
        ts = sorted(_dt.datetime.strptime(t, '%Y-%m-%d %H:%M') for a in pairs.values() if a['hop'] == h for t in a['t'])
        f = lambda t: f'{t.day} {t.strftime("%b")}'
        return f(ts[0]) if f(ts[0]) == f(ts[-1]) else f'{ts[0].day}–{f(ts[-1])}'
    for c, t in [(0, f"theft, {d0.day} {d0.strftime('%b')}\n{seed['eth']:,.0f} ETH")] + \
                [(h, f'hop {h}\n{span(h)}') for h in range(1, last + 1)]:
        ax.text(c, ytop, t, fontsize=6.4, ha='center', va='bottom', color='#404040')
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], color=c, lw=2, label=lb) for c, lb in
          [(C_TRG, 'returned by TRG'), (C_TRG3, 'added with $b{=}256$, $k{=}50$'), ('#C8C8C8', 'not returned')]
          if c in used]
    ax.legend(handles=hs, loc='lower left', **{**LEG, 'fontsize': 6.4, 'borderaxespad': 0})                         # below the first hop
    return save(fig, 'fig_ronin', W1)

"""Draw every evaluation figure of the paper from results/*.pkl into $BETA_FIG (default ../paper/figures; vector PDF).
Usage:  python make_figures.py   (reads $BETA_OUT, default ../results; writes $BETA_FIG, default ../paper/figures)
Outside Claude Science this uses the plain matplotlib settings below; inside it, the figure-style helpers
(apply_figure_style, panel_letter, check_figure) may be loaded first and are then used instead."""
import os, pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if 'apply_figure_style' not in globals():
    def apply_figure_style(sizes=(8, 7.5, 7), **kw):
        base, mid, small = sizes              # one sans-serif font in every figure, also for the variables
        plt.rcParams.update({'font.family': 'sans-serif',
                             'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
                             'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic',
                             'mathtext.bf': 'sans:bold', 'mathtext.fallback': 'stixsans',
                             'font.size': base, 'axes.labelsize': base, 'axes.titlesize': base, 'legend.fontsize': mid,
                             'xtick.labelsize': small, 'ytick.labelsize': small, 'axes.spines.top': False,
                             'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left',
                             'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400,
                             'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})

    def panel_letter(ax, letter, dx=-0.18, dy=1.02, **kw):
        """'(a) Title' for a panel with a title, otherwise '(a)' at (dx, dy) in axis units."""
        if ax.get_title(loc='left'):
            ax.set_title(rf'$\mathbf{{({letter})}}$ ' + ax.get_title(loc='left'), loc='left')
        else:
            ax.text(dx, dy, f'({letter})', transform=ax.transAxes, fontweight='bold', va='bottom', ha='left',
                    fontsize=plt.rcParams['font.size'])

    def check_figure(fig, path, **kw):
        """Print every legend or text that touches a curve, a marker, a bar, a box or another text, and every legend that
        leaves its panel.  Shapes with the gid 'bg' (row shading) and texts with the gid 'on' (labels in boxes) are skipped."""
        import numpy as np
        fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi / 72; name = os.path.basename(path)[:-4]; bad = []
        texts = []                                              # (axes, what, box) of every text and legend of the figure

        def shapes(ax):
            """yield (what, test); test(box) is True if the shape touches the box."""
            clip = ax.get_window_extent(r)

            def points(xy, rad):
                xy = xy[np.isfinite(xy).all(1)]
                xy = xy[(xy[:, 0] >= clip.x0 - 1) & (xy[:, 0] <= clip.x1 + 1) & (xy[:, 1] >= clip.y0 - 1) & (xy[:, 1] <= clip.y1 + 1)]
                return lambda b: bool(((xy[:, 0] > b.x0 - rad) & (xy[:, 0] < b.x1 + rad) & (xy[:, 1] > b.y0 - rad) & (xy[:, 1] < b.y1 + rad)).any())

            def dense(v):
                out = [v[:1]]
                for p, q in zip(v[:-1], v[1:]):
                    if np.isfinite(p).all() and np.isfinite(q).all():
                        out.append(p + (q - p) * np.linspace(0, 1, max(2, int(np.abs(q - p).max()) + 2))[:, None])
                return np.concatenate(out)
            for ln in ax.lines:
                v = ln.get_transform().transform(ln.get_xydata())
                if not len(v):
                    continue
                if ln.get_linestyle() not in ('None', ' ', ''):
                    yield f'line {ln.get_label()}', points(dense(v), ln.get_linewidth() / 2 * px)
                if ln.get_marker() not in ('None', None, ' ', ''):
                    yield f'marker {ln.get_label()}', points(v, ln.get_markersize() / 2 * px)
            for pa in ax.patches:
                if hasattr(pa, '_posA_posB') and pa._posA_posB:  # straight arrow: its shaft and its head
                    v = ax.transData.transform(np.array(pa._posA_posB)); d = dense(v); w = pa.get_linewidth() / 2 * px
                    yield 'arrow', points(d, w)
                    yield 'arrow head', points(d[np.hypot(*(d - v[1]).T) < pa.get_mutation_scale() * 0.32 * px], pa.get_mutation_scale() * 0.2 * px)
                elif pa.get_gid() != 'bg':
                    q = pa.get_path().transformed(pa.get_transform())
                    yield type(pa).__name__, (lambda b, q=q: q.intersects_bbox(b, filled=True))
            for c in ax.collections:
                if len(c.get_offsets()) and len(c.get_sizes() if hasattr(c, 'get_sizes') else []):
                    v = c.get_offset_transform().transform(np.asarray(c.get_offsets()))
                    yield 'points', points(v, np.sqrt(max(c.get_sizes())) / 2 * px)
                    continue
                for q in c.get_paths():
                    q = q.transformed(c.get_transform())
                    if len(q.vertices) > 2:
                        yield 'band', (lambda b, q=q: q.intersects_bbox(b, filled=True))
                    elif len(q.vertices) == 2:
                        yield 'segment', points(dense(q.vertices), max(c.get_linewidths()) / 2 * px)

        for i, ax in enumerate(fig.axes):
            tag = 'abcdefgh'[i] if len(fig.axes) > 1 else ''; clip = ax.get_window_extent(r)
            own = [(f'text "{t.get_text()}"', t.get_window_extent(r)) for t in ax.texts if t.get_text().strip() and t.get_gid() != 'on']
            for lg in [c for c in ax.get_children() if type(c).__name__ == 'Legend']:
                b = lg.get_window_extent(r); own.append(('legend', b))
                if b.x0 < clip.x0 - 0.5 or b.x1 > clip.x1 + 0.5 or b.y0 < clip.y0 - 0.5 or b.y1 > clip.y1 + 0.5:
                    bad.append(f'({tag}) the legend leaves the panel by {max(clip.x0 - b.x0, b.x1 - clip.x1, clip.y0 - b.y0, b.y1 - clip.y1) / px:.1f} pt')
            sh = list(shapes(ax))
            for what, b in own:
                bad += [f'({tag}) {what} touches {s}' for s in sorted({s for s, hit in sh if hit(b)})]
            if ax.axison:
                own += [(f'title "{t.get_text()}"', t.get_window_extent(r)) for t in (ax.title, ax._left_title, ax._right_title) if t.get_text()]
                for axis in (ax.xaxis, ax.yaxis):
                    if axis.label.get_text() and axis.label.get_visible():
                        own.append((f'label "{axis.label.get_text()}"', axis.label.get_window_extent(r)))
                    v0, v1 = sorted(axis.get_view_interval())
                    for tk in axis.get_major_ticks():
                        t = tk.label1
                        if v0 <= tk.get_loc() <= v1 and t.get_text() and t.get_visible() and not t.get_rotation():
                            own.append((f'tick "{t.get_text()}"', t.get_window_extent(r)))
            texts += [(tag, w, b) for w, b in own]
        for lg in fig.legends:
            bad.append('a legend stands outside the panels')
        for i, (ta, wa, a) in enumerate(texts):
            for tb, wb, b in texts[i + 1:]:
                if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.3 * px and min(a.y1, b.y1) - max(a.y0, b.y0) > 0.3 * px:
                    bad.append(f'({ta}) {wa} touches ({tb}) {wb}')
        print(f'{name}: ' + ('no overlaps' if not bad else 'OVERLAP ' + '; '.join(bad)))
        return bad

HERE = os.environ.get('BETA_CODE') or os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, 'figs.py'), encoding='utf-8').read())
apply_figure_style(sizes=SIZES)


def main():
    Rs = load('main_seed*.pkl')
    f = f'{RES}/real_thefts.pkl'
    Th = pickle.load(open(f, 'rb')) if os.path.exists(f) else None
    out = [fig_data(Rs[0], Th), fig_detect(Rs), fig_paths(Rs), fig_budget(Rs), fig_context(Rs)]
    As = load('attacks_seed*.pkl')
    E = {p: load(f'real_attack_{p}_seed*.pkl') for p in ['mimicry', 'dust', 'slow']}      # real Ethereum traffic
    if As and all(E.values()):
        VS = [r for r in load('vr_seed*.pkl') if 'slow' in r]                               # BETA = TRG + VR
        VR = {p: load(f'real_vr_{p}_seed*.pkl') for p in ['mimicry', 'dust', 'slow']}
        out += [fig_attacks(As, E, VS, VR), fig_attack_cost(As, E)]
    Rb = load('real_budget_seed*.pkl')
    if Rb:
        out.append(fig_real_budget(Rb))
    S = {k: pickle.load(open(f'{RES}/sweep_{k}.pkl', 'rb')) for k in ['omega', 'n_decoys', 'p_lowrisk', 'ev_per_acct']
         if os.path.exists(f'{RES}/sweep_{k}.pkl')}
    if S:
        out.append(fig_robust(S))
    Rel = pickle.load(open(f'{RES}/release.pkl', 'rb')) if os.path.exists(f'{RES}/release.pkl') else None
    if Rel is not None:
        out.append(fig_verify(Rs, Rel))
    if os.path.exists(f'{RES}/real_ronin.pkl'):
        out.append(fig_ronin(pickle.load(open(f'{RES}/real_ronin.pkl', 'rb'))))
    Sc = pickle.load(open(f'{RES}/scale.pkl', 'rb')) if os.path.exists(f'{RES}/scale.pkl') else None
    if Sc is not None:
        out.append(fig_scale(Sc))
    if 'omega' in S and Rel is not None and Sc is not None:
        out.append(fig_overview(Rs, S, Rel, Sc))     # main paper: the SynLedger results at a glance
    return out


if __name__ == '__main__':
    for p in main():
        print(p)

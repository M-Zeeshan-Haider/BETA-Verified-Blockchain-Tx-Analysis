"""BETA architecture, process layout: three large process panels (Ledger, TRG with VR, EVR) with small supporting icons. Theme from $THEME (JSON)."""
from archlib import *
import archlib as L
import json, os
import matplotlib.colors as mc
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Arc
T = json.loads(os.environ['THEME'])
MUTE, MUTE_FC = T.get('mute', '#9a9a9a'), T.get('mute_fc', '#d8d8d8')
plt.rcParams['font.family'] = T.get('font', 'serif')
if T.get('font') == 'sans-serif':            # same font as the evaluation figures; DejaVu Sans supplies the symbols Arial lacks
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    sans = [f for f in ('Arial', 'Helvetica', 'Liberation Sans') if f in have][:1] + ['DejaVu Sans']
    plt.rcParams.update({'font.family': sans, 'font.sans-serif': sans, 'mathtext.fontset': 'custom', 'mathtext.rm': 'sans',
                         'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold', 'mathtext.fallback': 'stixsans'})
    _lab = lab
    def lab(x, y, s, size=L.FS, **k): return _lab(x, y, s, size=size * (1.07 if sans[0] != 'DejaVu Sans' else 1), **k)
fig, ax = L.setup(7.16, 3.75)
BG = T['bg']; fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
WH, GLW = 'white', 1.45
CUR = T['p1']
DARK = T.get('dark', False)
TXT, SUB, LBL, LINE, AC = T['txt'], T['sub'], T['lbl'], T['line'], T['ac']
P1, P2, P3 = T['p1'], T['p2'], T['p3']
def tone(c, f):
    r, g, b = mc.to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f) if f > 0 else (r * (1 + f), g * (1 + f), b * (1 + f))
def P(xs, ys, z=8, lw=GLW):
    ax.plot(xs, ys, color=WH, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=z)
def C(x, y, r, z=8, fill=False):
    ax.add_patch(Circle((x, y), r, fc=WH if fill else 'none', ec=WH, lw=GLW, zorder=z))
def RR(x, y, w, h, r=.5, z=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc='none', ec=WH, lw=GLW, zorder=z))
def head(p, q, s=.9):
    d = np.subtract(q, p); d = d / np.hypot(*d); n = np.array([-d[1], d[0]])
    a = np.array(q) - d * s
    P([a[0] + n[0] * s * .8, q[0], a[0] - n[0] * s * .8], [a[1] + n[1] * s * .8, q[1], a[1] - n[1] * s * .8])

# ---------------- glyphs (drawn around (x, y), within about +-3.6)
def g_user(x, y):
    C(x, y + 1.5, 1.6); ax.add_patch(Arc((x, y - 3.4), 6.6, 6.0, theta1=0, theta2=180, ec=WH, lw=GLW, zorder=8))
def g_blocks(x, y):
    for dx, dy in ((-2.6, 1.6), (1.6, 1.6), (-.5, -2.0)): RR(x + dx - 1.3, y + dy - 1.3, 2.6, 2.6, r=.5)
    P([x - 1.3, x + .3], [y + 1.6] * 2); P([x - 2.6, x - 1.4], [y + .3, y - .7]); P([x + 1.6, x + .4], [y + .3, y - .7])
def g_sort(x, y):
    for k, L_ in enumerate([2.0, 3.2, 4.4, 5.6]): P([x - 3.6, x - 3.6 + L_ * .78], [y + 2.6 - k * 1.75] * 2)
    P([x + 2.9, x + 2.9], [y + 2.8, y - 2.9]); head((x + 2.9, y + 2.8), (x + 2.9, y - 3.0), s=1.0)
def g_grid(x, y):
    RR(x - 3.6, y - 3.2, 7.2, 6.4, r=.8)
    P([x - 3.6, x + 3.6], [y + 1.0] * 2); P([x - 3.6, x + 3.6], [y - 1.1] * 2); P([x - 1.2, x - 1.2], [y + 3.2, y - 3.2]); P([x + 1.2, x + 1.2], [y + 3.2, y - 3.2])
def g_net(x, y):
    N = [(0, 2.8), (-3.0, -2.4), (3.0, -2.4), (0, -.2)]
    for a, b in [(0, 3), (1, 3), (2, 3), (0, 1), (0, 2), (1, 2)]:
        P([x + N[a][0], x + N[b][0]], [y + N[a][1], y + N[b][1]], lw=1.0, z=7.9)
    for nx, ny in N: ax.add_patch(Circle((x + nx, y + ny), .95, fc=ax.patches[-1].get_facecolor() if False else 'none', ec=WH, lw=GLW, zorder=8))
    for nx, ny in N: ax.add_patch(Circle((x + nx, y + ny), .62, fc=CUR, ec='none', zorder=8.05))
def g_search(x, y):
    C(x - .7, y + .7, 2.5); P([x + 1.1, x + 3.3], [y - 1.1, y - 3.3], lw=GLW * 1.25)
def g_branch(x, y):
    P([x - 2.4, x - 2.4], [y - 2.1, y + 2.1])
    v = [(x - 2.4, y - .6), (x - 2.4, y + 1.6), (x + 2.6, y + .6), (x + 2.6, y + 2.0)]
    ax.add_patch(PathPatch(Path(v, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]), fc='none', ec=WH, lw=GLW, zorder=8, capstyle='round'))
    for nx, ny in [(-2.4, -3.0), (-2.4, 3.0), (2.6, 2.9)]: C(x + nx, y + ny, .95)
def g_funnel(x, y):
    P([x - 3.6, x + 3.6, x + .9, x + .9, x - .9, x - .9, x - 3.6], [y + 3.0, y + 3.0, y - .3, y - 3.3, y - 2.3, y - .3, y + 3.0])
def g_spark(x, y):
    def star(cx, cy, R, r=.26):
        pts = []
        for k in range(8):
            ang = np.pi / 2 + k * np.pi / 4; rr = R if k % 2 == 0 else R * r
            pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
        ax.add_patch(Polygon(pts, closed=True, fc='none', ec=WH, lw=GLW, joinstyle='round', zorder=8))
    star(x - .7, y - .5, 3.1); star(x + 2.5, y + 2.4, 1.35, .3)
def g_file(x, y):
    P([x - 2.6, x - 2.6, x + 1.0, x + 2.8, x + 2.8, x - 2.6], [y - 3.4, y + 3.4, y + 3.4, y + 1.6, y - 3.4, y - 3.4])
    P([x + 1.0, x + 1.0, x + 2.8], [y + 3.4, y + 1.6, y + 1.6])
    P([x - 1.4, x + .6], [y + .7] * 2, lw=1.1); P([x - 1.4, x + 1.4], [y - .7] * 2, lw=1.1)
    P([x - 1.2, x - .2, x + 1.6], [y - 2.0, y - 2.9, y - 1.4], lw=1.2)
def g_db(x, y):
    w, t, b = 3.3, 2.2, -2.4
    ax.add_patch(Ellipse((x, y + t), 2 * w, 2.0, fc='none', ec=WH, lw=GLW, zorder=8))
    P([x - w, x - w], [y + t, y + b]); P([x + w, x + w], [y + t, y + b])
    for yy in (y - .1, y + b): ax.add_patch(Arc((x, yy), 2 * w, 2.0, theta1=180, theta2=360, ec=WH, lw=GLW, zorder=8))
def g_shield(x, y):
    v = [(x, y + 3.6), (x + 3.2, y + 2.4), (x + 3.0, y - .6), (x, y - 3.7), (x - 3.0, y - .6), (x - 3.2, y + 2.4), (x, y + 3.6)]
    P([p[0] for p in v], [p[1] for p in v]); P([x - 1.4, x - .3, x + 1.6], [y - .1, y - 1.2, y + 1.2], lw=1.3)


# ---------------------------------------------------------------- small icon tiles
def tile(x, y, color, r=6.0, circle=False):
    st = T['tile']
    if st in ('circle', 'ring'): circle = True
    sa = .3 if DARK else .13
    if circle:
        ax.add_patch(Circle((x + .45, y - .45), r, fc='black', alpha=sa, zorder=5))
        if st == 'ring': ax.add_patch(Circle((x, y), r, fc=T['panel_fc'], ec=color, lw=1.8, zorder=6))
        elif st == 'pastel': ax.add_patch(Circle((x, y), r, fc=tone(color, .82), ec=color, lw=1.0, zorder=6))
        else: ax.add_patch(Circle((x, y), r, fc=color, ec='none', zorder=6))
        return
    bs = f'round,pad=0,rounding_size={2.6 * r / 6}'
    ax.add_patch(FancyBboxPatch((x - r + .45, y - r - .45), 2 * r, 2 * r, boxstyle=bs, fc='black', alpha=sa, ec='none', zorder=5))
    if st == 'pastel':
        ax.add_patch(FancyBboxPatch((x - r, y - r), 2 * r, 2 * r, boxstyle=bs, fc=tone(color, .82), ec=color, lw=1.0, zorder=6))
    else:
        ax.add_patch(FancyBboxPatch((x - r, y - r), 2 * r, 2 * r, boxstyle=bs, fc=color, ec='none', zorder=6))
        ax.add_patch(FancyBboxPatch((x - r, y + r * .15), 2 * r, r * .85, boxstyle=bs, fc='white', alpha=.1, ec='none', zorder=6.1))

def item(x, y, color, glyph, t, sub='', circle=False):
    global CUR, WH
    st = T['tile']
    WH = color if st in ('ring', 'pastel') else 'white'
    CUR = {'ring': T['panel_fc'], 'pastel': tone(color, .82)}.get(st, color)
    tile(x, y, color, circle=circle); glyph(x, y)
    lab(x, y - 8.4, t, weight='bold', color=TXT)
    if sub: lab(x, y - 12.0, sub, style='italic', color=SUB)

# ---------------------------------------------------------------- research-style panels (no header tabs)
FR = T.get('frame', '#c9d7ec')
def panel(x, y, w, h, tag, title, pc=None, st=None):
    st = st or T['panel']
    global FR
    FR0 = FR
    if pc: FR = pc
    if st == 'shadowframe':
        ax.add_patch(FancyBboxPatch((x + 1.0, y - 1.0), w, h, boxstyle='round,pad=0,rounding_size=2.6', fc='black', alpha=.13, ec='none', zorder=1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2.6', fc=T['panel_fc'], ec=FR, lw=1.5, zorder=1.2))
    if st == 'shadow':
        ax.add_patch(FancyBboxPatch((x + .7, y - .7), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='black', alpha=.08 if not DARK else .3, ec='none', zorder=1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=T['panel_fc'], ec='none', zorder=1.2))
    elif st == 'frame':
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=T['panel_fc'], ec=FR, lw=1.0, zorder=1.2))
    elif st == 'dash':
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=T['panel_fc'], ec=FR, lw=1.0, ls=(0, (3, 2)), zorder=1.2))
    elif st == 'soft':
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2.0', fc=T['soft_fc'], ec='none', zorder=1.2))
    elif st == 'square':
        ax.add_patch(Rectangle((x, y), w, h, fc=T['panel_fc'], ec=FR, lw=1.0, zorder=1.2))
    if st == 'rule':
        ax.plot([x + 1, x + w - 1], [y + h - 7.0] * 2, color=FR, lw=1.0, zorder=1.3)
    lab(x + 2.6, y + h - 3.6, tag, ha='left', weight='bold', color=T.get('title_c', pc or P1), size=8.0, z=10)
    lab(x + (9.6 if T.get('font') == 'sans-serif' else 7.8), y + h - 3.6, title, ha='left', weight='bold' if T.get('bold', True) else 'normal', color=T.get('title_c', pc or TXT), size=8.0, z=10)
    FR = FR0

def cap(x, y, s, ha='center'): lab(x, y, s, style='italic', color=SUB, ha=ha)
def down(x, y0, y1): arrow((x, y0), (x, y1), color=SUB, lw=.8, ms=5, z=6)
def cube(cx, cy, a, base, z=7):
    h = a * .5
    top = [(cx, cy + h), (cx + a * .87, cy + h + a * .5), (cx, cy + h + a), (cx - a * .87, cy + h + a * .5)]
    left = [(cx - a * .87, cy + h + a * .5), (cx, cy + h), (cx, cy - h), (cx - a * .87, cy - h + a * .5)]
    right = [(cx, cy + h), (cx + a * .87, cy + h + a * .5), (cx + a * .87, cy - h + a * .5), (cx, cy - h)]
    for poly, f in [(left, -.05), (right, -.35), (top, .45)]:
        ax.add_patch(Polygon(poly, closed=True, fc=tone(base, f), ec=tone(base, -.5), lw=.7, joinstyle='round', zorder=z))

# ---- (a) ledger
def ledger_blocks(x, y, w, h):
    yt = y + h - 8.0
    for k in range(3):
        bx = x + 3.2 + k * 14.4
        ax.add_patch(FancyBboxPatch((bx, yt - 15.0), 11.6, 15.0, boxstyle='round,pad=0,rounding_size=.8', fc=T['panel_fc'] if not DARK else tone(P1, -.7), ec=P1, lw=1.0, zorder=6))
        ax.add_patch(Rectangle((bx + .4, yt - 4.4), 10.8, 4.0, fc=P3, ec='none', zorder=6.1))
        lab(bx + 5.8, yt - 2.4, [r'$B_{n}$', r'$B_{n+1}$', r'$B_{n+2}$'][k], color=TXT, size=7.2, z=8)
        for r_ in range(3):
            yy = yt - 7.0 - r_ * 2.5
            node(bx + 1.8, yy, P2, r=.45, z=7); ax.plot([bx + 3.0, bx + 3.0 + [7, 5, 6.2, 4.4][(r_ + k) % 4]], [yy] * 2, color=tone(P1, .35), lw=1.0, zorder=7)
        if k: arrow((bx + .2, yt - 8.0), (bx - 2.6, yt - 8.0), color=P1, lw=.9, ms=5, z=7)
    cap(x + w / 2, yt - 17.6, r'finalized blocks, hash-linked')
    down(x + w / 2, yt - 19.2, yt - 21.2)
    ty = yt - 23.6
    for k, hd in enumerate(['from', 'to', 'value', 'time']):
        lab(x + 6.6 + k * 10.6, ty, hd, style='italic', color=SUB, size=7)
    ax.plot([x + 2.6, x + w - 2.6], [ty - 1.8] * 2, color=P1, lw=.8, zorder=6)
    for r_ in range(3):
        yy = ty - 4.0 - r_ * 2.6
        for k in range(4):
            cx_ = x + 6.6 + k * 10.6
            if k < 2: node(cx_, yy, P2 if (r_ + k) % 2 else P1, r=.72, z=7)
            else: ax.plot([cx_ - 3.0, cx_ + [2.6, 1.6, 3.0][r_]], [yy] * 2, color=tone(P1, .3), lw=1.2, zorder=7)
    ax.plot([x + 2.6, x + w - 2.6], [ty - 11.4] * 2, color=P1, lw=.8, zorder=6)
    down(x + w / 2, ty - 12.6, ty - 14.8)
    gy = y + 8.4
    N = [(x + 6, gy), (x + 14, gy + 2.6), (x + 14, gy - 2.4), (x + 23, gy + .2), (x + 32, gy + 2.6), (x + 32, gy - 2.4), (x + w - 5, gy)]
    for a_, b_ in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6)]:
        arrow(N[a_], N[b_], color=tone(P1, .3), lw=.6, ms=3.5, sa=1.8, sb=2.0, z=6)
    for i, p in enumerate(N): node(*p, P1 if i in (0, 3, 6) else P2, r=1.0, z=7)
    lab(x + 3, y + 2.6, r'time-ordered graph $G$', ha='left', style='italic', color=SUB, size=7)

def ledger_cubes(x, y, w, h):
    yt = y + h - 8.0
    for k in range(4):
        bx = x + 7.6 + k * 10.6
        if k: ax.plot([bx - 10.6 + 3.2, bx - 3.2], [yt - 7.2] * 2, color=tone(P1, .5), lw=2.4, solid_capstyle='round', zorder=6.5)
        cube(bx, yt - 9.2, 3.3, P1 if k % 2 == 0 else tone(P1, .35), z=7)
    cap(x + w / 2, yt - 14.0, 'finalized blocks')
    down(x + w / 2, yt - 15.6, yt - 17.8)
    ledger_table_and_graph(x, y, w, h, yt - 20.6)

def ledger_table_and_graph(x, y, w, h, ty):
    for k, hd in enumerate(['from', 'to', 'value', 'time']):
        lab(x + 6.6 + k * 10.6, ty, hd, style='italic', color=SUB, size=7)
    ax.plot([x + 2.6, x + w - 2.6], [ty - 1.8] * 2, color=P1, lw=.8, zorder=6)
    for r_ in range(3):
        yy = ty - 4.2 - r_ * 3.0
        for k in range(4):
            cx_ = x + 6.6 + k * 10.6
            if k < 2: node(cx_, yy, P2 if (r_ + k) % 2 else P1, r=.8, z=7)
            else: ax.plot([cx_ - 3.0, cx_ + [2.6, 1.6, 3.0][r_]], [yy] * 2, color=tone(P1, .3), lw=1.2, zorder=7)
    ax.plot([x + 2.6, x + w - 2.6], [ty - 12.8] * 2, color=P1, lw=.8, zorder=6)
    down(x + w / 2, ty - 14.0, ty - 16.4)
    gy = y + 7.0
    N = [(x + 6, gy), (x + 14, gy + 2.8), (x + 14, gy - 2.6), (x + 23, gy + .2), (x + 32, gy + 2.8), (x + 32, gy - 2.6), (x + w - 5, gy)]
    for a_, b_ in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6)]:
        arrow(N[a_], N[b_], color=tone(P1, .3), lw=.6, ms=3.5, sa=1.9, sb=2.1, z=6)
    for i, p in enumerate(N): node(*p, P1 if i in (0, 3, 6) else P2, r=1.05, z=7)
    cap(x + w / 2, y + 2.2, r'time-ordered graph $G$')

# ---- (b) TRG
def trg_plot(x, y, w, h):
    X0, X1, Y0, Y1 = x + 7.5, x + w - 3.5, y + 15.0, y + h - 9.4
    cols = [X0 + 4 + k * (X1 - X0 - 8) / 4 for k in range(5)]
    rows = [Y1 - 4.4, (Y0 + Y1) / 2, Y0 + 4.4]
    for c in cols: ax.plot([c, c], [Y0, Y1], color=tone(P1, .85) if not DARK else tone(P1, -.6), lw=.7, zorder=4)
    for r_ in rows: ax.plot([X0, X1], [r_, r_], color=tone(P1, .85) if not DARK else tone(P1, -.6), lw=.7, zorder=4)
    ax.plot([X0, X0, X1], [Y1, Y0, Y0], color=SUB, lw=.8, zorder=5)
    arrow((X1 - 1, Y0), (X1 + 1.6, Y0), color=SUB, lw=.8, ms=5, z=5)
    for k, c in enumerate(cols): lab(c, Y0 - 2.6, f'$t_{k}$', color=SUB, size=7)
    lab(X0 - 2.6, (Y0 + Y1) / 2, 'candidates', rot=90, style='italic', color=SUB, size=7)
    for c in cols[1:]:
        ax.add_patch(FancyBboxPatch((c - 3.0, rows[1] - 3.0), 6.0, rows[0] - rows[1] + 6.0, boxstyle='round,pad=0,rounding_size=2.6', fc=P3, ec=P2, lw=.8, ls=(0, (2, 1.5)), zorder=4.5))
    seed = (cols[0], rows[1])
    path = [seed, (cols[1], rows[1]), (cols[2], rows[0]), (cols[3], rows[1]), (cols[4], rows[0])]
    dec = [(cols[1], rows[0]), (cols[2], rows[1]), (cols[3], rows[0]), (cols[4], rows[1])]
    prn = [(c, rows[2]) for c in cols[1:]]
    for a_, b_ in [(seed, dec[0]), (path[1], dec[1]), (path[2], dec[2]), (path[3], dec[3])]:
        arrow(a_, b_, color=P2, lw=.8, ls=(0, (1.6, 1.4)), sa=2.2, sb=2.2, ms=4.5, z=5.5)
    for a_, b_ in [(seed, prn[0]), (path[1], prn[1]), (path[2], prn[2])]:
        arrow(a_, b_, color=MUTE, lw=.6, sa=2.2, sb=2.0, ms=4, z=5.5)
    bk0, bk1 = (cols[3], rows[1]), (cols[2] + .3, rows[2] + .4)
    arrow(bk0, bk1, color=P2, lw=.9, ls=(0, (2, 1.4)), sa=2.2, sb=1.8, ms=4.5, z=5.5)
    mx, my = (bk0[0] + bk1[0]) / 2, (bk0[1] + bk1[1]) / 2
    ax.add_patch(Circle((mx, my), 1.25, fc=T['panel_fc'] if T['panel'] != 'soft' else T['soft_fc'], ec=C_('rej', P1), lw=.9, zorder=6)); cross(mx, my, s=.65, lw=1.2, color=C_('rej', P1), z=6.5)
    for a_, b_ in zip(path[:-1], path[1:]): arrow(a_, b_, color=P1, lw=1.9, sa=2.4, sb=2.4, ms=6, z=6)
    node(*seed, P1, r=2.1, z=7); lab(seed[0], seed[1], 's', color='white' if not DARK else BG, weight='bold', style='italic', z=9)
    for p in path[1:-1]: node(*p, P1, r=1.6, z=7)
    square(*path[-1], tone(P1, -.25), r=1.7, z=7)
    for p in dec: ax.add_patch(Polygon([(p[0], p[1] + 1.7), (p[0] + 1.7, p[1]), (p[0], p[1] - 1.7), (p[0] - 1.7, p[1])], fc=P2, ec=tone(P2, -.3), lw=.6, zorder=7))
    for p in prn: ax.add_patch(Circle(p, 1.2, fc=MUTE_FC, ec=MUTE, lw=.7, zorder=7))
    lab(x + w / 2, y + 5.6, r'score  $S_{\mathbf{w}}(P)=\mathbf{w}^{\top}[I,T,B,R,C]$,  beam $b$', color=TXT, size=7.2)

def trg_cols(x, y, w, h):
    trg_plot(x, y, w, h)

# ---- (c) EVR
def evr_table(x, y, w, h):
    yt = y + h - 9.6
    cs = [x + 9.0, x + 22.0, x + 34.2]
    for c, hd in zip(cs, ['record', 'snapshot', 'action']): lab(c, yt, hd, style='italic', color=SUB, size=7)
    ax.plot([x + 2.4, x + w - 2.4], [yt - 1.8] * 2, color=P1, lw=.8, zorder=6)
    acts = ['keep', 'repair', 'cut', 'keep']
    for k, a_ in enumerate(acts):
        yy = yt - 4.4 - k * 3.4
        if a_ != 'keep': ax.add_patch(Rectangle((x + 2.4, yy - 1.5), w - 4.8, 3.0, fc=P3, ec='none', zorder=5.5))
        ax.plot([x + 4.6, x + 4.6 + [9, 11, 8, 10][k]], [yy] * 2, color=tone(P1, .3) if a_ != 'cut' else MUTE, lw=1.3, ls='-' if a_ != 'cut' else (0, (1.6, 1.2)), zorder=6)
        if a_ == 'keep': lab(cs[1], yy, '=', color=P1, size=8)
        elif a_ == 'repair': lab(cs[1], yy, r'$\neq$', color=P1, size=8)
        else: lab(cs[1], yy, r'$\varnothing$', color=P1, size=7.6)
        if a_ == 'keep': check(cs[2], yy, s=.7, lw=1.3, color=P1, z=7)
        elif a_ == 'repair': lab(cs[2], yy, '↻', size=8.4, color=P1, z=7)
        else: lab(cs[2], yy, '✂', size=8.4, color=P1, z=7)
    ax.plot([x + 2.4, x + w - 2.4], [yt - 16.8] * 2, color=P1, lw=.8, zorder=6)
    down(x + w / 2, yt - 18.2, yt - 20.6)
    X0, X1, Y0 = x + 6.0, x + w - 3.0, y + 8.6
    ax.plot([X0, X0, X1], [Y0 + 16.4, Y0, Y0], color=SUB, lw=.8, zorder=5)
    vals = [3.2, 6.0, 8.4, 10.6, 13.6, 15.8]
    Lv = 11.8
    for k, v in enumerate(vals):
        bx = X0 + 1.6 + k * 4.8
        ok = v <= Lv
        ax.add_patch(Rectangle((bx, Y0), 3.4, v, fc=P2 if ok else 'none', ec=P1 if not ok else 'none', lw=.8, ls=(0, (1.6, 1.2)), zorder=6))
    ax.plot([X0 - .4, X1], [Y0 + Lv] * 2, color=P1, lw=1.2, ls=(0, (3, 1.6)), zorder=7)
    lab(X0 - 1.2, Y0 + Lv, '$L$', ha='right', color=P1, size=7.4)
    lab(X0 + 1.0, Y0 + 18.2, 'tokens', ha='left', style='italic', color=SUB, size=7)
    cap(x + w / 2, y + 4.4, r'greedy, cost $\leq L$')

# ---------------------------------------------------------------- layered (neural-net style) panels
EDGE = T.get('edge', '#a9c2e2')
def C_(k, d): return T.get(k, d)
def nn_node(x0, y0, r, fc, ec, lw=1.0, z=7, ls='-'):
    ax.add_patch(Circle((x0 + .35, y0 - .35), r, fc='black', alpha=.10, zorder=z - .1))
    ax.add_patch(Circle((x0, y0), r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def colY(n, y0, y1): return [y1 - (y1 - y0) * (k + .5) / n for k in range(n)]
def collab(x0, y0, s_): lab(x0, y0, s_, style='italic', color=SUB, size=7)

def ledger_nn(x, y, w, h):
    Y0, Y1 = y + 9.0, y + h - 13.0
    cx = [x + 8.0, x + 23.5, x + 39.0]
    bl = colY(4, Y0, Y1); tr = colY(6, Y0, Y1); wl = colY(5, Y0, Y1)
    for i, yb in enumerate(bl):
        for j in (int(i * 1.5), int(i * 1.5) + 1):
            ax.plot([cx[0], cx[1]], [yb, tr[j]], color=EDGE, lw=.6, zorder=5)
    pairs = [(0, 1), (0, 2), (1, 0), (1, 3), (2, 2), (2, 4), (3, 1), (3, 3), (4, 0), (4, 4), (5, 2), (5, 3)]
    for a_, b_ in pairs: ax.plot([cx[1], cx[2]], [tr[a_], wl[b_]], color=EDGE, lw=.6, zorder=5)
    for k in range(4):
        ax.plot([cx[2] + 2.0, cx[2] + 2.0], [wl[k] - .3, wl[k + 1] + .3], color='none')
    for k, (a_, b_) in enumerate([(0, 2), (1, 3), (2, 4)]):
        ax.annotate('', xy=(cx[2] + 2.0, wl[b_]), xytext=(cx[2] + 2.0, wl[a_]), zorder=5,
                    arrowprops=dict(arrowstyle='-|>', connectionstyle='arc3,rad=-.55', color=C_('arc', P1), lw=.9, mutation_scale=6, shrinkA=2.2, shrinkB=2.2))
    for yb in bl:
        ax.add_patch(FancyBboxPatch((cx[0] - 2.6 + .35, yb - 2.2 - .35), 5.2, 4.4, boxstyle='round,pad=0,rounding_size=.8', fc='black', alpha=.10, ec='none', zorder=6.9))
        ax.add_patch(FancyBboxPatch((cx[0] - 2.6, yb - 2.2), 5.2, 4.4, boxstyle='round,pad=0,rounding_size=.8', fc=C_('blk_fc', P1), ec=C_('blk_ec', tone(P1, -.3)), lw=1.0, zorder=7))
        ax.plot([cx[0] - 1.4, cx[0] + 1.4], [yb + .6] * 2, color=C_('blk_line', 'white'), lw=.8, zorder=7.2); ax.plot([cx[0] - 1.4, cx[0] + .8], [yb - .6] * 2, color=C_('blk_line', 'white'), lw=.8, zorder=7.2)
    for yt_ in tr: nn_node(cx[1], yt_, 1.35, C_('hid_fc', P3), C_('hid_ec', P1), lw=.9)
    for k, yw in enumerate(wl): nn_node(cx[2], yw, 2.0, C_('out_fc', P2 if k % 2 == 0 else tone(P2, .45)), C_('out_ec', P1), lw=1.0)
    for c, t_ in zip(cx, ['blocks', 'transfers', 'accounts']): collab(c, Y1 + 3.6, t_)
    cap(x + w / 2, y + 4.0, r'time-ordered graph $G$')

def vr_strip(x, y, w, h):
    """Value reconciliation: theft parts and other parts wait in one account, leave in time order, and give a range per payment."""
    ax.plot([x + 2.4, x + w - 2.4], [y + h] * 2, color=EDGE, lw=.8, ls=(0, (3, 2)), zorder=5)
    lab(x + 2.6, y + h - 3.0, 'VR: value reconciliation', ha='left', weight='bold', color=TXT, size=7.2)
    cy = y + 9.6
    full, part, none = C_('chain', P1), C_('band_fc', P3), 'white'
    def bar(x0, yy, wid, share):                       # one payment, with its stolen share in dark
        ax.add_patch(Rectangle((x0, yy - 1.05), wid, 2.1, fc=none, ec=C_('out_ec', P1), lw=.7, zorder=6))
        if share: ax.add_patch(Rectangle((x0, yy - 1.05), wid * share, 2.1, fc=full, ec='none', zorder=6.1))
    for yy, wid, sh in [(cy + 3.4, 9, 1), (cy, 6.5, 0), (cy - 3.4, 8, .5)]:
        bar(x + 4, yy, wid, sh); arrow((x + 4 + wid + .5, yy), (x + 20.4, cy + (yy - cy) * .35), color=SUB, lw=.6, ms=3.5, z=5.5)
    nn_node(x + 23, cy, 2.6, C_('out_fc', P2), C_('out_ec', P1), lw=1.1); lab(x + 23, cy, 'v', style='italic', color=TXT, z=9)
    for yy, wid, sh in [(cy + 2.4, 9, .8), (cy - 2.4, 7, .1)]:
        arrow((x + 25.7, cy + (yy - cy) * .35), (x + 30.6, yy), color=SUB, lw=.6, ms=3.5, z=5.5); bar(x + 31.2, yy, wid, sh)
    lab(x + 42.4, cy + 2.4, r'$[\mathrm{lo},\mathrm{hi}]$ bounds', ha='left', color=TXT, size=6.6)
    lab(x + 42.4, cy - 2.4, 'lead certificate', ha='left', style='italic', color=TXT, size=6.6)
    lab(x + w / 2, y + 2.4, 'every payment in time order, no beam', color=SUB, style='italic', size=7)

def trg_nn(x, y, w, h):
    Y0, Y1 = y + 10.0, y + h - 10.6
    cols = [x + 8.0 + k * (w - 15.0) / 4 for k in range(5)]
    rows = colY(4, Y0, Y1)
    seed = (cols[0], (Y0 + Y1) / 2)
    beam = [0, 1]
    chain = [1, 0, 1, 0]
    for k in range(1, 5):
        ax.add_patch(FancyBboxPatch((cols[k] - 3.4, rows[1] - 3.4), 6.8, rows[0] - rows[1] + 6.8, boxstyle='round,pad=0,rounding_size=3.0', fc=C_('band_fc', P3), ec=C_('band_ec', P2), lw=.8, ls=(0, (2, 1.5)), zorder=4.5))
    for yy in rows: ax.plot([seed[0], cols[1]], [seed[1], yy], color=EDGE, lw=.6, zorder=5)
    for k in range(1, 4):
        for a_ in rows:
            for b_ in rows: ax.plot([cols[k], cols[k + 1]], [a_, b_], color=EDGE, lw=.5, zorder=5)
    pts = [seed] + [(cols[k + 1], rows[chain[k]]) for k in range(4)]
    for a_, b_ in zip(pts[:-1], pts[1:]): arrow(a_, b_, color=C_('chain', P1), lw=2.0, sa=2.4, sb=2.4, ms=6, z=6)
    rx0, ry0 = cols[2], rows[0]; rx1, ry1 = cols[3], rows[3]
    ax.plot([rx0, rx1], [ry0, ry1], color=C_('rej', P2), lw=1.0, ls=(0, (2, 1.4)), zorder=5.6)
    mx, my = (rx0 + rx1) / 2, (ry0 + ry1) / 2
    ax.add_patch(Circle((mx, my), 1.3, fc=T['panel_fc'], ec=C_('rej', P1), lw=.9, zorder=6)); cross(mx, my, s=.65, lw=1.2, color=C_('rej', P1), z=6.5)
    nn_node(*seed, 2.6, C_('in_fc', P1), C_('in_ec', tone(P1, -.3)), lw=1.2); lab(seed[0], seed[1], 's', color=C_('in_txt', 'white'), weight='bold', style='italic', z=9)
    for k in range(1, 5):
        for r_, yy in enumerate(rows):
            if r_ == chain[k - 1]:
                if k == 4: square(cols[k], yy, C_('chain', tone(P1, -.25)), r=2.1, z=7.5)
                else: nn_node(cols[k], yy, 2.2, C_('chain', P1), C_('chain_ec', tone(P1, -.3)), lw=1.2, z=7.5)
            elif r_ in beam: nn_node(cols[k], yy, 2.2, C_('out_fc', P2) if k == 4 else C_('hid_fc', P2), C_('out_ec', P1) if k == 4 else C_('hid_ec', P1), lw=1.0)
            else: nn_node(cols[k], yy, 2.2, 'white' if not DARK else BG, C_('prn_ec', P2), lw=.9)
    for k, c in enumerate(cols): collab(c, Y0 - 1.6, f'$t_{k}$')
    lab(cols[4], rows[0] + 5.2, r'beam $b$', ha='center', style='italic', color=TXT, size=7)
    lab(x + w / 2, y + 3.6, r'score $S_{\mathbf{w}}(P)=\mathbf{w}^{\top}[I,T,B,R,C]$, value guard $\gamma$', color=TXT, size=7.2)

def evr_nn(x, y, w, h):
    Y0, Y1 = y + 9.0, y + h - 13.0
    cx = [x + 7.0, x + 20.5, x + 34.0]
    rec = colY(5, Y0, Y1); ctx = colY(3, Y0 + 3.0, Y1 - 3.0)
    marks = ['v', 'r', 'v', 'c', 'v']
    for k, yy in enumerate(rec):
        ax.plot([cx[0], cx[1]], [yy, yy], color=EDGE if marks[k] != 'c' else P2, lw=.9, ls='-' if marks[k] != 'c' else (0, (2, 1.4)), zorder=5)
    for k, yy in enumerate(rec):
        if marks[k] == 'c': continue
        for yc in ctx: ax.plot([cx[1], cx[2]], [yy, yc], color=EDGE, lw=.5, zorder=5)
    ax.add_patch(FancyBboxPatch((cx[2] - 3.6, ctx[-1] - 3.4), 7.2, ctx[0] - ctx[-1] + 6.8, boxstyle='round,pad=0,rounding_size=3.0', fc=C_('band_fc', P3), ec=C_('band_ec', P2), lw=.8, ls=(0, (2, 1.5)), zorder=4.5))
    for yy in rec: nn_node(cx[0], yy, 2.0, C_('hid_fc', P3), C_('hid_ec', P1), lw=.9)
    for k, yy in enumerate(rec):
        m = marks[k]
        if m == 'c':
            nn_node(cx[1], yy, 2.2, 'white' if not DARK else BG, P2, lw=.9, ls=(0, (1.6, 1.2)))
            lab(cx[1], yy, '✂', size=7.6, color=TXT, z=9)
        else:
            nn_node(cx[1], yy, 2.2, C_('ok_fc', P1) if m == 'v' else C_('fix_fc', P2), C_('ok_ec', tone(P1, -.3)) if m == 'v' else C_('fix_ec', tone(P1, -.3)), lw=1.0)
            if m == 'v': check(cx[1], yy, s=.75, lw=1.3, color=C_('ok_mark', 'white'), z=9)
            else: lab(cx[1], yy, '↻', size=7.6, color=C_('fix_mark', 'white'), z=9)
    for yy in ctx: nn_node(cx[2], yy, 2.2, C_('out_fc', P2), C_('out_ec', P1), lw=1.0)
    lab(cx[2], ctx[-1] - 5.6, r'$\leq L$', color=TXT, size=7.2)
    for c, t_ in zip(cx, ['records', 'checked', 'context']): collab(c, Y1 + 3.6, t_)
    cap(x + w / 2, y + 4.0, r'checked against snapshot')

# ================================================================ layout
TOPY, PH = 43, 58
PA = (3, 47); PB = (56, 63); PC = (126, 41)
panel(PA[0], TOPY, PA[1], PH, '(a)', 'Ledger node', pc=T.get('pcA'))
ledger_nn(PA[0], TOPY, PA[1], PH)
panel(PB[0], TOPY, PB[1], PH, '(b)', 'TRG: material-first search', pc=T.get('pcB'), st=T.get('stB'))
VH = 20
trg_nn(PB[0], TOPY + VH - 1, PB[1], PH - VH + 1)
vr_strip(PB[0], TOPY, PB[1], VH)
panel(PC[0], TOPY, PC[1], PH, '(c)', 'EVR engine', pc=T.get('pcC'))
evr_nn(PC[0], TOPY, PC[1], PH)
# big flow arrows between panels
for xa, xb in [(PA[0] + PA[1], PB[0]), (PB[0] + PB[1], PC[0])]:
    harrow([(xa + .3, TOPY + 30), (xb - .3, TOPY + 30)], w=1.6, hl=2.6, hw=3.2, fc=tone(LINE, .75) if not DARK else tone(LINE, -.2), ec=LINE, ol=.4)
# small items
BY = 24
item(14, BY, T['tA'], g_grid, 'Feature store', '20 per account')
item(38, BY, T['tA'], g_net, 'Detector', 'GraphSAGE, XGB')
item(72, BY, T.get('tH', T['tB']), g_user, 'Analyst', circle=True)
item(98, BY, T['tB'], g_search, 'Query API', r'$(s, t_0, W)$')
item(146.5, BY, T['tB'], g_db, 'Canonical', 'snapshot')
item(186, 88, T.get('llm', AC), g_spark, 'LLM', 'untrusted, injectable')
item(186, 58, T['tV'], g_shield, 'Verifier', r'predicates, $(\varepsilon,\delta_r)$')
item(186, BY, T['tV'], g_file, 'Audited report', 'record IDs')

def curve(p, q, rad, t=None, tp=None, dashed=False, lw=1.0, ha='center'):
    ax.annotate('', xy=q, xytext=p, zorder=3, arrowprops=dict(arrowstyle='-|>', connectionstyle=f'arc3,rad={rad}', color=LINE, lw=lw * 1.4,
                ls=(0, (3, 2)) if dashed else '-', mutation_scale=8, shrinkA=0, shrinkB=0))
    if t: lab(tp[0], tp[1], t, bg=BG, size=7, style='italic', color=LBL, ha=ha, z=4)
def line(pts, t=None, tp=None, ha='center'):
    ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=LINE, lw=1.3, zorder=3)
    arrow(pts[-2], pts[-1], color=LINE, lw=.9, ms=7, z=3)
    if t: lab(tp[0], tp[1], t, bg=BG, size=7, style='italic', color=LBL, ha=ha, z=4)

curve((14, TOPY - .4), (14, BY + 6.4), .3)
line([(20.4, BY), (31.6, BY)])
curve((44.4, BY + 2), (70, TOPY - .4), -.25, r'risk $r_v$, $\mathbf{z}_v$', (62.0, 33.6), dashed=True)      # labels beside the arrows, not on them
line([(78.4, BY), (91.6, BY)], 'query', (85, BY + 3.4))
curve((98, BY + 6.4), (96, TOPY - .4), -.3, 'seed', (100.4, 35.2), ha='left')
curve((146.5, BY + 6.4), (146.5, TOPY - .4), -.3, 'records', (142.6, 35.2), ha='right')
curve((PC[0] + PC[1] + .2, TOPY + 38), (179.6, 88), -.3, 'context', (174.4, 96.2))
line([(186, 73.4), (186, 64.4)], 'claims', (183.4, 69.0), ha='right')
curve((152.6, BY + 2), (180, 54), .03, 'check', (168.6, 32.0))          # passes below the corner of panel (c)
line([(186, 44.0), (186, 30.4)], 'released', (183.4, 37.2), ha='right')
line([(186, 10.4), (186, 4.4), (60, 4.4), (60, BY), (65.6, BY)])
lab(124, 6.6, 'analyst follow-up query', style='italic', color=LBL, bg=BG, size=7)

# ---------------- adversary annotations
ADV = '#b2182b'
def warn(x, y, s, ha='left'):
    ax.add_patch(Polygon([(x - 1.5, y - 1.2), (x + 1.5, y - 1.2), (x, y + 1.5)], closed=True, fc='white', ec=ADV, lw=0.9, zorder=11))
    lab(x, y - 0.1, '!', color=ADV, size=6.2, weight='bold', z=12)
    lab(x + (2.3 if ha == 'left' else -2.3), y, s, ha=ha, color=ADV, style='italic', size=6.6, z=12)
warn(18.5, TOPY - 3.4, 'decoys, dust, mimicry')
warn(110.0, 28.0, 'stale or orphaned')
lab(112.3, 24.6, 'records in the cache', ha='left', color=ADV, style='italic', size=6.6, z=12)
from matplotlib.transforms import Bbox
crop = Bbox([[0, .10], [7.16, 3.67]])             # without the empty border above and below
fig.savefig(T['out'] + '.png', dpi=400, bbox_inches=crop)
fig.savefig(T['out'] + '.pdf', bbox_inches=crop)
print('saved', T['out'])

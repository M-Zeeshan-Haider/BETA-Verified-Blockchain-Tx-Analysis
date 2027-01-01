"""Shared drawing helpers for the BETA architecture design variants."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle, Ellipse, Wedge
import numpy as np

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#6fb1f0', '#1f3a8a'
RED, MAG, GREEN, YEL = '#f47230', '#9cc0ea', '#1f3a8a', '#f2a600'
TEAL = '#7fb2ee'
GREY, DGREY = '#8c8c8c', '#3a3a3a'
INK = '#222222'
FS = 7.0          # every label is at least 7 pt at final size


ax = fig = None
W = 7.16
K = 1.0


def setup(w_in, h_in, xmax=200):
    global ax, fig, W, K
    W = w_in; K = w_in * 72 / xmax
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax); ax.set_ylim(0, xmax * h_in / w_in); ax.set_aspect('equal'); ax.axis('off')
    return fig, ax


def save(name):
    fig.savefig(name + '.png', dpi=350)
    print('saved', name)


def rbox(x, y, w, h, r=3, ec=GREY, fc='white', ls=(0, (4, 3)), lw=1.0, z=1, sh=0.0):
    if sh:
        ax.add_patch(FancyBboxPatch((x + sh, y - sh), w, h, boxstyle=f'round,pad=0,rounding_size={r}', ec='none', fc='black',
                                    alpha=.10, zorder=z - .1))
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', ec=ec, fc=fc, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p); return p


def shadow_poly(pts, d=.8, alpha=.14, z=2.5):
    ax.add_patch(Polygon([(x + d, y - d) for x, y in pts], closed=True, fc='black', ec='none', alpha=alpha, zorder=z))


def txt(x, y, s, size=FS, ha='center', va='center', color=INK, weight='normal', style='normal', z=9, **k):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, fontweight=weight, fontstyle=style, zorder=z, **k)


def barrow(p0, p1, w=3.2, hw=6.6, hl=4.2, color=TEAL, z=3):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0; L = np.hypot(*d); d /= L; n = np.array([-d[1], d[0]])
    b = p1 - d * hl
    pts = [p0 + n * w / 2, b + n * w / 2, b + n * hw / 2, p1, b - n * hw / 2, b - n * w / 2, p0 - n * w / 2]
    shadow_poly(pts, .7, .13, z - .1)
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec='#2d6cc0', lw=.7, zorder=z))


def arrow(p, q, color=INK, lw=1.0, ls='-', z=4, ms=7, sa=0, sb=0):
    ax.annotate('', xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw * 1.4, ls=ls, mutation_scale=ms, shrinkA=sa, shrinkB=sb))


def node(x, y, fc=BLUE, ec=None, r=1.45, z=6, lw=0.8):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec or fc, lw=lw, zorder=z))


def diamond(x, y, fc=MAG, r=1.8, z=6):
    ax.add_patch(Polygon([(x, y + r), (x + r, y), (x, y - r), (x - r, y)], fc=fc, ec=fc, zorder=z))


def square(x, y, fc=DGREY, r=1.5, z=6, ls='-'):
    ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc=fc, ec=DGREY, lw=.8, ls=ls, zorder=z))


def check(x, y, s=1.1, color=GREEN, lw=1.7, z=8):
    ax.plot([x - s, x - .3 * s, x + 1.1 * s], [y + .05 * s, y - .8 * s, y + .9 * s], color=color, lw=lw, zorder=z,
            solid_capstyle='round', solid_joinstyle='round')


def cross(x, y, s=.95, color=RED, lw=1.7, z=8):
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=lw, zorder=z, solid_capstyle='round')
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=lw, zorder=z, solid_capstyle='round')


def halfdisc(x, y, r=1.25, color=ORANGE, z=8):
    ax.add_patch(Circle((x, y), r, fc='white', ec=color, lw=1.2, zorder=z))
    ax.add_patch(Wedge((x, y), r, 90, 270, fc=color, ec=color, lw=.5, zorder=z + 1))


# =============================================================== palette (blues + one orange accent)
NAVY, DNAVY, MID, PALE, LIGHT = '#1f3a8a', '#14296b', '#6fb1f0', '#a9cdf3', '#dbe8fa'
BOXF, CONT, ORANGE = '#e8f0fb', '#f4f8fd', '#f47230'
GREEN = NAVY


def harrow(pts, w=1.5, ol=.5, hl=3.4, hw=2.7, fc=None, ec=None, z=3):
    fc = fc or LIGHT; ec = ec or NAVY
    P = np.array(pts, float); d = P[-1] - P[-2]; d /= np.hypot(*d); n = np.array([-d[1], d[0]])
    tip = P[-1]; base = tip - d * hl
    S = np.vstack([P[:-1], base])
    ax.plot(S[:, 0], S[:, 1], color=ec, lw=(w + 2 * ol) * K, solid_joinstyle='miter', solid_capstyle='butt', zorder=z)
    ax.plot(S[:, 0], S[:, 1], color=fc, lw=w * K, solid_joinstyle='miter', solid_capstyle='butt', zorder=z + .1)
    ax.add_patch(Polygon([tip, base + n * hw, base - n * hw], closed=True, fc=fc, ec=ec, lw=ol * K, joinstyle='miter', zorder=z + .2))
    c = [base + n * (w / 2) - d * .35, base + n * (w / 2) + d * .5, base - n * (w / 2) + d * .5, base - n * (w / 2) - d * .35]
    ax.add_patch(Polygon(c, closed=True, fc=fc, ec='none', zorder=z + .3))


def lab(x, y, s, size=FS, ha='center', color=INK, style='normal', weight='normal', bg=None, z=9, rot=0):
    return ax.text(x, y, s, fontsize=size, ha=ha, va='center', color=color, style=style, fontweight=weight, zorder=z, rotation=rot,
                   bbox=dict(fc=bg, ec='none', pad=.6) if bg else None)


def box(x, y, w, h, fc=BOXF, ec=NAVY, ls='-', lw=1.2, sh=.5, r=.9, z=4):
    rbox(x, y, w, h, r=r, ec=ec, fc=fc, ls=ls, lw=lw, z=z, sh=sh)


# ----------------------------------------------------------------- icons, each centred at (cx, cy), about 12 x 9 units at s = 1
def ic_person(cx, cy, s=1, z=6):
    ax.add_patch(Circle((cx, cy + 2.2 * s), 1.6 * s, fc=PALE, ec=NAVY, lw=.9, zorder=z))
    ax.add_patch(Wedge((cx, cy - 3.4 * s), 4.0 * s, 0, 180, fc=PALE, ec=NAVY, lw=.9, zorder=z))


def ic_db(cx, cy, s=1, fc=PALE, top='#e8f2fc', ec=NAVY, z=6):
    w, hh = 4.2 * s, 3.2 * s
    ax.add_patch(Ellipse((cx, cy - hh), 2 * w, 2.4 * s, fc=fc, ec=ec, lw=1.0, zorder=z))
    ax.add_patch(Rectangle((cx - w, cy - hh), 2 * w, 2 * hh, fc=fc, ec='none', zorder=z + .1))
    for xx in (cx - w, cx + w): ax.plot([xx, xx], [cy - hh, cy + hh], color=ec, lw=1.0, zorder=z + .2)
    for yy in (cy - hh / 3, cy + hh / 3):
        ax.add_patch(matplotlib.patches.Arc((cx, yy), 2 * w, 2.4 * s, theta1=180, theta2=360, ec=ec, lw=.6, zorder=z + .2))
    ax.add_patch(Ellipse((cx, cy + hh), 2 * w, 2.4 * s, fc=top, ec=ec, lw=1.0, zorder=z + .3))


def ic_server(cx, cy, s=1, z=6, fc=PALE):
    for k in range(3):
        y = cy - 3.6 * s + k * 2.6 * s
        ax.add_patch(FancyBboxPatch((cx - 4.4 * s, y), 8.8 * s, 2.1 * s, boxstyle=f'round,pad=0,rounding_size={.4 * s}', fc=fc, ec=NAVY, lw=.9, zorder=z))
        ax.add_patch(Circle((cx + 3.1 * s, y + 1.05 * s), .38 * s, fc=NAVY, ec='none', zorder=z + .1))
        ax.plot([cx - 3.4 * s, cx + .6 * s], [y + 1.05 * s] * 2, color=NAVY, lw=.6, zorder=z + .1)


def ic_chain(cx, cy, s=1, z=6):
    for k in range(3):
        x = cx - 5.0 * s + k * 3.7 * s
        ax.add_patch(FancyBboxPatch((x, cy + .8 * s), 2.6 * s, 2.6 * s, boxstyle=f'round,pad=0,rounding_size={.5 * s}', fc=PALE, ec=NAVY, lw=.9, zorder=z))
        if k < 2: ax.plot([x + 2.6 * s, x + 3.7 * s], [cy + 2.1 * s] * 2, color=NAVY, lw=.9, zorder=z)
    P = [(-3.6, -2.4), (0, -3.4), (3.6, -2.2)]
    ax.plot([cx + p[0] * s for p in P], [cy + p[1] * s for p in P], color='#666666', lw=.7, zorder=z)
    for i, (dx, dy) in enumerate(P): node(cx + dx * s, cy + dy * s, ORANGE if i == 1 else BLUE, r=.9 * s, z=z + .1)


def ic_idx(cx, cy, s=1, z=6):
    for k in range(5):
        ax.add_patch(Rectangle((cx - 5 * s + k * 2.2 * s, cy - 3.0 * s), 1.6 * s, (1.6 + k * 1.2) * s, fc=NAVY if k == 4 else MID, ec='none', zorder=z))
    arrow((cx - 5.4 * s, cy - 3.7 * s), (cx + 5.4 * s, cy - 3.7 * s), color='#666666', lw=.7, ms=4, z=z)


def ic_mat(cx, cy, s=1, z=6):
    r = np.random.RandomState(5)
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((cx - 4.4 * s + j * 3.0 * s, cy - 4.0 * s + i * 2.8 * s), 2.6 * s, 2.4 * s, fc=plt.cm.Blues(.2 + .6 * r.rand()), ec='none', zorder=z))


def ic_net(cx, cy, s=1, z=6):
    L = [(-3.6, 2), (0, 3), (3.6, 2)]
    P = [[(cx + x * s, cy + (k - (n - 1) / 2) * 3.0 * s) for k in range(n)] for x, n in L]
    for A, B in zip(P[:-1], P[1:]):
        for a in A:
            for b in B: ax.plot([a[0], b[0]], [a[1], b[1]], color='#777777', lw=.4, zorder=z - .5)
    for Lr in P:
        for (x, y) in Lr: ax.add_patch(Circle((x, y), .9 * s, fc='white', ec=DNAVY, lw=.8, zorder=z + .5))


def ic_search(cx, cy, s=1, z=6, labels=False):
    """mini temporal search: seed, admissible chain (band), decoys, rejected edge, time axis"""
    X = lambda dx: cx + dx * s
    Y = lambda dy: cy + dy * s
    seed = (X(-9), Y(0)); ch = [(X(-3.5), Y(5)), (X(1.5), Y(5)), (X(6.5), Y(5))]; dc = [(X(-3.5), Y(0)), (X(1.5), Y(0)), (X(6.5), Y(0))]
    pr = [(X(-3.5), Y(-5)), (X(1.5), Y(-5))]; gh = (X(6.5), Y(-5))
    ax.add_patch(FancyBboxPatch((X(-6), Y(2.6)), 15.4 * s, 4.8 * s, boxstyle=f'round,pad=0,rounding_size={2.2 * s}', fc=LIGHT, ec=BLUE, lw=.8, ls=(0, (2, 2)), zorder=z - .5))
    def lk(p, q, c, lw, ls='-'): arrow(p, q, color=c, lw=lw, ls=ls, sa=2.6 * s, sb=2.7 * s, ms=4.5, z=z)
    lk(seed, ch[0], BLUE, 1.8); lk(ch[0], ch[1], BLUE, 1.8); lk(ch[1], ch[2], BLUE, 1.8)
    for a, b in [(seed, dc[0]), (dc[0], dc[1]), (dc[1], dc[2])]: lk(a, b, MID, .8, (0, (1.3, 1.5)))
    lk(seed, pr[0], '#9a9a9a', .8); lk(pr[0], pr[1], '#9a9a9a', .8); lk(pr[1], gh, ORANGE, .9, (0, (2, 1.6)))
    node(*seed, ORANGE, r=1.9 * s, z=z + 1)
    node(*ch[0], BLUE, r=1.35 * s, z=z + 1); ax.add_patch(Circle(ch[1], 1.35 * s, fc='white', ec=BLUE, lw=1.4, zorder=z + 1)); node(*ch[2], BLUE, r=1.35 * s, z=z + 1)
    for p in dc: diamond(*p, MID, 1.5 * s, z=z + 1)
    for p in pr: node(*p, '#d0d0d0', ec='#9a9a9a', r=1.15 * s, z=z + 1)
    ax.add_patch(Circle(gh, 1.25 * s, fc='white', ec='#9a9a9a', lw=.8, zorder=z + 1)); cross(*gh, s=.75 * s, lw=1.2, z=z + 2)
    arrow((X(-11), Y(-8.6)), (X(10.5), Y(-8.6)), color=INK, lw=1.0, ms=4.5, z=z)
    if labels:
        lab(X(1.5), Y(9.2), r'$r\!\approx\!0$ kept', color=BLUE)
        lab(X(10.5), Y(-11.2), 'time', ha='right', style='italic')


def ic_score(cx, cy, s=1, z=6, letters=True):
    for i, (wv, lb, c) in enumerate(zip([0, .41, .45, .05, .09], 'ITBRC', ['#9a9a9a', BLUE, MID, ORANGE, NAVY])):
        bx = cx - 6.6 * s + i * 2.9 * s
        ax.add_patch(Rectangle((bx, cy - 2.6 * s), 2.0 * s, (max(wv, .012) * 14 + .1) * s, fc=c, ec='none', zorder=z))
        if letters: lab(bx + 1.0 * s, cy - 4.6 * s, lb, style='italic', size=6.6 if s < 1 else FS)
    ax.plot([cx - 7.2 * s, cx + 7.0 * s], [cy - 2.6 * s] * 2, color='#666666', lw=.6, zorder=z - .1)


def ic_repair(cx, cy, s=1, z=6):
    chips = [(BLUE, LIGHT, 'v'), (ORANGE, '#fde6d8', 'r'), (ORANGE, '#fde6d8', 'c'), ('#9a9a9a', '#f1f1f1', 'g')]
    for i, (ec_, fc_, kind) in enumerate(chips):
        x = cx - 11.2 * s + i * 6.2 * s
        ax.add_patch(FancyBboxPatch((x, cy - 2.2 * s), 4.2 * s, 4.4 * s, boxstyle=f'round,pad=0,rounding_size={.8 * s}', fc=fc_, ec=ec_, lw=1.2,
                                    ls='-' if kind != 'g' else (0, (2, 1.5)), zorder=z))
        if i < 3: arrow((x + 4.3 * s, cy), (x + 6.1 * s, cy), lw=.7, ms=3.5, z=z)
        if kind == 'v': check(x + 2.1 * s, cy, s=.7 * s, lw=1.2, z=z + 2)
        if kind == 'r': lab(x + 2.1 * s, cy, '\u21bb', size=8.5 * min(1, s + .15), color=ORANGE, z=z + 2)
        if kind == 'c': lab(x + 2.1 * s, cy, '\u2702', size=8.5 * min(1, s + .15), color=ORANGE, z=z + 2)


def ic_bucket(cx, cy, s=1, z=6, cards=True):
    b0, b1, y0, y1 = cx - 6.5 * s, cx + 4.5 * s, cy - 6 * s, cy + 5 * s
    if cards: b0, b1 = b0 - 2 * s, b1 - 4 * s
    ax.add_patch(Polygon([(b0, y1), (b0 + 1.8 * s, y0), (b1 - 1.8 * s, y0), (b1, y1)], fc='white', ec=INK, lw=1.4, zorder=z))
    yy = y0 + .7 * s; m = (b0 + b1) / 2
    for w_, c in [(6.0, PALE), (4.6, MID), (6.4, PALE)]:
        ax.add_patch(Rectangle((m - w_ * s / 2, yy), w_ * s, 2.4 * s, fc=c, ec='white', lw=.6, zorder=z + .5)); yy += 2.8 * s
    ax.plot([b0 - 1.4 * s, b1 + 1.4 * s], [y1 + 1.0 * s] * 2, color=ORANGE, lw=1.3, ls=(0, (1.2, 1.4)), zorder=z + 1)
    lab(b1 + 2.4 * s, y1 + 1.2 * s, '$L$', color=ORANGE, size=7.2)
    if cards:
        for k, ok in enumerate([True, True, False]):
            yc = cy + 2.0 * s - k * 3.6 * s
            ax.add_patch(FancyBboxPatch((cx + 3.2 * s, yc - 1.3 * s), 5.6 * s, 2.6 * s, boxstyle=f'round,pad=0,rounding_size={.5 * s}',
                                        fc=LIGHT if ok else '#f4f4f4', ec=NAVY if ok else '#aaaaaa', lw=.9, ls='-' if ok else (0, (2, 1.5)), zorder=z))
        cross(cx + 6.0 * s, cy + 2.0 * s - 7.2 * s, s=.6 * s, lw=1.1, z=z + 1)


def ic_llm(cx, cy, s=1, z=6):
    ax.add_patch(Polygon([(cx - 4.4 * s, cy - 3.6 * s), (cx - 4.4 * s, cy + 3.6 * s), (cx + 4.4 * s, cy + 2.4 * s), (cx + 4.4 * s, cy - 2.4 * s)],
                         closed=True, fc='#fde6d8', ec=ORANGE, lw=1.3, ls=(0, (3, 1.5)), zorder=z))


def ic_claims(cx, cy, s=1, z=6, w=None, names=('transfer', 'order', 'label', 'intent'), size=FS):
    w = w or 22 * s; n = len(names); pitch = 3.9 * s
    for i, nm in enumerate(names):
        yc = cy + (n - 1) / 2 * pitch - i * pitch
        det = nm not in ('label', 'intent')
        rbox(cx - w / 2, yc - 1.55 * s, w, 3.1 * s, r=.8 * s, ec=NAVY, fc=LIGHT if det else '#f4f8fd', ls='-' if det else (0, (2, 1.4)), lw=1.0, z=z, sh=0)
        lab(cx - w / 2 + 1.4 * s, yc, nm, ha='left', z=z + 2, size=size)
        xm = cx + w / 2 - 2.6 * s
        if det: check(xm, yc, s=.75 * s, lw=1.4, z=z + 2)
        elif nm == 'label': halfdisc(xm, yc, r=1.0 * s, z=z + 2)
        else: cross(xm, yc, s=.75 * s, lw=1.4, z=z + 2)


def ic_outcomes(cx, cy, s=1, z=6, labels=True, gap=9.0):
    for k, (c, gl, t_) in enumerate([(NAVY, 'ok', 'release'), (ORANGE, 'half', 'qualify'), (ORANGE, 'no', 'withhold')]):
        xc = cx + (k - 1) * gap * s
        ax.add_patch(Circle((xc, cy + 1.6 * s), 2.0 * s, fc=c, ec='none', alpha=.18, zorder=z)); ax.add_patch(Circle((xc, cy + 1.6 * s), 2.0 * s, fc='none', ec=c, lw=1.2, zorder=z + .1))
        if gl == 'ok': check(xc, cy + 1.6 * s, s=.75 * s, lw=1.4, z=z + 2)
        elif gl == 'half': halfdisc(xc, cy + 1.6 * s, r=1.05 * s, z=z + 2)
        else: cross(xc, cy + 1.6 * s, s=.75 * s, lw=1.4, z=z + 2)
        if labels: lab(xc, cy - 2.6 * s, t_, z=z + 2)


def ic_doc(cx, cy, s=1, z=6):
    dx, dy0 = cx - 3.0 * s, cy - 4.2 * s
    D = [(dx, dy0), (dx + 6.0 * s, dy0), (dx + 6.0 * s, dy0 + 6.4 * s), (dx + 4.0 * s, dy0 + 8.4 * s), (dx, dy0 + 8.4 * s)]
    ax.add_patch(Polygon(D, closed=True, fc='white', ec=INK, lw=1.2, zorder=z))
    ax.plot([dx + 4 * s, dx + 4 * s, dx + 6 * s], [dy0 + 8.4 * s, dy0 + 6.4 * s, dy0 + 6.4 * s], color=INK, lw=.8, zorder=z + .1)
    for k in range(3): ax.plot([dx + 1.0 * s, dx + 4.0 * s], [dy0 + (5.0 - k * 1.5) * s] * 2, color='#777777', lw=.7, zorder=z + .1)
    check(dx + 4.0 * s, dy0 + 1.7 * s, s=.8 * s, lw=1.3, z=z + 2)


def ic_shield(cx, cy, s=1, z=6):
    P = [(cx, cy + 4.6 * s), (cx + 4.0 * s, cy + 2.8 * s), (cx + 3.4 * s, cy - 1.6 * s), (cx, cy - 4.8 * s), (cx - 3.4 * s, cy - 1.6 * s), (cx - 4.0 * s, cy + 2.8 * s)]
    ax.add_patch(Polygon(P, closed=True, fc=NAVY, ec=DNAVY, lw=1.0, zorder=z))
    check(cx - .2 * s, cy + .2 * s, s=1.5 * s, color='white', lw=2.2, z=z + 1)

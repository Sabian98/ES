"""
make_toc_e.py: a more conceptual TOC graphic (option E), drawn to the same ACS rules as option D (original artwork,
no numbers, labels only at 7 to 8 pt Arial, 3.25 x 1.75 in, flat colours, colour never the only channel).

The idea in one picture: the same beads threaded in a new order (blocky charges against mixed charges) make a chain
compact or extended. Who tells the two chains apart? A model pretrained on evolution sees them as nearly the same
(the shapes differ only part of the way, "approximately equal"), a model pretrained on simulations sees the full
difference ("not equal"). That is the paper's finding, frozen evolutionary encoders follow about half of what
rearranging charges does and simulation-pretrained encoders follow all of it, said without any number.
Run with env openmpipi:   python make_toc_e.py
"""
import os

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

import make_figures as mf
import make_toc_d as d
from make_figures import C, LINE, plt

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = d.W, d.H
INK, MUT = d.INK, d.MUT
BLUE, CORAL, NEUTRAL = d.BLUE, d.CORAL, d.NEUTRAL
FS_LAB, FS_HEAD = 7.6, 7.4
BLOCKY = list("BBBBB" "NN" "RRRRR" "NN")                      # 14 beads, 5 positive, 5 negative, 4 neutral
MIXED = list(np.random.default_rng(3).permutation(BLOCKY))     # the same beads, shuffled


def bead_shape(f, n=14, spacing=0.046, b=0.0125):
    """Bead positions for a chain that is coiled (f = 0), half unwound (f = 0.5) or extended (f = 1): the first
    (1 - f) of the beads sit on a tight spiral and the rest leave it tangentially as a gently waving tail, so every
    state has the same beads at the same spacing."""
    th = np.linspace(0, 8 * np.pi, 6000)
    s = b / 2 * (th * np.sqrt(1 + th ** 2) + np.arcsinh(th))          # arclength of the Archimedean spiral r = b * theta
    n_coil = int(round((1 - f) * n))
    pts = [(b * q * np.cos(q), b * q * np.sin(q)) for q in np.interp(np.arange(n_coil) * spacing, s, th)]
    if n_coil:
        q = np.interp((n_coil - 1) * spacing, s, th)
        dx, dy = b * np.cos(q) - b * q * np.sin(q), b * np.sin(q) + b * q * np.cos(q)
        norm = np.hypot(dx, dy)
        tx, ty = dx / norm, dy / norm
        x0, y0 = pts[-1]
    else:
        tx, ty, x0, y0 = 1.0, 0.0, -spacing, 0.0
    for j in range(1, n - n_coil + 1):
        w = 0.011 * np.sin(1.25 * j)
        pts.append((x0 + tx * j * spacing - ty * w, y0 + ty * j * spacing + tx * w))
    pts = np.array(pts)
    if 0 < n_coil < n:                  # turn the half-unwound chain so that its tail points to the right
        v = pts[-1] - pts[n_coil - 1]
        a = -np.arctan2(v[1], v[0])
        pts = pts @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return pts


def small_chain(ax, xy, pattern, r=0.021):
    ax.plot(xy[:, 0], xy[:, 1], color="#9E9E9E", lw=0.8, zorder=2, solid_capstyle="round")
    for (xi, yi), p in zip(xy, pattern):
        col = {"B": BLUE, "R": CORAL, "N": NEUTRAL}[p]
        ax.add_patch(Circle((xi, yi), r, facecolor=col, edgecolor="#6F6F6F" if p == "N" else LINE[col], lw=0.45,
                            zorder=3))


def placed(xy, left, yc):
    """Shift a bead shape so its left edge is at `left` and its vertical middle at `yc`."""
    return xy + np.array([left - xy[:, 0].min(), yc - (xy[:, 1].max() + xy[:, 1].min()) / 2])


def necklace(ax, x0, y, pattern, step=0.066, r=0.027):
    xs = x0 + step * np.arange(len(pattern))
    ax.plot([xs[0], xs[-1]], [y, y], color="#9E9E9E", lw=0.8, zorder=2)
    for xi, p in zip(xs, pattern):
        col = {"B": BLUE, "R": CORAL, "N": NEUTRAL}[p]
        ax.add_patch(Circle((xi, y), r, facecolor=col, edgecolor="#6F6F6F" if p == "N" else LINE[col], lw=0.5,
                            zorder=3))


def sign_approx(ax, x, y, col="#333333"):
    t = np.linspace(-0.07, 0.07, 40)
    for dy in (0.028, -0.028):
        ax.plot(x + t, y + dy + 0.018 * np.sin(2 * np.pi * (t + 0.07) / 0.14 * 1.5), color=col, lw=1.3,
                solid_capstyle="round", zorder=3)


def sign_unequal(ax, x, y, col="#333333"):
    for dy in (0.03, -0.03):
        ax.plot([x - 0.07, x + 0.07], [y + dy, y + dy], color=col, lw=1.3, solid_capstyle="round", zorder=3)
    ax.plot([x - 0.045, x + 0.045], [y - 0.075, y + 0.075], color=col, lw=1.3, solid_capstyle="round", zorder=3)


def main():
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ---- left: the same beads in two orders ----
    d.card(ax, 0.04, 0.05, 1.0, 1.65)
    ax.text(0.54, 1.60, "Same beads", fontsize=FS_HEAD, fontweight="bold", ha="center", va="center")
    ax.text(0.54, 1.46, "Different order", fontsize=FS_HEAD, fontweight="bold", ha="center", va="center")
    for y, lab, pat in ((1.10, "Blocky", BLOCKY), (0.68, "Mixed", MIXED)):
        ax.text(0.09, y + 0.13, lab, fontsize=FS_LAB, ha="left", va="center", color=INK)
        necklace(ax, 0.11, y, pat, step=0.058, r=0.024)
    for ky, kc, lab, word in ((0.34, BLUE, "+", "Positive"), (0.19, CORAL, "\N{MINUS SIGN}", "Negative")):
        ax.add_patch(Circle((0.13, ky), 0.03, facecolor=kc, edgecolor=LINE[kc], lw=0.5))
        ax.text(0.13, ky, lab, fontsize=6.0, ha="center", va="center", color="white", fontweight="bold")
        ax.text(0.19, ky, word, fontsize=6.8, ha="left", va="center", color=MUT)

    # ---- right: who tells the two chains apart ----
    d.card(ax, 1.25, 0.05, 1.96, 1.65)
    ax.text(2.23, 1.57, "Who tells them apart?", fontsize=FS_HEAD, fontweight="bold", ha="center", va="center")
    ax.plot([1.35, 3.11], [0.80, 0.80], color="#E1E0DB", lw=0.6, zorder=1)
    for yv in (1.10, 0.46):                                         # the fork from the beads to the two viewers
        ax.add_patch(FancyArrowPatch((1.05, 0.90), (1.25, yv), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=MUT,
                                     zorder=2, shrinkA=0, shrinkB=0))

    rows = [("Evolution", C["esm2"], 0.5, 1.10, "evo"),       # follows about half of the change in size
            ("Simulation", C["geograph"], 1.0, 0.46, "sim")]   # follows all of it
    for lab, col, f, yv, kind in rows:
        if kind == "evo":
            d.glyph_tree(ax, 1.58, yv + 0.12, col)
        else:
            d.glyph_wave(ax, 1.58, yv + 0.07, col)
        ax.text(1.58, yv - 0.15, lab, fontsize=FS_LAB, ha="center", va="center", color=INK)
        small_chain(ax, placed(bead_shape(0.0), 1.90, yv), BLOCKY)
        small_chain(ax, placed(bead_shape(f), 2.53, yv), MIXED)
        (sign_approx if kind == "evo" else sign_unequal)(ax, 2.30, yv)

    mf.capitalize_labels(fig)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600}), ("tif", {"dpi": 300})):
        fig.savefig(os.path.join(HERE, f"toc_e.{ext}"), facecolor="white", **kw)
    plt.close(fig)
    print("wrote toc_e")


if __name__ == "__main__":
    main()

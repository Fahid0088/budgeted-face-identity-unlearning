"""Method-architecture and repair-mechanism diagrams for the Assignment 3 paper.

    python Project_Core/scripts/phase8_method_diagrams.py

The visual style follows the group's hand-drawn reference diagrams (Technical_Research_Paper/Figures/diag1-3):
- rounded dark and sand panels with title pills;
- an embedding-space card with axes and clusters of person glyphs;
- brown loss cards with cream title pills;
- feedback loops along the bottom.

Unlike the references, these drawings:
- use only the nine palette colours of Project_Core/configs/theme.json, on a white canvas;
- use schematic glyphs instead of clip-art faces;
- show the method that was actually tested: FaceNet with 512-D embeddings and the random anchor sets
  B25 / P25 / B3R. They do not show the damage-guided allocation, which failed (H5).

The revised Assignment 3 rules allow AI help for architecture diagrams, but not for result graphs. Glyph
positions in the mechanism figure are schematic, not data. The few numbers printed in it are quoted from the
Phase 7 results (shared_shift_test.csv and exploratory_contrasts.csv) named in the paper.
"""

import json
import shutil

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

from face_unlearning.artifacts import Run
from face_unlearning.paths import ROOT

THEME = json.loads((ROOT / "Project_Core/configs/theme.json").read_text(encoding="utf-8"))
SLATE, OLIVE, TAUPE, SAND, UMBER, TAN, CREAM, ORANGE, RED = THEME["palette"]
WHITE = "#FFFFFF"
PT = 8.0
PAPER_FIGURES = ROOT / "Technical_Research_Paper/paper/figures"


# ---------------------------------------------------------------- drawing helpers (inch coordinates)
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)
    return fig, ax


def panel(ax, x, y, w, h, face, edge=None, ls="-", lw=0.0, r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=face,
                                edgecolor=edge or face, linewidth=lw, linestyle=ls))


def pill(ax, x, y, w, h, text, face, color, size=PT + 0.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", facecolor=face,
                                edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal")


def text(ax, x, y, s, color, size=PT, bold=False, ha="center", va="center"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, fontweight="bold" if bold else "normal",
            linespacing=1.2)


def arrow(ax, p, q, color=SLATE, ls="-", lw=1.1, rad=0.0, head=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, linewidth=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=SLATE, lw=1.1, ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round")


def person(ax, x, y, s, color, ghost=False, alpha=1.0):
    """Schematic person glyph: head circle on a half-disc body; (x, y) is the base centre, s the height."""
    kw = dict(facecolor="none", edgecolor=color, linewidth=1.0, linestyle=(0, (1.5, 1))) if ghost else dict(
        facecolor=color, edgecolor=color, linewidth=0.3, alpha=alpha)
    ax.add_patch(Wedge((x, y), 0.42 * s, 0, 180, **kw))
    ax.add_patch(Circle((x, y + 0.66 * s), 0.22 * s, **kw))


def cluster(ax, cx, cy, color, seed, n=6, spread=0.07, s=0.11, ghost=False):
    rng = np.random.default_rng(seed)
    pts = rng.normal(0, spread, size=(n, 2))
    for dx, dy in sorted(pts, key=lambda p: -p[1]):
        person(ax, cx + dx, cy + dy, s, color, ghost=ghost)
    return pts


def scatter_people(ax, x, y, w, h, color, seed, n=7, s=0.11):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        person(ax, x + rng.uniform(0.06, w - 0.06), y + rng.uniform(0.04, h - 0.16), s, color)


def network(ax, cx, cy, w, h, node, edge, layers=(3, 4, 2), r=0.045):
    xs = np.linspace(cx - w / 2, cx + w / 2, len(layers))
    pos = [[(x, y) for y in np.linspace(cy - h / 2 * (k - 1) / 3, cy + h / 2 * (k - 1) / 3, k)]
           for x, k in zip(xs, layers)]
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                line(ax, [p[0], q[0]], [p[1], q[1]], color=edge, lw=0.6)
    for layer in pos:
        for p in layer:
            ax.add_patch(Circle(p, r, facecolor=node, edgecolor=edge, linewidth=0.6))


def cards(ax, x, y, w, h, glyph, back1=TAUPE, back2=SAND):
    """A stack of three photo cards; the top card shows one person glyph (no real face)."""
    for k, face in ((2, back1), (1, back2)):
        ax.add_patch(Rectangle((x - 0.06 * k, y - 0.05 * k), w, h, facecolor=face, edgecolor=SLATE, linewidth=0.5))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=CREAM, edgecolor=SLATE, linewidth=0.6))
    person(ax, x + w / 2, y + 0.08 * h, 0.62 * h, glyph)


def space(ax, x, y, w, h):
    """Embedding-space card: cream face with two axis arrows."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", facecolor=CREAM,
                                edgecolor="none"))
    arrow(ax, (x + 0.07, y + 0.07), (x + w - 0.05, y + 0.07), lw=0.8, head=6)
    arrow(ax, (x + 0.07, y + 0.07), (x + 0.07, y + h - 0.05), lw=0.8, head=6)


def save(fig, run, name):
    for suffix, kw in ((".png", {"dpi": 400}), (".pdf", {}), (".svg", {})):
        path = run.path / "plots" / f"{name}{suffix}"
        fig.savefig(path, facecolor=WHITE, **kw)
        if suffix != ".svg":
            shutil.copy2(path, PAPER_FIGURES / path.name)
    plt.close(fig)
    print("diagram", name, flush=True)


# ---------------------------------------------------------------- figure 1: method architecture
def method_architecture(run):
    W, H = 7.16, 4.85
    fig, ax = canvas(W, H)

    # (a) Stage 1: train the original model once
    ya, ha = 3.0, 1.5
    text(ax, 0.03, ya + ha + 0.17, "(a) Stage 1: train the original face model (once)", SLATE, size=PT + 1,
         bold=True, ha="left")
    xs = [0.03, 1.8, 3.57, 5.7]
    ws = [1.5, 1.5, 1.86, 1.43]
    panel(ax, xs[0], ya, ws[0], ha, OLIVE)
    pill(ax, xs[0] + 0.1, ya + ha - 0.34, ws[0] - 0.2, 0.25, "Face dataset", SAND, SLATE)
    cards(ax, xs[0] + 0.55, ya + 0.5, 0.42, 0.48, SLATE)
    text(ax, xs[0] + ws[0] / 2, ya + 0.2, "100 CelebA identities\n16 / 8 / 4 train images", CREAM)

    panel(ax, xs[1], ya, ws[1], ha, SAND)
    pill(ax, xs[1] + 0.06, ya + ha - 0.34, ws[1] - 0.12, 0.25, "Embedding network", OLIVE, CREAM, size=PT)
    network(ax, xs[1] + ws[1] / 2, ya + 0.75, 0.8, 0.5, CREAM, OLIVE)
    text(ax, xs[1] + ws[1] / 2, ya + 0.22, "FaceNet (Inception-\nResNet-V1, VGGFace2)", SLATE)

    panel(ax, xs[2], ya, ws[2], ha, OLIVE)
    pill(ax, xs[2] + 0.1, ya + ha - 0.34, ws[2] - 0.2, 0.25, "512-D embedding space", SAND, SLATE)
    space(ax, xs[2] + 0.1, ya + 0.1, ws[2] - 0.2, 1.0)
    for (cx, cy, color, label, seed, side) in ((xs[2] + 0.42, ya + 0.75, SLATE, "ID A", 1, 1),
                                               (xs[2] + 1.42, ya + 0.75, UMBER, "ID B", 2, -1),
                                               (xs[2] + 0.62, ya + 0.36, ORANGE, "Target", 3, 1)):
        cluster(ax, cx, cy, color, seed, n=4, spread=0.055, s=0.09)
        text(ax, cx + side * 0.17, cy + 0.04, label, SLATE, size=PT, bold=True, ha="left" if side > 0 else "right")

    panel(ax, xs[3], ya, ws[3], ha, SAND)
    pill(ax, xs[3] + 0.1, ya + ha - 0.34, ws[3] - 0.2, 0.25, "CosFace head", OLIVE, CREAM)
    network(ax, xs[3] + ws[3] / 2, ya + 0.75, 0.7, 0.5, CREAM, OLIVE, layers=(4, 4, 3))
    text(ax, xs[3] + ws[3] / 2, ya + 0.22, "identity logits\nmargin 0.2, scale 32", SLATE)

    for i in range(3):
        arrow(ax, (xs[i] + ws[i] + 0.02, ya + ha / 2), (xs[i + 1] - 0.02, ya + ha / 2))
    yl = ya - 0.2
    line(ax, [xs[3] + ws[3] / 2] * 2, [ya, yl])
    line(ax, [xs[3] + ws[3] / 2, xs[1] + ws[1] / 2], [yl, yl])
    arrow(ax, (xs[1] + ws[1] / 2, yl), (xs[1] + ws[1] / 2, ya - 0.01))
    text(ax, xs[3] + ws[3] / 2 - 0.08, yl + 0.09, "CosFace loss", SLATE, bold=True, ha="right")
    text(ax, xs[1] + ws[1] / 2 + 0.1, yl + 0.09, "update all weights (12 epochs)", SLATE, bold=True, ha="left")

    # (b) Stage 2: one erasure request, forgetting with budgeted anchor repair
    yb, hb = 0.62, 1.78
    text(ax, 0.03, yb + hb + 0.17, "(b) Stage 2: forget one identity with budgeted anchor repair (per request)",
         SLATE, size=PT + 1, bold=True, ha="left")
    xs = [0.03, 1.83, 3.55, 5.62]
    ws = [1.57, 1.5, 1.85, 1.51]

    panel(ax, xs[0], yb, ws[0], hb, OLIVE)
    pill(ax, xs[0] + 0.1, yb + hb - 0.34, ws[0] - 0.2, 0.25, "Request inputs", SAND, SLATE)
    cards(ax, xs[0] + 0.2, yb + 0.92, 0.34, 0.4, ORANGE)
    text(ax, xs[0] + 0.66, yb + 1.12, "Forget set $\\mathcal{F}$\nall $n$ target\nimages", CREAM, ha="left")
    cards(ax, xs[0] + 0.2, yb + 0.22, 0.34, 0.4, TAUPE)
    text(ax, xs[0] + 0.66, yb + 0.42, "Anchors $\\mathcal{A}$:\nB25, P25 or\nB3R", CREAM, ha="left")

    panel(ax, xs[1], yb, ws[1], hb, SAND)
    pill(ax, xs[1] + 0.1, yb + hb - 0.34, ws[1] - 0.2, 0.25, "Model copies", OLIVE, CREAM)
    network(ax, xs[1] + 0.36, yb + 1.05, 0.5, 0.38, CREAM, OLIVE)
    text(ax, xs[1] + 0.7, yb + 1.05, "$\\theta$: updated", SLATE, bold=True, ha="left")
    network(ax, xs[1] + 0.36, yb + 0.38, 0.5, 0.38, SAND, TAUPE)
    text(ax, xs[1] + 0.7, yb + 0.4, "$\\theta_0$: Original,\nfrozen", SLATE,
         ha="left")

    panel(ax, xs[2], yb, ws[2], hb, OLIVE)
    pill(ax, xs[2] + 0.1, yb + hb - 0.34, ws[2] - 0.2, 0.25, "Embedding space (after)", SAND, SLATE, size=PT)
    sx, sy, sw, sh = xs[2] + 0.1, yb + 0.1, ws[2] - 0.2, 1.3
    space(ax, sx, sy, sw, sh)
    for px, py in ((0.25, 0.6), (0.8, 0.52), (1.38, 0.62), (0.62, 1.15), (1.05, 0.95), (0.95, 0.42)):
        person(ax, sx + px, sy + py, 0.09, ORANGE)
    for cx, cy, color, seed in ((sx + 0.38, sy + 1.0, SLATE, 1), (sx + 1.3, sy + 1.02, UMBER, 2)):
        cluster(ax, cx + 0.02, cy - 0.04, color, seed, n=4, spread=0.05, s=0.09)
        ax.add_patch(Circle((cx, cy + 0.02), 0.19, facecolor="none", edgecolor=TAUPE, linewidth=0.9,
                            linestyle=":"))
    text(ax, sx + sw / 2 + 0.03, sy + 0.2, "target scattered; others\nheld near original (dotted)", SLATE,
         ha="center")

    lb = [(xs[3], yb + 0.95, "Forget loss", "HardDisp (Eq. 2):\npush target apart"),
          (xs[3], yb, "Anchor loss", "Eq. 4: keep $\\hat f_\\theta(\\mathcal{A})$\nnear $\\hat f_{\\theta_0}(\\mathcal{A})$")]
    for x, y, title, body in lb:
        panel(ax, x, y, ws[3], 0.83, UMBER, r=0.1)
        pill(ax, x + 0.1, y + 0.55, ws[3] - 0.2, 0.22, title, CREAM, UMBER, size=PT)
        text(ax, x + ws[3] / 2, y + 0.27, body, CREAM)

    arrow(ax, (xs[0] + ws[0] + 0.02, yb + 1.12), (xs[1] - 0.02, yb + 1.12))
    arrow(ax, (xs[0] + ws[0] + 0.02, yb + 0.42), (xs[1] - 0.02, yb + 0.42))
    arrow(ax, (xs[1] + ws[1] + 0.02, yb + 1.05), (xs[2] - 0.02, yb + 1.05))
    arrow(ax, (xs[2] + ws[2] + 0.02, yb + 1.3), (xs[3] - 0.02, yb + 1.3))
    arrow(ax, (xs[2] + ws[2] + 0.02, yb + 0.5), (xs[3] - 0.02, yb + 0.5))

    # combine node and update loop
    cx, cy = xs[3] + ws[3] / 2, 0.27
    line(ax, [cx, cx], [yb, cy + 0.12])
    ax.add_patch(Circle((cx, cy), 0.12, facecolor=CREAM, edgecolor=SLATE, linewidth=1.0))
    text(ax, cx, cy + 0.005, "+", SLATE, size=PT + 4, bold=True)
    line(ax, [xs[3] + ws[3], W - 0.02, W - 0.02, cx + 0.12], [yb + 1.37, yb + 1.37, cy, cy])
    line(ax, [cx - 0.12, xs[1] + ws[1] / 2], [cy, cy])
    arrow(ax, (xs[1] + ws[1] / 2, cy), (xs[1] + ws[1] / 2, yb - 0.01))
    text(ax, cx - 0.2, cy + 0.12, "$\\mathcal{L}=\\mathcal{L}_{HD}+\\gamma\\,\\mathcal{L}_{A}$,"
         "  $\\gamma\\in\\{0.01, 0.1, 1\\}$", SLATE, ha="right", bold=True)
    text(ax, xs[1] + ws[1] / 2 + 0.1, cy - 0.12, "update $\\theta$: 20 pilot + 480 joint updates", SLATE,
         ha="left", bold=True)
    save(fig, run, "d4_method_architecture")


# ---------------------------------------------------------------- figure 2: how anchor repair works
def repair_mechanism(run):
    W, H = 7.16, 2.75
    fig, ax = canvas(W, H)
    w, gap = 1.66, 0.17
    titles = ["1  Original model", "2  After forgetting", "3  After anchor repair", "4  Cached old gallery"]
    notes = ["Identities form\ntight clusters", "Target scattered; others\nshift together (71%\nshared, cos 0.80)",
             "Anchors undo the shift\n(cos 0.965); target\nstays scattered", "Old gallery kept:\ntarget found again\n(+0.13 forgotten mAP)"]
    shift = np.array([0.22, -0.2])
    base = {"A": (0.36, 1.15, SLATE, 1), "B": (1.12, 1.17, UMBER, 2), "C": (0.38, 0.5, TAUPE, 4)}
    scattered = [(0.95, 1.42), (0.2, 0.85), (1.32, 0.62), (0.86, 0.72), (1.08, 0.24), (0.16, 1.44)]
    for k in range(4):
        x = k * (w + gap) + 0.01
        warn = k == 3
        panel(ax, x, 0.02, w, H - 0.04, UMBER if warn else OLIVE, edge=RED if warn else None, lw=1.6 if warn else 0)
        pill(ax, x + 0.08, H - 0.36, w - 0.16, 0.25, titles[k], SAND, SLATE, size=PT)
        sx, sy, sw, sh = x + 0.08, 0.7, w - 0.16, 1.62
        space(ax, sx, sy, sw, sh)
        text(ax, x + w / 2, 0.36, notes[k], CREAM, size=PT)
        for name, (cx, cy, color, seed) in base.items():
            px, py = sx + cx, sy + cy
            if k in (0, 3):
                cluster(ax, px, py, color, seed, n=4, spread=0.05, s=0.09)
                continue
            ax.add_patch(Circle((px, py + 0.04), 0.17, facecolor="none", edgecolor=TAUPE, linewidth=0.9,
                                linestyle=":"))
            if k == 1:  # every retained identity moves by the same vector
                cluster(ax, px + shift[0], py + shift[1], color, seed, n=4, spread=0.05, s=0.09)
                arrow(ax, (px, py + 0.04), (px + 0.8 * shift[0], py + 0.04 + 0.8 * shift[1]), color=RED, lw=1.3,
                      head=8)
            else:  # anchors pull the space back; identities without an anchor come back too
                pts = cluster(ax, px + 0.02, py - 0.02, color, seed, n=4, spread=0.05, s=0.09)
                if name in ("A", "C"):
                    i = int(np.argmax(pts[:, 1]))
                    ax.add_patch(Circle((px + 0.02 + pts[i][0], py - 0.02 + pts[i][1] + 0.05), 0.08,
                                        facecolor="none", edgecolor=ORANGE, linewidth=1.3))
        tx, ty = sx + 1.1, sy + 0.5
        if k == 0:
            cluster(ax, tx, ty, ORANGE, 3, n=4, spread=0.05, s=0.09)
            text(ax, tx, ty - 0.2, "target", SLATE, bold=True)
        elif k in (1, 2):
            for px, py in scattered:
                person(ax, sx + px, sy + py, 0.09, ORANGE)
        else:  # old gallery entries of the target stay clustered; the repaired query lands among them
            cluster(ax, tx, ty, ORANGE, 3, n=4, spread=0.05, s=0.09, ghost=True)
            ax.plot([tx + 0.01], [ty + 0.07], marker="*", markersize=10, color=RED, markeredgecolor=SLATE,
                    markeredgewidth=0.4)
            text(ax, sx + 0.95, ty + 0.33, "repaired query", RED, bold=True)
            text(ax, sx + 0.85, ty - 0.22, "old target entries", SLATE)
        if k < 3:
            arrow(ax, (x + w + 0.005, 1.5), (x + w + gap - 0.005, 1.5), ls="--" if k == 2 else "-")
    save(fig, run, "d5_repair_mechanism")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": PT, "mathtext.fontset": "dejavusans",
                         "savefig.dpi": 400, "figure.facecolor": WHITE})
    config = {"classification": "phase8_paper_method_diagrams", "palette": THEME["palette"], "background": WHITE,
              "dpi": 400, "min_pt": PT, "style_reference": "Technical_Research_Paper/Figures/diag1-3.png",
              "rule": "Assignment 3 revised rules allow AI help for architecture diagrams, not result graphs"}
    with Run("phase8_method_diagrams", config, "phase8_paper") as run:
        method_architecture(run)
        repair_mechanism(run)
        print("DIAGRAMS", run.path)


if __name__ == "__main__":
    main()

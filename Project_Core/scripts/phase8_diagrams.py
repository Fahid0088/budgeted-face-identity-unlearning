"""Architecture diagrams for the Assignment 3 paper: conceptual model, research-design flowchart and
case-study scenario.

    python Project_Core/scripts/phase8_diagrams.py

The revised Assignment 3 rules allow AI tools for architecture diagrams (not for result graphs). These are
drawn from code so the source stays editable for the demo. Only the nine palette colours of
Project_Core/configs/theme.json are used for marks, on a white canvas (user decision 2026-11-20). Hatching and
line styles separate the base, the extension and the reference arms in addition to colour. Every text element
is at least 8 pt at the size the figure is placed in the paper (column width 3.45 in or text width 7.16 in).
No numbers are computed here; the few numbers shown are quoted from the Phase 6-7 evidence named in the paper.
"""

import json
import shutil

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from face_unlearning.artifacts import Run
from face_unlearning.paths import ROOT

THEME = json.loads((ROOT / "Project_Core/configs/theme.json").read_text(encoding="utf-8"))
DARK, OLIVE, BROWN, SAND, UMBER, TAN, CREAM, ORANGE, RED = THEME["palette"]
WHITE = "#FFFFFF"
PT = 8.0
PAPER_FIGURES = ROOT / "Technical_Research_Paper/paper/figures"


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)
    return fig, ax


def box(ax, x, y, w, h, text, face=CREAM, edge=DARK, hatch=None, ls="-", lw=0.9, bold=False, size=PT,
        color=DARK, align="center", shift=0.0):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", facecolor=face,
                           edgecolor=edge, linewidth=lw, linestyle=ls, hatch=hatch)
    if hatch:
        patch.set_hatch_linewidth(0.4) if hasattr(patch, "set_hatch_linewidth") else None
    ax.add_patch(patch)
    tx = x + shift + (w - shift) / 2 if align == "center" else x + 0.08
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.15,
            bbox=dict(facecolor=face, edgecolor="none", pad=0.6) if hatch else None)
    return (x, y, w, h)


def arrow(ax, p, q, color=DARK, ls="-", lw=1.0, label=None, lpos=0.5, loff=(0, 0.08), size=PT, rad=0.0):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, linewidth=lw, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + loff[0]
        y = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(x, y, label, ha="center", va="center", fontsize=size, color=color, fontweight="bold",
                bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.5))


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def save(fig, run, name):
    paths = []
    for suffix, kw in ((".png", {"dpi": 400}), (".pdf", {}), (".svg", {})):
        path = run.path / "plots" / f"{name}{suffix}"
        fig.savefig(path, facecolor=WHITE, **kw)
        paths.append(path)
    plt.close(fig)
    for path in paths[:2]:
        shutil.copy2(path, PAPER_FIGURES / path.name)
    print("diagram", name, flush=True)


def conceptual_model(run):
    w, h = 7.16, 3.45
    fig, ax = canvas(w, h)
    for x, title in ((0.05, "Inputs"), (1.85, "Impair (base)"), (3.5, "Repair term (extension)"),
                     (5.42, "Outcomes (test views)")):
        ax.text(x, h - 0.13, title, fontsize=PT, fontweight="bold", color=DARK, va="center")

    orig = box(ax, 0.05, 1.85, 1.5, 0.8, "Original face model\nFaceNet + CosFace head\n100 CelebA identities",
               face=WHITE)
    req = box(ax, 0.05, 0.75, 1.5, 0.75, "Erasure request\none target identity\n(16, 8 or 4 train images)",
              face=WHITE)
    forget = box(ax, 1.85, 1.05, 1.4, 1.1, "HardDisp\nforgetting (Eq. 2)\n20 pilot steps,\nthen joint with\n"
                 "repair for 480", face=SAND)
    mod = box(ax, 1.85, 2.62, 1.4, 0.45, "Moderator: target\nimage count", face=WHITE, edge=RED)

    arms = [("No repair, $\\gamma=0$", WHITE, None, "-", DARK),
            ("Real anchors B25\n25 retained images", ORANGE, "///", "-", DARK),
            ("Proxy anchors P25\n25 outside identities", RED, "\\\\\\", "-", DARK),
            ("Uniform B3R (reference)\n297 retained images", UMBER, "..", "-", DARK),
            ("Damage-guided B3R", WHITE, None, "--", BROWN)]
    arm_boxes = []
    y = 2.85
    for text, face, hatch, ls, edge in arms:
        hh = 0.42 if "\n" in text else 0.3
        y -= hh + 0.08
        shift = 0.16 if face != WHITE else 0.0
        b = box(ax, 3.5, y, 1.62, hh, text, face=WHITE, edge=edge, ls=ls, shift=shift)
        if face != WHITE:
            ax.add_patch(FancyBboxPatch((3.5, y), 0.16, hh, boxstyle="square,pad=0", facecolor=face,
                                        edgecolor=DARK, linewidth=0.6, hatch=hatch))
        arm_boxes.append(b)
    ax.text(3.5 + 1.62 / 2, arm_boxes[-1][1] - 0.16, "anchor loss $\\gamma\\,\\|\\hat f-\\hat f_0\\|^2$ (Eq. 4)",
            ha="center", va="center", fontsize=PT, color=DARK)

    outs = [box(ax, 5.42, 2.15, 1.69, 0.6, "Retained utility (H1-H3)\nmacro mAP, 99 identities", face=CREAM),
            box(ax, 5.42, 1.3, 1.69, 0.6, "Forgetting (H4)\nforgotten mAP, Rank-1", face=CREAM),
            box(ax, 5.42, 0.45, 1.69, 0.6, "Residual identity\n(exploratory attacks)", face=WHITE, ls="--")]

    arrow(ax, right(orig), (forget[0], forget[1] + 0.8))
    arrow(ax, right(req), (forget[0], forget[1] + 0.3))
    for b in arm_boxes:
        last = b is arm_boxes[-1]
        arrow(ax, right(forget), left(b), ls="--" if last else "-", color=BROWN if last else DARK, lw=0.7)
    hub = 5.27
    for b in arm_boxes[:4]:
        ax.plot([3.5 + 1.62, hub], [b[1] + b[3] / 2] * 2, color=DARK, lw=0.7)
    ax.plot([hub, hub], [0.75, arm_boxes[0][1] + arm_boxes[0][3] / 2], color=DARK, lw=0.9)
    for o in outs:
        arrow(ax, (hub, o[1] + o[3] / 2), left(o), ls="--" if o is outs[2] else "-")
    ax.text(2.55, 0.42, "H5: damage-guided vs\ncount-only allocation", fontsize=PT, color=BROWN,
            ha="center", va="center")
    arrow(ax, (3.3, 0.42), (3.48, arm_boxes[-1][1] + 0.12), color=BROWN, ls="--", lw=0.7)
    ax.plot([right(mod)[0], hub], [right(mod)[1]] * 2, color=RED, ls=":", lw=1.0)
    arrow(ax, (hub, right(mod)[1]), (hub, arm_boxes[0][1] + arm_boxes[0][3] / 2 + 0.02), color=RED, ls=":", lw=1.0)
    ax.text(4.3, right(mod)[1] + 0.1, "moderates the repair effect", fontsize=PT, color=RED, ha="center", va="center")
    save(fig, run, "d1_conceptual_model")


def research_design(run):
    w, h = 3.45, 5.1
    fig, ax = canvas(w, h)
    steps = [
        ("Data", "CelebA: 100 identities (50 with 16, 30 with 8,\n20 with 4 train images); 4 validation and\n"
                 "4 test images each; distractors, unseen IDs", WHITE, "-"),
        ("Originals", "6 FaceNet models: seeds 42, 123, 2026,\nrotated splits rot1, rot2, balanced split", WHITE, "-"),
        ("Develop", "Phase 5 pilots on seed 42, validation only;\nfailed ideas dropped (count-aware margin)", CREAM,
         "--"),
        ("Freeze", "Method, claims C1-C4 and H5 rule saved\n2026-11-02, before any confirmatory run", SAND, "-"),
        ("Grid", "51 unseen target cells x arms x 3 $\\gamma$ values:\n924 runs + 51 retraining controls",
         WHITE, "-"),
        ("Select", "$\\gamma$ per cell on validation (feasibility rule);\nselections sealed by hash", WHITE, "-"),
        ("Test", "Sealed test read once; one-sided bootstrap\nbounds for H1-H5", ORANGE, "-"),
        ("Robust", "Two-stage bootstrap, sign-flip, Holm, 50 seeds,\nmissing-cell and view checks; 3 attacks",
         WHITE, "-"),
    ]
    y = h - 0.08
    prev = None
    for tag, text, face, ls in steps:
        hh = 0.56
        y -= hh
        test = face == ORANGE
        box(ax, 0.04, y, 0.62, hh, tag, face=DARK if test else WHITE, edge=DARK, color=WHITE if test else DARK,
            bold=True)
        b = box(ax, 0.72, y, 2.69, hh, text, face=WHITE if test else face, edge=ORANGE if test else DARK, ls=ls,
                lw=1.4 if test else 0.9)
        if prev is not None:
            arrow(ax, bottom(prev), top(b), lw=0.8)
        prev = b
        y -= 0.065
    save(fig, run, "d2_research_design")


def case_study(run):
    w, h = 3.45, 3.15
    fig, ax = canvas(w, h)
    steps = [
        ("1  Verify request; set budgets B, P", WHITE, DARK),
        ("2  Pick 25 anchors: retained\n    images or consented proxies", WHITE, ORANGE),
        ("3  Forget + repair: 500 updates,\n    about 3.5 min, < 1 GiB GPU", SAND, DARK),
        ("4  Re-embed the whole gallery", WHITE, DARK),
        ("5  Audit: prototype, probe,\n    relearning attacks", WHITE, DARK),
        ("6  Release model; log access", CREAM, DARK),
    ]
    y = h - 0.05
    prev = None
    boxes = []
    for text, face, edge in steps:
        hh = 0.46 if "\n" in text else 0.34
        y -= hh
        b = box(ax, 0.05, y, 2.3, hh, text, face=face, edge=edge, lw=1.3 if edge == ORANGE else 0.9,
                align="left")
        if prev is not None:
            arrow(ax, bottom(prev), top(b), lw=0.8)
        prev = b
        boxes.append(b)
        y -= 0.13
    warn = box(ax, 2.47, boxes[3][1] - 0.32, 0.95, 0.98, "Old gallery\nkept? Target\nreturns:\n+0.13\nforgotten mAP",
               face=WHITE, edge=RED, ls="--", color=RED)
    arrow(ax, right(boxes[3]), left(warn), color=RED, ls="--", lw=0.9)
    fail = box(ax, 2.47, boxes[5][1] - 0.02, 0.95, 0.5, "Audit fails:\nstop, escalate", face=WHITE, edge=RED,
               color=RED)
    arrow(ax, right(boxes[4]), top(fail), color=RED, lw=0.8)
    save(fig, run, "d3_case_study")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": PT, "hatch.linewidth": 0.5,
                         "savefig.dpi": 400, "figure.facecolor": WHITE})
    config = {"classification": "phase8_paper_diagrams", "palette": THEME["palette"], "background": WHITE,
              "dpi": 400, "min_pt": PT, "rule": "Assignment 3 revised rules allow AI help for architecture "
              "diagrams, not result graphs"}
    with Run("phase8_diagrams", config, "phase8_paper") as run:
        conceptual_model(run)
        research_design(run)
        case_study(run)
        print("DIAGRAMS", run.path)


if __name__ == "__main__":
    main()

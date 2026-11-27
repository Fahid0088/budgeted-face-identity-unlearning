"""Paper versions of the Phase 7 figures for the IEEE manuscript (Assignment 3 rules: white canvas, >= 400 dpi, claims C1-C4 labelled H1-H4,
text >= 8 pt at print width).

    python Project_Core/scripts/phase8_paper_figures.py --analysis Runs/phase7_analysis/<stamp>_phase7_analysis_<id>

Reuses the plotting functions of phase7_figures.py unchanged, so the plotted data and the palette marks are
identical. Only the presentation changes:
  * figure, axes and legend backgrounds are white (user decision 2026-11-20; the nine palette colours are kept
    for every mark);
  * every text element is resized to max(size, 8 pt) x (figure width / 7.16 in), so it prints at >= 8 pt when
    the figure is placed full-width (figure*) in an IEEE two-column paper;
  * suptitles are removed (the LaTeX caption replaces them);
  * PNG at 400 dpi, PDF and SVG, with the same figure-data CSVs and a figure_index.json.
"""

import argparse
import importlib.util
import json
import re

from matplotlib import pyplot as plt
from matplotlib.text import Text

from face_unlearning.artifacts import Run, file_sha256
from face_unlearning.paths import ROOT
from face_unlearning.theme import apply_theme

PRINT_WIDTH_IN = 7.16  # IEEE two-column text width (figure*)
MIN_PT = 8.0
WHITE = "#FFFFFF"

_spec = importlib.util.spec_from_file_location("f7", ROOT / "Project_Core/scripts/phase7_figures.py")
f7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f7)


def paper_save(fig, path):
    scale = max(1.0, fig.get_figwidth() / PRINT_WIDTH_IN)
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    fig.patch.set_facecolor(WHITE)
    for ax in fig.axes:
        ax.set_facecolor(WHITE)
        leg = ax.get_legend()
        if leg is not None:
            leg.get_frame().set_facecolor(WHITE)
    for leg in fig.legends:
        leg.get_frame().set_facecolor(WHITE)
    fig.canvas.draw()
    for ax in fig.axes:  # tick labels come from fixed formatters, so rename them through the axis
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_ticklabels()
            texts = [t.get_text() for t in ticks]
            renamed = [re.sub(r"\bC([1-4])\b", r"H\1", s) for s in texts]
            if renamed != texts:
                axis.set_ticks(axis.get_ticklocs(), renamed, fontsize=ticks[0].get_fontsize())
    for t in fig.findobj(Text):
        t.set_fontsize(max(t.get_fontsize(), MIN_PT) * scale)
        # the paper numbers the frozen claims C1-C4 as hypotheses H1-H4 (labels only; data unchanged)
        t.set_text(re.sub(r"\bC([1-4])\b", r"H\1", t.get_text()))
    fig.set_layout_engine("constrained")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:  # wrap titles and axis labels that are longer than their axes
        box = ax.get_window_extent(renderer)
        for text, room, dim in ((ax.title, box.width, "width"), (ax.xaxis.label, box.width, "width"),
                                (ax.yaxis.label, box.height, "height")):
            s = text.get_text()
            for _ in range(3):
                if not s or getattr(text.get_window_extent(renderer), dim) <= 0.98 * room:
                    break
                lines = s.split("\n")
                longest = max(range(len(lines)), key=lambda i: len(lines[i]))
                words = lines[longest].split(" ")
                if len(words) < 2:
                    break
                cut = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(lines[longest]) / 2))
                lines[longest:longest + 1] = [" ".join(words[:cut]), " ".join(words[cut:])]
                s = "\n".join(lines)
                text.set_text(s)
                fig.canvas.draw()
    for ax in fig.axes:  # rotate tick labels that no longer fit side by side
        labels = [t for t in ax.get_xticklabels() if t.get_text()]
        if labels:
            need = sum(t.get_window_extent(renderer).width for t in labels)
            if need > 0.85 * ax.get_window_extent(renderer).width:
                for t in labels:
                    t.set_rotation(35)
                    t.set_ha("right")
                    t.set_rotation_mode("anchor")
    path = path.with_suffix("") if hasattr(path, "with_suffix") else path
    for suffix, kw in ((".png", {"dpi": 400}), (".pdf", {}), (".svg", {})):
        fig.savefig(str(path) + suffix, bbox_inches="tight", facecolor=WHITE, **kw)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True)
    args = parser.parse_args()
    apply_theme()
    plt.rcParams.update({"figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
                         "legend.facecolor": WHITE, "savefig.dpi": 400})
    f7.save_figure = paper_save
    with Run("phase8_paper_figures", {"classification": "phase8_paper_figures", "analysis": args.analysis,
                                      "print_width_in": PRINT_WIDTH_IN, "min_pt": MIN_PT, "dpi": 400,
                                      "background": WHITE}, "phase8_paper") as run:
        for fn in (f7.zero_loss, f7.saturation, f7.tradeoff, f7.covered, f7.paired_fig, f7.count_groups,
                   f7.proxy_scatter, f7.allocations, f7.attacks, f7.compute, f7.sensitivity, f7.shift):
            fn(run, args.analysis)
            print("figure", fn.__name__, flush=True)
        tables = sorted({s for i in f7.INDEX for s in i["sources"]})
        (run.path / "figure_index.json").write_text(json.dumps(
            {"analysis_run": args.analysis, "presentation": "white canvas, 400 dpi, >= 8 pt at 7.16 in",
             "source_table_sha256": {t: file_sha256(ROOT / args.analysis / "tables" / t) for t in tables},
             "figures": f7.INDEX}, indent=1), encoding="utf-8")
        print("PAPER_FIGURES", run.path)


if __name__ == "__main__":
    main()

"""Rebuild the four figures from the report's test case, accuracy tables and CPU timings."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import tempfile

from plot_example import (COPPER, GRID, INK, TEAL, compact_figure, draw_flowchart_row,
                          draw_mode_continuation, get_example)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator
import numpy as np
import torch

from experiment import ROOT, read_json, read_table
from fourier_adamw.solver import DEFAULT_RUN, METHOD


FOURIER_PANELS = (("advection", "Transport", "Lax–Wendroff"),
                  ("heat", "Heat", "Crank–Nicolson"), ("dispersion", "Schrödinger", "Crank–Nicolson"))

BASE = "Base Timestral"
TUNED = "Fine-tuned Timestral"
LW = "Lax–Wendroff"
CN = "Crank–Nicolson"
STYLES = {
    BASE: dict(color="#735797", linestyle=":", marker="^"),
    TUNED: dict(color=TEAL, linestyle="-", marker="o"),
    LW: dict(color=COPPER, linestyle="--", marker="s"),
    CN: dict(color="#28649a", linestyle="-.", marker="D"),
}
SYMBOLS = dict(linewidth=1.35, markersize=3.6, markerfacecolor="white", markeredgewidth=.9)
GRID_LABEL = r"Grid size $N_x \times N_t$"


def legend(fig, labels):
    handles = [Line2D([], [], label=name, **STYLES[name], **SYMBOLS) for name in labels]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1),
               ncol=len(handles), frameon=False, fontsize=8.3, borderaxespad=.12,
               handlelength=2.2, handletextpad=.45, columnspacing=1.65)


def grid_lines(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.5)
    axis.tick_params(axis="both", labelcolor=INK, pad=2, length=2.4)


def grid_axis(axis, grids):
    axis.set_xticks([nx for nx, _ in grids], [f"{nx}\n×{nt:,}" for nx, nt in grids])
    axis.margins(x=.10)


def accuracy_figure(panels, grids, time_rows, summaries):
    fine = grids[-1]
    points = [nx for nx, _ in grids]
    curves = defaultdict(list)
    for row in time_rows:
        if (int(row["points"]), int(row["steps"])) == fine:
            curves[row["family"], row["method"]].append(row)
    endpoints = {(r["family"], r["method"], int(r["points"]), int(r["steps"])):
                 float(r["mean_endpoint_l2"]) for r in summaries}

    fig = compact_figure(3.26)
    axes = fig.subplots(2, 3, sharey="row")
    fig.subplots_adjust(left=.105, right=.988, top=.858, bottom=.153, wspace=.15, hspace=.49)
    for (top, bottom), (family, title, scheme) in zip(axes.T, panels, strict=True):
        top.set_title(title, fontsize=10, weight="bold", pad=3)
        for method, name in (("fourier-base", BASE), ("fourier-adamw-32", TUNED), ("course", scheme)):
            rows = sorted(curves[family, method], key=lambda r: int(r["step"]))
            if [int(r["step"]) for r in rows] != list(range(1, fine[1] + 1)):
                raise ValueError(f"Incomplete time curve for {family}/{method}")
            times = [float(r["time"]) for r in rows]
            errors = [float(r["mean_spatial_l2"]) for r in rows]
            final = [endpoints[family, method, nx, nt] for nx, nt in grids]
            np.testing.assert_allclose(errors[-1], final[-1], rtol=1e-10, atol=1e-13)
            style = STYLES[name]
            top.plot(times, errors, color=style["color"], linestyle=style["linestyle"], linewidth=1.35)
            bottom.plot(points, final, **style, **SYMBOLS)
        top.set_xlim(0, 1)
        top.set_xticks((0, .25, .5, .75, 1), ("0", "0.25", "0.5", "0.75", "1"))
        grid_axis(bottom, grids)

    for row in axes:
        row[0].set_yscale("log")
        row[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1,), numticks=9))
        row[0].yaxis.set_minor_locator(NullLocator())
        for axis in row:
            grid_lines(axis)
    axes[0, 0].set_ylabel("Mean spatial\n" + r"$\ell_h^2$ error", fontsize=8.4, labelpad=2)
    axes[1, 0].set_ylabel(r"Mean $\ell_h^2$ error" + "\n" + r"at $t=1$", fontsize=8.4, labelpad=2)
    axes[0, 1].set_xlabel(r"Forecast time $t$ on the $%d\times%d$ grid" % fine, labelpad=1.5)
    axes[1, 1].set_xlabel(GRID_LABEL, labelpad=1.5)
    legend(fig, (BASE, TUNED, LW, CN))
    return fig


def cost_figure(panels, grids, curves):
    points = [nx for nx, _ in grids]
    fig = compact_figure(2.04)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.105, right=.988, top=.773, bottom=.25, wspace=.15)
    for axis, (family, title, scheme) in zip(axes, panels, strict=True):
        axis.set_title(title, fontsize=10, weight="bold", pad=3)
        for method, name in (("fourier-adamw-32", TUNED), ("course", scheme)):
            curve = curves[family, method]
            p25, median, p75 = np.array([[float(r[key]) for r in curve]
                                         for key in ("p25_ms", "median_ms", "p75_ms")])
            axis.errorbar(points, median, yerr=(median - p25, p75 - median),
                          **STYLES[name], **SYMBOLS, elinewidth=.8, capsize=2.2, clip_on=False)
        grid_axis(axis, grids)
        grid_lines(axis)
    axes[0].set_ylim(bottom=0)
    axes[0].set_yticks((0, 25, 50, 75, 100))
    axes[0].set_ylabel("Median forecast\ntime (ms)", fontsize=8.4, labelpad=3)
    axes[1].set_xlabel(GRID_LABEL, labelpad=1.5)
    legend(fig, (TUNED, LW, CN))
    return fig


def save_figure(figure, output, name, title):
    figure.savefig(output / f"{name}.pdf", dpi=420, metadata={"Title": title})
    figure.savefig(output / f"{name}.png", dpi=240)
    plt.close(figure)


def typeset_examples(output):
    """Use the report's TeX arrows, braces and matrix labels at their original width."""
    with tempfile.TemporaryDirectory() as temporary:
        for name in ("fourier-flowchart", "fourier-mode-vectors"):
            source = ROOT / "figure_sources" / f"{name}.tex"
            command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                       f"-output-directory={temporary}", str(source)]
            result = subprocess.run(command, cwd=output, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(result.stdout.decode(errors="replace")[-3500:])
            shutil.copyfile(Path(temporary) / f"{name}.pdf", output / f"{name}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--accuracy", type=Path, default=ROOT / "results/fourier-pulses-accuracy")
    parser.add_argument("--timing", type=Path, default=ROOT / "results/fourier-pulses-timings-cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "output/figures")
    parser.add_argument("--no-tex", action="store_true", help="Draw the plots without the LaTeX overlays")
    args = parser.parse_args()
    if not args.no_tex and shutil.which("pdflatex") is None:
        parser.error("Install pdfLaTeX for the annotated figures, or use --no-tex for the plot panels.")
    scores = read_json(args.accuracy / "evaluation.json")
    timings = read_json(args.timing / "experiment.json")
    for key in ("checkpoint", "seed", "split", "first_case", "cases_per_family", "grids"):
        if scores[key] != timings[key]:
            raise ValueError(f"Accuracy and timing results differ on {key}")
    if scores["checkpoint"] != read_json(args.run / "run.json")["checkpoint"]:
        raise ValueError("The selected model and the benchmark tables have different weights")
    if timings["model_device"] != "cpu" or timings["cpu_threads"] != 1:
        raise ValueError("The timing figure uses single-thread CPU measurements")

    grids = [(row["points"], row["steps"]) for row in scores["grids"]]
    curves = defaultdict(list)
    for row in read_table(args.timing / "summary.csv"):
        curves[row["family"], row["method"]].append(row)
    for family, _, _ in FOURIER_PANELS:
        for method in (METHOD, "course"):
            rows = curves[family, method]
            rows.sort(key=lambda row: int(row["points"]))
            if [(int(r["points"]), int(r["steps"])) for r in rows] != grids:
                raise ValueError(f"Incomplete timing curve for {family}/{method}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    example = get_example(args.run, scores["seed"])
    save_figure(draw_flowchart_row(example), output, "fourier-flowchart-row", "Fourier forecast matrices")
    save_figure(draw_mode_continuation(example), output, "fourier-mode-continuation", "History and forecast, k=4")
    accuracy = accuracy_figure(FOURIER_PANELS, grids, read_table(args.accuracy / "time_errors.csv"),
                               read_table(args.accuracy / "summary.csv"))
    save_figure(accuracy, output, "fourier-pulses-accuracy-refinement", "Forecast accuracy on held-out test cases")
    save_figure(cost_figure(FOURIER_PANELS, grids, curves), output,
                "fourier-pulses-grid-runtime-cpu", "Single-thread CPU forecast times")
    if not args.no_tex:
        typeset_examples(output)
    print(f"Figures written to {output}")


if __name__ == "__main__":
    main()

"""Plot the forecast matrices and the k=4 Fourier coefficient from transport test case zero."""

from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, SymLogNorm
from matplotlib.ticker import NullLocator
import numpy as np

from data import FINE_GRID, grid_batch, physical_cases
from fourier_adamw.solver import (
    FORECAST_TIMES, HISTORY_TIMES, analyze_modes, canonical_history, load_forecaster,
)


CASE = 0
MODE = 4
INK = "#1b2830"
MUTED = "#51616a"
GRID = "#dce2e3"
TEAL = "#126e60"
COPPER = "#ad4d27"


@dataclass
class Example:
    x: np.ndarray
    past: np.ndarray
    knots: np.ndarray
    times: np.ndarray
    observed: np.ndarray
    trace: np.ndarray
    median: np.ndarray
    profiles: np.ndarray
    output: np.ndarray
    observed_coefficients: np.ndarray
    knot_coefficients: np.ndarray


def get_example(run, seed):
    cases = physical_cases("advection", "test", [CASE], seed)
    panel = grid_batch(cases, FINE_GRID)
    solver = load_forecaster(run, device="cpu")
    samples = canonical_history(panel.history, FINE_GRID.steps)
    spectrum, _, modes, scales, traces = analyze_modes(samples, solver.max_mode)

    # Record the signals from the same forecast call that produces the figure's final grid.
    input_batches, output_batches = [], []

    def record_batch(module, args, result):
        input_batches.append(args[0].detach().cpu().numpy().copy())
        output_batches.append(result.detach().cpu().numpy().copy())

    with solver.register_forward_hook(record_batch):
        output = solver.forecast(panel.history, FINE_GRID.steps)[0]
    np.testing.assert_array_equal(np.concatenate(input_batches), traces)
    medians = np.concatenate(output_batches)

    # The fine grid contains every forecast knot. At zero the solver keeps the mean
    # and the selected modes of the last observation.
    zero_spectrum = np.zeros_like(spectrum[0, :, -1])
    zero_spectrum[0] = spectrum[0, 0, -1]
    zero_spectrum[modes] = spectrum[0, modes, -1]
    zero = np.fft.irfft(zero_spectrum, n=FINE_GRID.points, norm="forward")
    knot_columns = np.rint(FORECAST_TIMES * FINE_GRID.steps).astype(int) - 1
    profiles = np.column_stack((zero, output[:, knot_columns]))
    actual_coefficients = np.fft.rfft(profiles[:, 1:], axis=0, norm="forward")
    np.testing.assert_allclose(actual_coefficients[modes], scales * medians, atol=1e-12)
    np.testing.assert_allclose(output[:, 15], (profiles[:, 0] + profiles[:, 1]) / 2, atol=1e-12)

    half_knots = np.zeros((len(zero_spectrum), profiles.shape[1]), dtype=complex)
    half_knots[:, 0] = zero_spectrum
    half_knots[0] = zero_spectrum[0]
    half_knots[modes, 1:] = scales * medians

    def signed_matrix(half):
        full = np.concatenate((half, half[-2:0:-1].conj()), axis=0)
        return np.fft.fftshift(full, axes=0)

    observed_coefficients = signed_matrix(spectrum[0])
    knot_coefficients = signed_matrix(half_knots)
    np.testing.assert_allclose(
        np.fft.ifft(np.fft.ifftshift(knot_coefficients, axes=0), axis=0, norm="forward"),
        profiles, atol=1e-12,
    )
    knots = np.r_[0, FORECAST_TIMES]
    times = np.arange(1, FINE_GRID.steps + 1) / FINE_GRID.steps
    np.testing.assert_allclose(np.stack([np.interp(times, knots, row) for row in profiles]),
                               output, atol=1e-12)
    index = modes.tolist().index(MODE)
    return Example(
        2 * np.pi * np.arange(FINE_GRID.points) / FINE_GRID.points,
        HISTORY_TIMES, knots, times,
        samples[0], traces[index], medians[index],
        profiles, output, observed_coefficients, knot_coefficients,
    )


def matrix_scales(example):
    field_cmap = LinearSegmentedColormap.from_list(
        "pulse", ["#fcf8ea", "#d6ead8", "#92cdc0", "#4aa3a0", "#206f7a", "#183f57"], N=256)
    coefficient_cmap = LinearSegmentedColormap.from_list(
        "signed", ["#853c23", "#c78359", "#ead3b7", "#faf8f2", "#c8dce2", "#6f9dab", "#23556b"],
        N=257)
    fields = (example.observed, example.profiles, example.output)
    field_norm = Normalize(min(u.min() for u in fields), max(u.max() for u in fields))
    bound = max(np.abs(a).max() for a in (example.observed_coefficients, example.knot_coefficients))
    coefficient_norm = SymLogNorm(linthresh=1e-5, linscale=.6, vmin=-bound, vmax=bound)
    return field_cmap, field_norm, coefficient_cmap, coefficient_norm


def compact_figure(height):
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "DejaVu Sans", "mathtext.fontset": "cm", "font.size": 8,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#829098",
        "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    return plt.figure(figsize=(6.5, height), facecolor="white")


def draw_flowchart_row(example):
    height = 1.38
    fig = compact_figure(height)
    field_cmap, field_norm, coefficient_cmap, coefficient_norm = matrix_scales(example)
    # Panel centers (inches from the text margin) follow the four nodes in the report flowchart.
    centers = (.82, 2.21, 3.64, 5.20)
    width, bottom, top = .96, .305, 1.19
    half_height = .349

    def color_scale(x, title, cmap, norm, ticks, labels):
        cax = fig.add_axes((x/6.5, .355/height, .060/6.5, .79/height))
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                           cax=cax, orientation="vertical", ticks=ticks)
        bar.set_ticklabels(labels)
        bar.ax.yaxis.set_minor_locator(NullLocator())
        bar.ax.tick_params(labelsize=6.5, length=1.6, pad=1.3, width=.45)
        bar.outline.set_edgecolor("#a8b3b4")
        bar.outline.set_linewidth(.35)
        cax.set_title(title, fontsize=9, pad=2)

    color_scale(5.83, r"$U$", field_cmap, field_norm, (0, .6, 1.2), ("0", "0.6", "1.2"))
    color_scale(6.13, r"$A$", coefficient_cmap, coefficient_norm, (-.1, -.001, 0, .001, .1),
                (r"$-10^{-1}$", r"$-10^{-3}$", "0", r"$10^{-3}$", r"$10^{-1}$"))
    fig.text(6.23/6.5, .25/height, "sym. log", ha="center", va="center", fontsize=6, color=MUTED)

    def heatmap(center, y, h, values, times, extent_y, cmap, norm):
        ax = fig.add_axes(((center-width/2)/6.5, y/height, width/6.5, h/height))
        dt = times[1] - times[0]
        ax.imshow(values, origin="lower", interpolation="nearest", aspect="auto", cmap=cmap,
                  norm=norm, extent=(times[0]-dt/2, times[-1]+dt/2, *extent_y), rasterized=True)
        return ax

    def time_axis(ax, times, symbol, first_tick):
        ax.set_xticks((times[0], times[-1]), (first_tick, "0" if times[-1] == 0 else "1"))
        ax.set_xlabel(symbol, labelpad=.2, fontsize=9)

    for center, matrix, times, title, time_label, first in (
        (centers[0], example.observed, example.past, r"$U^{\mathrm{obs}}$", r"$s_p$", r"$-31/256$"),
        (centers[3], example.output, example.times, r"$U^{\mathrm{out}}$", r"$t_n$", r"$1/1024$"),
    ):
        dx = example.x[1] - example.x[0]
        # Complete the half-cell at the periodic boundary using the x=0 sample.
        field = np.vstack((matrix, matrix[:1]))
        ax = heatmap(center, bottom, top-bottom, field, times, (-dx/2, 2*np.pi+dx/2), field_cmap, field_norm)
        ax.set_ylim(0, 2*np.pi)
        ax.set_yticks((0, np.pi, 2*np.pi), ("0", r"$\pi$", r"$2\pi$"))
        ax.set_ylabel(r"$x_j$", fontsize=9, labelpad=.5)
        ax.set_title(title, fontsize=10, pad=1)
        time_axis(ax, times, time_label, first)

    for center, matrix, times, symbol, time_label, first in (
        (centers[1], example.observed_coefficients, example.past, r"A^{\mathrm{obs}}", r"$s_p$", r"$-31/256$"),
        (centers[2], example.knot_coefficients, example.knots, r"A^{\mathrm{pred}}", r"$\tau_r$", "0"),
    ):
        k_min, k_max = -len(matrix)//2, (len(matrix)-1)//2
        for values, component, y in ((matrix.real, "Re", top-half_height), (matrix.imag, "Im", bottom)):
            ax = heatmap(center, y, half_height, values, times, (k_min-.5, k_max+.5),
                         coefficient_cmap, coefficient_norm)
            ax.set_yticks((k_min, 0, k_max), (f"${k_min}$", "0", f"${k_max}$"))
            ax.set_ylabel(r"$k$", fontsize=9, labelpad=.2)
            ax.set_title(rf"$\mathrm{{{component}}}\,{symbol}$", fontsize=9.1, pad=.7)
            if component == "Im":
                time_axis(ax, times, time_label, first)
            else:
                ax.set_xticks([])
    return fig


def draw_mode_continuation(example):
    fig = compact_figure(1.18)
    ax = fig.add_axes((.087, .26, .899, .715))
    ax.axvspan(example.past[0], 0, color="#eef3f2", lw=0, zorder=0)
    ax.axvline(0, color="#56676c", ls=(0, (2.6, 2.3)), lw=.8, zorder=1)
    ax.annotate("Forecast begins", (0, 1.31), xytext=(4, 0), textcoords="offset points",
                ha="left", va="center", color=MUTED, fontsize=7)
    for past, future, name, color, marker, style in (
        (example.trace.real, example.median.real, "Real", TEAL, "o", "-"),
        (example.trace.imag, example.median.imag, "Imaginary", COPPER, "^", "--"),
    ):
        ax.plot(example.past, past, color=color, ls=style, lw=1.05, marker=marker, ms=1.3, mew=.2)
        ax.plot(example.knots, np.r_[past[-1], future], color=color, ls=style, lw=1.05,
                marker=marker, markevery=slice(1, None), ms=3, mew=.75, mfc="white", label=name)
    ax.set(xlim=(example.past[0]-.006, 1.003), ylim=(-1.28, 1.52), yticks=(-1, 0, 1))
    ax.set_xticks((example.past[0], 0, .25, .5, .75, 1),
                  (r"$-31/256$", "0", r"$1/4$", r"$1/2$", r"$3/4$", "1"))
    ax.set_xlabel(r"Time $t$", labelpad=.35)
    ax.set_ylabel(f"Normalized\nvalue ($k={MODE}$)", labelpad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.5, color=GRID)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=7.2, borderpad=.1,
              columnspacing=1.1, handletextpad=.4, handlelength=1.8)
    return fig

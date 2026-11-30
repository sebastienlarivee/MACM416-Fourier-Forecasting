"""Measure peak spatial norm relative to the last observation on the ten report grids."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from data import FAMILIES, HELD_OUT_GRID, TRAIN_GRIDS, grid_batch, physical_cases
from experiment import new_output, read_json, spatial_norm, write_json
from .solver import DEFAULT_RUN, load_forecaster


NAMES = {"advection": "transport", "heat": "heat", "dispersion": "Schrödinger"}
GRIDS = sorted((*TRAIN_GRIDS, HELD_OUT_GRID), key=lambda grid: (grid.points, grid.steps))
BATCH_SIZE = 6


def peak_norms(solver, cases, grid):
    rows = []
    for start in range(0, len(cases), BATCH_SIZE):
        panel = grid_batch(cases[start:start + BATCH_SIZE], grid)
        forecast = solver.forecast(panel.history, grid.steps)
        initial_norm = spatial_norm(panel.history[..., -1:].astype(np.complex128))
        ratios = spatial_norm(forecast) / initial_norm
        for record, curve in zip(panel.records, ratios, strict=True):
            row = dict(nx=grid.points, nt=grid.steps, case=record["case"], shape=record["shape"])
            if np.isfinite(curve).all():
                peak = int(curve.argmax())
                row.update(ratio=float(curve[peak]), t=(peak + 1) / grid.steps)
            else:
                row.update(ratio=None, t=None)
            rows.append(row)
    return rows


def summarize(rows):
    finite = [row for row in rows if row["ratio"] is not None]
    peak = max(finite, key=lambda row: row["ratio"]) if finite else None
    return dict(forecasts=len(rows), finite_forecasts=len(finite),
                median_peak_ratio=float(np.median([row["ratio"] for row in finite])) if finite else None,
                max_peak_ratio=peak["ratio"] if peak else None,
                max_at={k: peak[k] for k in ("nx", "nt", "case", "shape", "t")} if peak else None)


def evaluate(run, output, count):
    if count < 1:
        raise ValueError("Choose at least one case per equation")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    info = read_json(run / "run.json")
    seed = info["settings"]["seed"]
    with new_output(output) as destination:
        solver = load_forecaster(run, device="cpu")
        cases = {family: physical_cases(family, "test", range(count), seed) for family in FAMILIES}
        all_rows = {family: [] for family in FAMILIES}
        by_grid = []
        for grid in GRIDS:
            for family in FAMILIES:
                rows = peak_norms(solver, cases[family], grid)
                all_rows[family].extend(rows)
                by_grid.append(dict(equation=NAMES[family], nx=grid.points, nt=grid.steps, **summarize(rows)))
            print(f"Scored {grid.points} x {grid.steps}", flush=True)
        by_equation = {NAMES[family]: summarize(rows) for family, rows in all_rows.items()}
        summary = dict(checkpoint=info["checkpoint"], selected_update=info["selected_update"],
                       split="test", seed=seed, case_ids_per_equation={"first": 0, "last": count - 1},
                       cases_per_equation=count, shapes_per_equation=dict(Counter(
                           record["shape"] for _, record in cases[FAMILIES[0]])),
                       paired_across_grids=True, device="cpu", torch_threads=4, batch_size=BATCH_SIZE,
                       metric="Maximum positive-time spatial norm divided by the last observed spatial norm.",
                       forecasts=sum(r["forecasts"] for r in by_equation.values()),
                       finite_forecasts=sum(r["finite_forecasts"] for r in by_equation.values()),
                       by_equation=by_equation, by_grid=by_grid)
        write_json(destination / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=200)
    args = parser.parse_args()
    evaluate(args.run, args.output, args.cases)

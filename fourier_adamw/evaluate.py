"""Compare the 32-output Fourier checkpoint and course solver on the same held-out trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch
from timestral.loading import load_model

from data import FAMILIES, REFINEMENT_GRIDS, grid_batch, physical_cases
from experiment import csv_table, new_output, read_json, spatial_norm, write_json
from methods import course
from model import MODEL_ID, PRETRAINED, base_checkpoint
from .solver import DEFAULT_RUN, METHOD, FourierTimestral, load_forecaster, mode_limit


def score_grid(network, cases, grid, family, batch_size, base):
    methods = {METHOD: network, "course": None, "fourier-base": base}
    curves = {method: np.zeros(grid.steps) for method in methods}
    records = {method: [] for method in methods}
    cutoff = mode_limit(network.max_mode, grid.points)
    wave = np.fft.fftfreq(grid.points, d=1 / grid.points)
    for start in range(0, len(cases), batch_size):
        panel = grid_batch(cases[start:start + batch_size], grid)
        truth_energy = np.sum(np.abs(panel.future) ** 2, axis=(1, 2))
        observed_rms = np.sqrt((np.abs(panel.history.astype(np.complex128)) ** 2).mean(axis=(1, 2)))
        dx = 2 * np.pi / grid.points
        if cutoff is not None:
            # Orthogonal projection of the sampled truth gives the minimum error on this mesh.
            exact_coefficients = np.fft.fft(panel.future[..., -1], axis=1, norm="forward")
            tail = exact_coefficients[:, np.abs(wave) > cutoff]
            floor = np.sqrt(2 * np.pi) * np.linalg.norm(tail, axis=1)
        for method, forecaster in methods.items():
            prediction = (forecaster.forecast(panel.history, grid.steps) if forecaster is not None else
                          course(panel.history[..., -1], panel.records, grid.steps))
            if prediction.shape != panel.future.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid {method} forecast on {grid.cell(family)} at case {start}")
            diff = prediction - panel.future
            spatial = spatial_norm(diff)
            curves[method] += spatial.sum(axis=0)
            error_energy = np.sum(np.abs(diff) ** 2, axis=(1, 2))
            rmse = np.sqrt(error_energy / (grid.points * grid.steps))
            for i, record in enumerate(panel.records):
                records[method].append(dict(case=record["case"], endpoint_l2=spatial[i, -1],
                    space_time_error_l2_squared=(dx / grid.steps) * error_energy[i],
                    space_time_truth_l2_squared=(dx / grid.steps) * truth_energy[i],
                    observed_normalized_rmse=rmse[i] / max(observed_rms[i], 1e-12)))
                if cutoff is not None:
                    records[method][-1]["endpoint_projection_floor_l2"] = floor[i]

    summaries, per_case, per_time = [], [], []
    for method in methods:
        meta = dict(family=family, points=grid.points, steps=grid.steps, method=method)
        rows = records[method]
        per_case.extend(dict(meta, **row) for row in rows)
        endpoint = [row["endpoint_l2"] for row in rows]
        relative_l2 = np.sqrt(sum(row["space_time_error_l2_squared"] for row in rows) /
                              sum(row["space_time_truth_l2_squared"] for row in rows))
        summaries.append(dict(meta, count=len(rows), mean_endpoint_l2=np.mean(endpoint),
            median_endpoint_l2=np.median(endpoint), pooled_space_time_relative_l2=relative_l2,
            mean_observed_normalized_rmse=np.mean([row["observed_normalized_rmse"] for row in rows])))
        if cutoff is not None:
            summaries[-1]["mean_endpoint_projection_floor_l2"] = np.mean(
                [row["endpoint_projection_floor_l2"] for row in rows])
        per_time.extend(dict(meta, step=j, time=j / grid.steps, mean_spatial_l2=v)
                        for j, v in enumerate(curves[method] / len(rows), 1))
    return summaries, per_case, per_time


def evaluate(run, destination, device, grids, count):
    if count < 1:
        raise ValueError("Select at least one test case per family")
    seed, batch_size = 4162026, 6
    with new_output(destination) as output:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        network = load_forecaster(run, device=device)
        run_info = read_json(run / "run.json")
        base = FourierTimestral(load_model(base_checkpoint(), device=device), max_mode=network.max_mode).eval()
        cases = {family: physical_cases(family, "test", range(count), seed) for family in FAMILIES}
        summaries, per_case, per_time = [], [], []
        for grid in grids:
            for family in FAMILIES:
                summary, case_rows, time_rows = score_grid(network, cases[family], grid, family, batch_size, base)
                summaries.extend(summary)
                per_case.extend(case_rows)
                per_time.extend(time_rows)
                print(f"{grid.cell(family)}  mean endpoint L2  " +
                      "  ".join(f"{row['method']}={row['mean_endpoint_l2']:.6g}" for row in summary), flush=True)
        csv_table(output / "summary.csv", summaries)
        csv_table(output / "cases.csv", per_case)
        csv_table(output / "time_errors.csv", per_time)
        write_json(output / "evaluation.json", dict(methods=list(dict.fromkeys(r["method"] for r in summaries)),
            base_checkpoint=PRETRAINED[MODEL_ID], split="test", seed=seed,
            first_case=0, cases_per_family=count, batch_size=batch_size, grids=[g.record() for g in grids],
            checkpoint=run_info["checkpoint"], selected_update=run_info["selected_update"], device=device,
            course_device="cpu", torch_version=torch.__version__, numpy_version=np.__version__,
            broadband=False, pulse_family=True, data_max_mode=None,
            forecast_max_mode=network.max_mode,
            previous_checkpoint=None,
            metric="Mean per-case absolute spatial L2 at each positive evaluation time on [0,1]"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, required=True, help="New directory for scores and curves")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cases", type=int, default=200, help="Number of test trajectories per equation")
    args = parser.parse_args()
    evaluate(args.run, args.output, args.device, REFINEMENT_GRIDS, args.cases)


if __name__ == "__main__":
    main()

"""Measure full-forecast latency and final-time error along the fixed k/h refinement."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import platform
from time import perf_counter_ns

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import torch

from data import FAMILIES, HELD_OUT_GRID, REFINEMENT_GRIDS as GRIDS, grid_batch, physical_cases
from experiment import ROOT, csv_table, new_output, read_json, spatial_norm, write_json
from fourier_adamw.solver import DEFAULT_RUN, METHOD, load_forecaster
from methods import course

METHODS = (METHOD, "course")
TEST_SEED = 4162026
ORDER_SEED = 41632


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def measure(method, network, grid, history, records, sync_gpu):
    if sync_gpu:
        torch.cuda.synchronize()
    start = perf_counter_ns()
    if method == METHOD:
        field = network.forecast(history, grid.steps)
    else:
        field = course(history[..., -1], records, grid.steps)
    if sync_gpu:
        torch.cuda.synchronize()
    return field, (perf_counter_ns() - start) / 1e6


def run(output, device, count, repeats, *, checkpoint_run=DEFAULT_RUN):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    checkpoint_run = Path(checkpoint_run).resolve()
    info = read_json(checkpoint_run / "run.json")
    network = load_forecaster(checkpoint_run, device=device)
    warmups = min(6, count)
    with new_output(output) as dest:
        samples = []
        for family in FAMILIES:
            cases = physical_cases(family, "test", range(count), TEST_SEED)
            for grid in GRIDS:
                for case in cases:
                    panel = grid_batch([case], grid)
                    samples.append((grid, panel.history, panel.records, panel.future[..., -1].copy()))
                    if panel.records[0]["case"] < warmups:
                        for method in METHODS:
                            measure(method, network, grid, panel.history, panel.records,
                                    device == "cuda" and method == METHOD)
        del panel
        print(f"Prepared {len(samples)} inputs and warmed both solvers on every mesh.", flush=True)

        rng = np.random.default_rng(ORDER_SEED)
        elapsed = np.empty((len(samples), len(METHODS), repeats))
        errors = np.empty((len(samples), len(METHODS)))
        for repeat in range(repeats):
            for i in rng.permutation(len(samples)):
                grid, history, records, exact = samples[i]
                for j in rng.permutation(len(METHODS)):
                    method = METHODS[j]
                    field, elapsed[i, j, repeat] = measure(method, network, grid, history, records,
                                                          device == "cuda" and method == METHOD)
                    if repeat == 0:
                        if field.shape != (1, grid.points, grid.steps) or not np.isfinite(field).all():
                            raise ValueError(f"Invalid {method} output for {records[0]} on {grid}")
                        errors[i, j] = spatial_norm(field[..., -1] - exact)[0]
                    del field
            print(f"Finished paired timing round {repeat + 1}/{repeats}.", flush=True)

        groups = defaultdict(list)
        details = []
        for i, (grid, _, records, _) in enumerate(samples):
            family, case_id = records[0]["family"], records[0]["case"]
            for j, method in enumerate(METHODS):
                times = elapsed[i, j]
                row = dict(family=family, points=grid.points, steps=grid.steps, method=method,
                           case=case_id, endpoint_l2=errors[i, j], median_ms=np.median(times))
                row.update({f"round_{r}_ms": ms for r, ms in enumerate(times, 1)})
                details.append(row)
                groups[family, grid, method].append(row)

        summaries = []
        for (family, grid, method), rows in groups.items():
            p25, median, p75 = np.percentile([r["median_ms"] for r in rows], [25, 50, 75])
            summaries.append(dict(family=family, points=grid.points, steps=grid.steps, method=method,
                                  device=device if method == METHOD else "cpu", cases=len(rows), repeats=repeats,
                                  median_ms=median, p25_ms=p25, p75_ms=p75,
                                  mean_endpoint_l2=np.mean([r["endpoint_l2"] for r in rows])))
        csv_table(dest / "cases.csv", details)
        csv_table(dest / "summary.csv", summaries)
        device_timing = ("Includes host/device transfers and CUDA synchronization at both timer boundaries. "
                         if device == "cuda" else "Both solvers run on the CPU with one compute thread. ")
        write_json(dest / "experiment.json", dict(
            run=(checkpoint_run.relative_to(ROOT) if checkpoint_run.is_relative_to(ROOT) else checkpoint_run).as_posix(),
            selected_update=info["selected_update"], broadband=False, pulse_family=True,
            forecast_max_mode=network.max_mode,
            checkpoint=info["checkpoint"], split="test", seed=TEST_SEED, first_case=0,
            cases_per_family=count, repeats=repeats, warmup_cases_per_cell=warmups, order_seed=ORDER_SEED,
            grids=[g.record() for g in GRIDS], held_out_grid=HELD_OUT_GRID.record(), batch_size=1,
            model_device=device, cpu=cpu_name(), gpu=torch.cuda.get_device_name() if device == "cuda" else None,
            cpu_threads=1, torch_version=torch.__version__, numpy_version=np.__version__,
            python=platform.python_version(), matmul_precision=torch.get_float32_matmul_precision(),
            reconstruction="Inverse spatial FFT at t=0 and the 32 predicted times, then linear interpolation of fields.",
            timing=("Wall time from in-memory CPU observations to all positive-time fields in CPU memory. "
                    "Includes transforms, inference and reconstruction. " + device_timing +
                    "Cases and meshes shuffled every round, and method order shuffled within each pair."),
            statistics="Median and quartiles across cases of each case's median elapsed milliseconds. "
                       "Mean final-time spatial ell_h^2 error over these same cases, measured after the timer."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="Fourier checkpoint and data configuration")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.cases, args.repeats) < 1:
        parser.error("--cases and --repeats must be positive")
    run(args.output, args.device, args.cases, args.repeats, checkpoint_run=args.run)

"""Print the accuracy, timing and stability numbers quoted in the report."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from data import FINE_GRID, physical_cases
from experiment import ROOT, read_json, read_table
from fourier_adamw.solver import HISTORY_TIMES, METHOD, analyze_modes


def accuracy_summary(directory):
    errors = defaultdict(dict)
    for row in read_table(directory / "summary.csv"):
        key = (row["family"], int(row["points"]), int(row["steps"]))
        errors[key][row["method"]] = float(row["mean_endpoint_l2"])
    reductions = [100 * (1 - group[METHOD] / group["fourier-base"]) for group in errors.values()]
    print(f"Mean reduction in final-time error across {len(errors)} equation–grid pairs: {mean(reductions):.2f}%")


def timing_summary(directory, info):
    times = [float(r["median_ms"]) for r in read_table(directory / "summary.csv") if r["method"] == METHOD]
    print(f"Fine-tuned CPU medians across grids and equations: {min(times):.2f}–{max(times):.2f} ms")
    fine = FINE_GRID
    times_by_case = {
        int(r["case"]): float(r["median_ms"]) for r in read_table(directory / "cases.csv")
        if r["method"] == METHOD and r["family"] == "dispersion"
        and (int(r["points"]), int(r["steps"])) == (fine.points, fine.steps)
    }
    # The solver selects histories from the first canonical snapshot. Sample up to that
    # point using the benchmark's native time spacing and observation precision.
    origin = (fine.history - 1) * fine.dt
    first_index = round((origin + HISTORY_TIMES[0]) / fine.dt)
    sample_times = np.arange(first_index + 1) * fine.dt
    groups = defaultdict(list)
    for initial, case in physical_cases("dispersion", info["split"], sorted(times_by_case), info["seed"]):
        samples = initial.evolve("dispersion", case["coefficient"], sample_times, fine.points)
        first = samples[None, :, -1:].astype(np.complex64)
        _, _, kept, _, _ = analyze_modes(first, max_mode=info["forecast_max_mode"])
        groups[case["shape"]].append((len(kept), times_by_case[case["case"]]))
    for shape, values in groups.items():
        histories, milliseconds = zip(*values)
        print(f"Schrödinger on {fine.points} × {fine.steps}, {shape}: "
              f"median {median(histories):g} histories, {median(milliseconds):.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accuracy", type=Path, default=ROOT / "results/fourier-pulses-accuracy")
    parser.add_argument("--timing", type=Path, default=ROOT / "results/fourier-pulses-timings-cpu")
    parser.add_argument("--stability", type=Path, default=ROOT / "results/fourier-pulses-stability.json")
    args = parser.parse_args()
    accuracy = read_json(args.accuracy / "evaluation.json")
    timing = read_json(args.timing / "experiment.json")
    stability = read_json(args.stability)
    for key in ("checkpoint", "seed", "split"):
        if not (accuracy[key] == timing[key] == stability[key]):
            raise ValueError(f"The three experiments differ on {key}")
    if not (accuracy["cases_per_family"] == timing["cases_per_family"] == stability["cases_per_equation"]):
        raise ValueError("The three experiments use different numbers of cases per equation")
    accuracy_summary(args.accuracy)
    timing_summary(args.timing, timing)
    print(f"Finite forecasts: {stability['finite_forecasts']} of {stability['forecasts']}")
    for family, result in stability["by_equation"].items():
        if not result["finite_forecasts"]:
            print(f"{family}: no finite forecasts")
            continue
        print(f"{family}: median peak norm ratio {result['median_peak_ratio']:.6f}, "
              f"maximum {result['max_peak_ratio']:.6f}")


if __name__ == "__main__":
    main()

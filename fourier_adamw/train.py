"""Fine-tune the public Timestral-5M weights on 32 future fields in Fourier coordinates."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from safetensors.torch import save_file
import torch
from timestral.loading import load_model

from data import FAMILIES, FINE_GRID, TRAIN_GRIDS, grid_batch, pack_fields, physical_cases
from experiment import fingerprints, new_output, write_json
from model import MODEL_ID, PRETRAINED, base_checkpoint, inference_device
from pulses import TENT_REFERENCE_MODES
from .solver import FORECAST_TIMES, HISTORY_TIMES, METHOD, OUTPUTS, PAIRED_MODES, FourierTimestral


TRAIN_POINTS = (32, 64, 128)


@dataclass(frozen=True)
class Recipe:
    seed: int = 4162026
    first_training_case: int = 26000
    batch_size: int = 4
    max_updates: int = 128000
    peak_lr: float = 1e-4
    warmup_updates: int = 100
    decay_updates: int = 6000
    final_lr_fraction: float = .02
    weight_decay: float = .01
    gradient_norm_limit: float = 1.
    validation_every: int = 300
    validation_cases: int = 96
    patience_checks: int = 6
    min_relative_improvement: float = .01


def knot_batch(family, split, indices, seed, points):
    cases = physical_cases(family, split, indices, seed)
    origin = (FINE_GRID.history - 1) * FINE_GRID.dt
    times = origin + np.r_[HISTORY_TIMES, FORECAST_TIMES]
    fields = [initial.evolve(family, record["coefficient"], times, points)
              for initial, record in cases]
    return pack_fields(fields, [record for _, record in cases], OUTPUTS)


def learning_rate(step, recipe):
    warmup = min(1., step / recipe.warmup_updates)
    fraction = min(1., max(0., (step - recipe.warmup_updates) / (recipe.decay_updates - recipe.warmup_updates)))
    cosine = .5 * (1 + math.cos(math.pi * fraction))
    return recipe.peak_lr * warmup * (recipe.final_lr_fraction + (1 - recipe.final_lr_fraction) * cosine)


def train_batch(network, batch, optimizer, rate, clip):
    network.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = rate
    prediction = network.fields_at_knots(batch.history)
    truth = torch.as_tensor(batch.future, dtype=prediction.dtype, device=prediction.device)
    dx = 2 * np.pi / prediction.shape[1]
    norms = torch.linalg.vector_norm(prediction - truth, dim=(1, 2)) * math.sqrt(dx / OUTPUTS)
    loss = norms.sum() / len(norms)
    if not loss.requires_grad:
        # Every case in this batch can lie entirely outside the forecast band.
        return loss.item()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item()


def update_patience(score, reference, checks, min_improvement):
    if score < reference and score <= reference * (1 - min_improvement):
        return score, 0
    return reference, checks + 1


def validation_score(errors, scales):
    if errors.keys() != scales.keys():
        raise ValueError("Validation errors and reference scales must cover the same panels")
    score = float(np.mean([value / max(scales[key], 1e-12) for key, value in errors.items()]))
    if not np.isfinite(score):
        raise FloatingPointError("Non-finite validation score")
    return score


class Validation:
    def __init__(self, recipe):
        self.reference = None
        self.endpoint_reference = None
        self.panels = {}
        self.endpoint_panels = {}
        for family in FAMILIES:
            cases = physical_cases(family, "validation", range(recipe.validation_cases), recipe.seed)
            for grid in TRAIN_GRIDS:
                if grid.steps == FINE_GRID.steps:
                    self.panels[family, grid.points] = [grid_batch(cases[i:i + 8], grid)
                                                       for i in range(0, len(cases), 8)]
            self.endpoint_panels[family] = [knot_batch(family, "validation", range(i, i + 2), recipe.seed,
                                                      FINE_GRID.points)
                                            for i in range(0, 24, 2)]

    @torch.inference_mode()
    def evaluate(self, network):
        network.eval()
        cells, endpoints = {}, {}
        for (family, points), panels in self.panels.items():
            grids = [grid for grid in TRAIN_GRIDS if grid.points == points]
            values = {grid: [] for grid in grids}
            for panel in panels:
                squared = np.abs(network.forecast(panel.history, FINE_GRID.steps) - panel.future) ** 2
                observed = np.abs(panel.history.astype(np.complex128)) ** 2
                for grid in grids:
                    # All three native meshes share the 32 observations and interpolant.
                    stride = FINE_GRID.steps // grid.steps
                    times = slice(stride - 1, None, stride)
                    rmse = np.sqrt(squared[..., times].mean(axis=(1, 2)))
                    scale = np.sqrt(observed[..., times].mean(axis=(1, 2)))
                    values[grid].extend(rmse / np.maximum(scale, 1e-12))
            cells.update({grid.cell(family): float(np.mean(rows)) for grid, rows in values.items()})
        for family, panels in self.endpoint_panels.items():
            errors = []
            for panel in panels:
                prediction = network.fields_at_knots(panel.history)[..., -1]
                truth = torch.from_numpy(panel.future[..., -1]).to(prediction.device)
                norm = torch.linalg.vector_norm(prediction - truth, dim=1) * math.sqrt(2 * np.pi / FINE_GRID.points)
                errors.extend(norm.tolist())
            endpoints[family] = float(np.mean(errors))
        if self.reference is None:
            self.reference = cells.copy()
            self.endpoint_reference = endpoints.copy()
        return dict(score=validation_score(cells, self.reference), cell_errors=cells, **endpoints,
                    fine_endpoint_score=validation_score(endpoints, self.endpoint_reference))


def train(destination, device, recipe):
    if recipe.max_updates < 1:
        raise ValueError("The update limit must be positive")
    with new_output(destination) as output:
        torch.manual_seed(recipe.seed)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        initial = base_checkpoint()
        network = FourierTimestral(load_model(initial), max_mode=PAIRED_MODES).to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=recipe.peak_lr, weight_decay=recipe.weight_decay,
                                      fused=(device == "cuda"))
        validation = Validation(recipe)
        model_dir = output / "model"
        model_dir.mkdir()
        shutil.copyfile(initial / "config.json", model_dir / "config.json")
        shutil.copyfile(initial / "LICENSE", model_dir / "LICENSE")
        pairs = list(product(FAMILIES, TRAIN_POINTS))
        rng = np.random.default_rng(recipe.seed)
        counters = dict.fromkeys(FAMILIES, recipe.first_training_case)
        order, losses = [], []
        best = patience_reference = math.inf
        misses, rate = 0, 0.
        run = dict(representation=METHOD, base=PRETRAINED[MODEL_ID], settings=dict(asdict(recipe), broadband=False, pulse_family=True),
                   training_points=TRAIN_POINTS, validation_reference="update zero on the same pulse cases",
                   selection_metric="Mean of 27 validation RMSE ratios to pretrained Fourier Timestral",
                   selected_errors_metric="Mean endpoint spatial L2 on the first 24 fine-grid validation cases per family",
                   optimizer="AdamW", precision="fp32", device=device,
                   gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                   torch_version=torch.__version__, numpy_version=np.__version__,
                   trainable_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad))
        start = time.perf_counter()
        run.update(data_family="periodic tent and Gaussian pulses", forecast_max_mode=PAIRED_MODES,
                   tent_reference_modes=TENT_REFERENCE_MODES, data_max_mode=None,
                   pulse_width_range=[np.pi/2, np.pi], amplitude_log_uniform=[.25, 4.],
                   speed_magnitude_range=[.25, 1.], diffusivity_and_dispersion_magnitude_range=[.05, .2])
        with (output / "validation.jsonl").open("w", encoding="utf-8") as log:
            for step in range(recipe.max_updates + 1):
                if step:
                    if not order:
                        order = [pairs[i] for i in rng.permutation(len(pairs))]
                    family, points = order.pop()
                    first = counters[family]
                    counters[family] += recipe.batch_size
                    batch = knot_batch(family, "train", range(first, counters[family]), recipe.seed, points)
                    rate = learning_rate(step, recipe)
                    losses.append(train_batch(network, batch, optimizer, rate, recipe.gradient_norm_limit))
                if step % recipe.validation_every and step != recipe.max_updates:
                    continue
                event = validation.evaluate(network)
                score = event["score"]
                patience_reference, misses = update_patience(score, patience_reference, misses,
                                                              recipe.min_relative_improvement)
                if score < best:
                    best = score
                    weights = {k: v.detach().cpu().contiguous() for k, v in network.model.state_dict().items()}
                    save_file(weights, str(model_dir / "model.safetensors"))
                    run.update(selected_update=step, selected_score=score,
                               selected_errors={family: event[family] for family in FAMILIES})
                event.update(update=step, seconds=time.perf_counter() - start, lr=rate,
                             mean_training_loss=float(np.mean(losses)) if losses else None,
                             patience_reference=patience_reference, checks_since_reset=misses)
                log.write(json.dumps(event, allow_nan=False) + "\n")
                log.flush()
                print(f"Update {step:5d}  validation {score:.8f}  patience {misses}/{recipe.patience_checks}",
                      flush=True)
                losses.clear()
                if misses >= recipe.patience_checks:
                    break
        run.update(status="complete", completed_updates=step, checkpoint=fingerprints(model_dir),
                   train_case_next=counters, elapsed_seconds=time.perf_counter() - start,
                   stopping_reason="validation_plateau" if misses >= recipe.patience_checks else "update_limit")
        write_json(output / "run.json", run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--max-updates", type=int, default=Recipe.max_updates)
    args = parser.parse_args()
    train(args.run, inference_device(args.device), Recipe(max_updates=args.max_updates))


if __name__ == "__main__":
    main()

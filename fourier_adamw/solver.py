"""Forecast each active spatial Fourier mode at 32 fixed times in (0, 1]."""

from operator import index
from pathlib import Path

import numpy as np
import torch
from timestral.loading import load_model

from experiment import ROOT, fingerprints, read_json
from model import MODEL_ID, PRETRAINED, inference_device


METHOD = "fourier-adamw-32"
DEFAULT_RUN = ROOT / "runs" / "fourier-pulses-paired"
OUTPUTS = 32
OBSERVATION_RATE = 256
HISTORY_TIMES = np.arange(1 - OUTPUTS, 1) / OBSERVATION_RATE
FORECAST_TIMES = np.arange(1, OUTPUTS + 1) / OUTPUTS
PAIRED_MODES = "paired"


def mode_limit(max_mode, points):
    return (points - 1) // 2 if max_mode == PAIRED_MODES else max_mode


def canonical_history(history, steps):
    """Select the 32 observation times ending at zero from fields spaced 1/steps apart."""
    if history.ndim != 3 or steps < 1:
        raise ValueError("Expected (case, spatial point, time) observations and a positive frame count")
    times_back = np.arange(OUTPUTS - 1, -1, -1)
    positions = (history.shape[-1] - 1) * OBSERVATION_RATE - times_back * steps
    if positions[0] < 0:
        raise ValueError("The history must cover times -31/256 through 0")
    left, remainder = np.divmod(positions, OBSERVATION_RATE)
    if not remainder.any():
        return history[..., left]
    right = np.minimum(left + 1, history.shape[-1] - 1)
    return history[..., left] + (remainder / OBSERVATION_RATE) * (history[..., right] - history[..., left])


def analyze_modes(samples, max_mode=None):
    """Return the spectrum and normalized traces of active nonconstant modes."""
    if np.iscomplexobj(samples):
        spectrum = np.fft.fft(samples.astype(np.complex128), axis=1, norm="forward")
    else:
        spectrum = np.fft.rfft(samples.astype(np.float64), axis=1, norm="forward")
    first = spectrum[..., 0]
    active = np.abs(first) > 1e-7 * np.abs(first).max(axis=1, keepdims=True)
    max_mode = mode_limit(max_mode, samples.shape[1])
    if max_mode is not None:
        bins = np.arange(first.shape[1])
        active &= np.minimum(bins, samples.shape[1] - bins) <= max_mode
    active[:, 0] = False
    rows, modes = np.nonzero(active)
    scale = first[rows, modes, None]
    traces = np.ascontiguousarray(spectrum[rows, modes] / scale, dtype=np.complex64)
    return spectrum, rows, modes, scale, traces


def interpolate(last, knots, steps):
    """Interpolate along the last axis through t=0 and the 32 forecast times."""
    path = torch.cat((last[..., None], knots), dim=-1)
    positions = OUTPUTS * torch.arange(1, steps, device=knots.device)
    left = positions // steps
    weight = (positions % steps).to(knots.real.dtype) / steps
    lower = path[..., left]
    between = lower + weight * (path[..., left + 1] - lower)
    return torch.cat((between, knots[..., -1:]), dim=-1)


class FourierTimestral(torch.nn.Module):
    def __init__(self, model, *, max_mode=None):
        super().__init__()
        self.model = model
        self.max_mode = max_mode

    @property
    def device(self):
        return next(self.model.parameters()).device

    def forward(self, traces):
        """Predict one patch from the real and imaginary observations of each mode."""
        rows = torch.stack((traces.real, traces.imag), dim=1).flatten(0, 1)
        groups = torch.arange(len(traces), device=traces.device).repeat_interleave(2)
        quantiles = self.model.predict_block(rows, torch.ones_like(rows, dtype=torch.bool), groups, horizon_patches=1)
        median = quantiles[..., self.model.config.median_index].reshape(len(traces), 2, OUTPUTS)
        return torch.complex(median[:, 0], median[:, 1])

    def fields_at_knots(self, history):
        """Differentiable reconstruction for the training loss on 32 target fields."""
        spectrum, rows, modes, scale, traces = analyze_modes(history, self.max_mode)
        values = torch.from_numpy(traces).to(self.device)
        future = values.new_zeros((*spectrum.shape[:2], OUTPUTS))
        future[:, 0, :] = torch.as_tensor(spectrum[:, 0, -1, None], dtype=values.dtype, device=self.device)
        if len(rows):
            indices = (torch.from_numpy(rows).to(self.device), torch.from_numpy(modes).to(self.device))
            scales = torch.as_tensor(scale, dtype=values.dtype, device=self.device)
            if self.max_mode == PAIRED_MODES:
                # Each real/imaginary pair attends only to itself, as in forecast().
                predictions = torch.cat([self(chunk) for chunk in values.split(48)])
            else:
                predictions = self(values)
            future[indices] = scales * predictions
        if np.iscomplexobj(history):
            return torch.fft.ifft(future, dim=1, norm="forward")
        return torch.fft.irfft(future, n=history.shape[1], dim=1, norm="forward")

    @torch.inference_mode()
    def forecast(self, history, steps):
        """Forecast at t=1/steps, ..., 1 from (case, space, time) observations spaced 1/steps apart."""
        steps = index(steps)
        samples = canonical_history(np.asarray(history), steps)
        spectrum, rows, modes, scale, traces = analyze_modes(samples, self.max_mode)
        coefficients = np.zeros((*spectrum.shape[:2], OUTPUTS + 1), dtype=np.complex128)
        coefficients[:, 0, :] = spectrum[:, 0, -1, None]  # All three equations conserve the mean.
        coefficients[rows, modes, 0] = spectrum[rows, modes, -1]
        for start in range(0, len(rows), 48):
            take = slice(start, start + 48)
            values = torch.from_numpy(traces[take]).to(self.device)
            coefficients[rows[take], modes[take], 1:] = scale[take] * self(values).cpu().numpy()
        if np.iscomplexobj(samples):
            fields = np.fft.ifft(coefficients, axis=1, norm="forward")
        else:
            fields = np.fft.irfft(coefficients, n=samples.shape[1], axis=1, norm="forward")
        profiles = torch.from_numpy(fields)
        return interpolate(profiles[..., 0], profiles[..., 1:], steps).numpy()


def load_forecaster(run=DEFAULT_RUN, *, device="cpu"):
    """Load and verify the selected Fourier checkpoint from a run directory."""
    run = Path(run)
    info = read_json(run / "run.json")
    if info.get("representation") != METHOD or info.get("base") != PRETRAINED[MODEL_ID]:
        raise ValueError(f"Expected a 32-output Fourier AdamW Timestral-5M run in {run}")
    if info["checkpoint"] != fingerprints(run / "model"):
        raise ValueError(f"Checkpoint files differ from the run record in {run}")
    model = load_model(run / "model", device=inference_device(device))
    return FourierTimestral(model, max_mode=info.get("forecast_max_mode")).eval()

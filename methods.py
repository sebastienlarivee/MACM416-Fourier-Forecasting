"""Finite-difference benchmarks for the known equations."""

import numpy as np

from data import HORIZON, spatial_grid


def lax_wendroff(last, speed, dt, horizon=HORIZON):
    dx = 2 * np.pi / len(last)
    substeps = max(1, int(np.ceil(abs(speed) * dt / (.8 * dx))))
    courant = speed * dt / (dx * substeps)
    field = last.astype(np.float64)
    frames = []
    for _ in range(horizon):
        for _ in range(substeps):
            left, right = np.roll(field, 1), np.roll(field, -1)
            field = (field - .5 * courant * (right - left)
                     + .5 * courant**2 * (right - 2 * field + left))
        frames.append(field)
    return np.stack(frames, axis=-1)


def crank_nicolson(last, coefficient, dt, dispersive, horizon=HORIZON):
    # Fourier diagonalization of the centered finite-difference Laplacian.
    dx = 2 * np.pi / len(last)
    _, wave = spatial_grid(len(last))
    eigenvalues = -4 * np.sin(wave * dx / 2)**2 / dx**2
    rate = (1j if dispersive else 1.) * coefficient * eigenvalues
    gain = (1 + dt * rate / 2) / (1 - dt * rate / 2)
    spectrum = np.fft.fft(last.astype(np.complex128))
    field = np.fft.ifft(spectrum[:, None] * gain[:, None]**np.arange(1, horizon + 1), axis=0)
    return field if dispersive else field.real


def course(last_frames, records, horizon=HORIZON):
    frames = []
    for last, record in zip(last_frames, records, strict=True):
        family, c, dt = record["family"], record["coefficient"], record["dt"]
        if family == "advection":
            future = lax_wendroff(last, c, dt, horizon)
        else:
            future = crank_nicolson(last, c, dt, {"heat": False, "dispersion": True}[family], horizon)
        frames.append(future)
    return np.stack(frames)

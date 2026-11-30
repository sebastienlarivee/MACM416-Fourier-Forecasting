"""Periodic tent and Gaussian reference solutions on [0, 2π)."""

from dataclasses import dataclass

import numpy as np


TENT_REFERENCE_MODES = 8191


@dataclass(frozen=True)
class Pulse:
    shape: str
    width: float
    center: float
    amplitude: float

    def profile(self, x):
        y = (x - self.center + np.pi) % (2 * np.pi) - np.pi
        if self.shape == "tent":
            return self.amplitude * np.maximum(0., 1 - np.abs(y) / self.width)
        return self.amplitude * sum(np.exp(-4 * np.log(2) * ((y + 2*np.pi*j) / self.width)**2)
                                    for j in range(-3, 4))

    def evolve(self, family, coefficient, times, points, *, tent_modes=TENT_REFERENCE_MODES):
        x = 2 * np.pi * np.arange(points)[:, None] / points
        if family == "advection":
            return self.profile(x - coefficient * times)

        # Sample the physical series after evolution, including modes above the mesh Nyquist bin.
        # For the minimum Gaussian width the coefficients beyond 32 are already below 1e-90.
        limit = tent_modes if self.shape == "tent" else 32
        positive_times = times[times > 0]
        if family == "heat" and positive_times.size:
            limit = min(limit, int(np.ceil(np.sqrt(40 / (coefficient * positive_times.min())))))
        length = points * ((2 * limit + points) // points)
        modes = np.rint(np.fft.fftfreq(length, d=1/length)).astype(int)
        if self.shape == "tent":
            envelope = self.width / (2*np.pi) * np.sinc(modes * self.width / (2*np.pi))**2
        else:
            alpha = 4 * np.log(2) / self.width**2
            envelope = np.exp(-modes**2 / (4*alpha)) / np.sqrt(4*np.pi*alpha)
        initial = self.amplitude * envelope * np.exp(-1j * self.center * modes)
        initial[np.abs(modes) > limit] = 0.
        rate = -(1j if family == "dispersion" else 1.) * coefficient * modes**2

        # On each uniform time interval advance the exact modal factors by multiplication.
        folds = np.empty((len(times), points), dtype=np.complex128)
        breaks = np.flatnonzero(np.abs(np.diff(times, n=2)) > 1e-13) + 2
        for block in np.split(np.arange(len(times)), breaks):
            values = initial * np.exp(rate * times[block[0]])
            if len(block) > 1:
                gain = np.exp(rate * (times[block[1]] - times[block[0]]))
            for index in block:
                folds[index] = values.reshape(-1, points).sum(axis=0)
                if index != block[-1]:
                    values *= gain
        field = np.fft.ifft(folds, axis=1, norm="forward").T
        if np.any(times == 0):
            field[:, times == 0] = self.profile(x)
        return field if family == "dispersion" else field.real


def draw_pulse(family, rng, case):
    # Consecutive pairs balance the profiles in every four-case batch and split.
    shape = ("tent", "gaussian")[case % 2]
    pulse = Pulse(shape, rng.uniform(np.pi/2, np.pi), rng.uniform(0, 2*np.pi),
                  np.exp(rng.uniform(np.log(.25), np.log(4))))
    bounds = (.25, 1.) if family == "advection" else (.05, .2)
    coefficient = rng.uniform(*bounds)
    if family != "heat":
        coefficient *= rng.choice((-1, 1))
    return pulse, dict(family=family, shape=shape, coefficient=coefficient, center=pulse.center,
                       width=pulse.width, amplitude=pulse.amplitude)

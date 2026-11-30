"""Generate the report's periodic PDE cases and sample their exact solutions on a grid."""

from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np

from pulses import draw_pulse

FAMILIES = ("advection", "heat", "dispersion")
SPLITS = ("train", "validation", "test")
HORIZON = 32


@dataclass
class Batch:
    history: np.ndarray  # (case, space, time), rounded like observations
    future: np.ndarray   # exact reference in double precision
    records: list[dict]


@cache
def spatial_grid(points):
    return (2 * np.pi / points) * np.arange(points), np.fft.fftfreq(points, d=1 / points)


@dataclass(frozen=True)
class Grid:
    points: int
    steps: int

    @property
    def history(self):
        return self.steps // 8

    @property
    def dt(self):
        return 1 / self.steps

    def cell(self, family):
        return f"{family}/{self.points}x{self.steps}"

    def record(self):
        return dict(points=self.points, steps=self.steps, history=self.history, dt=self.dt)


TRAIN_GRIDS = tuple(Grid(n, t) for n, t in product((32, 64, 128), (256, 512, 1024)))
FINE_GRID = Grid(128, 1024)
HELD_OUT_GRID = Grid(96, 768)
REFINEMENT_GRIDS = tuple(sorted((g for g in (*TRAIN_GRIDS, HELD_OUT_GRID) if g.steps == 8 * g.points),
                                key=lambda g: g.points))


def physical_cases(family, split, indices, seed):
    """The same seed, split, equation and case number give the same problem on every grid."""
    cases = []
    for index in indices:
        key = (seed, SPLITS.index(split), FAMILIES.index(family), int(index))
        rng = np.random.default_rng(np.random.SeedSequence(key))
        initial, record = draw_pulse(family, rng, int(index))
        record.update(split=split, case=int(index), dt=FINE_GRID.dt)
        cases.append((initial, record))
    return cases


def pack_fields(fields, records, history):
    fields = np.stack(fields)
    precision = np.complex64 if np.iscomplexobj(fields) else np.float32
    return Batch(np.ascontiguousarray(fields[..., :history], dtype=precision),
                 np.ascontiguousarray(fields[..., history:]), records)


def grid_batch(cases, grid):
    origin = (FINE_GRID.history - 1) * FINE_GRID.dt
    times = origin + np.arange(1 - grid.history, grid.steps + 1) * grid.dt
    fields, records = [], []
    for initial, record in cases:
        fields.append(initial.evolve(record["family"], record["coefficient"], times, grid.points))
        records.append(dict(record, dt=grid.dt))
    return pack_fields(fields, records, grid.history)

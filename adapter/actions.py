"""Reference implementation of the dual-view experiment's four active channels.

All tensors here are nested tuples. The reference uses one row per time slot
to make the order of padding, normalization and channel selection visible.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist, isfinite
from numbers import Real

CHANNELS = (0, 1, 2, 28)
WIDTH = 30
STRIDE = 4
LATENTS_PER_CHUNK = 4
ZERO = (0.0,) * len(CHANNELS)


def _row(values: Sequence[float], width: int) -> tuple[float, ...]:
    row = tuple(values)
    if len(row) != width or not all(isinstance(x, Real) and not isinstance(x, bool)
                                    and isfinite(x) for x in row):
        raise ValueError(f"Expected {width} finite numbers")
    return tuple(map(float, row))


@dataclass(frozen=True)
class Quantiles:
    """Four training-only quantiles in [x, y, z, gripper] order."""

    low: tuple[float, ...]
    high: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "low", _row(self.low, 4))
        object.__setattr__(self, "high", _row(self.high, 4))
        if any(h <= l or not isfinite(h - l) for l, h in zip(self.low, self.high)):
            raise ValueError("Each active channel needs q99 > q01")

    def normalize(self, action: Sequence[float]) -> tuple[float, ...]:
        """Normalize in physical channel order, then mask inactive slots."""
        result = [0.0] * WIDTH
        for slot, x, lo, hi in zip(CHANNELS, _row(action, 4), self.low, self.high):
            value = 2.0 * (x - lo) / (hi - lo + 1e-6) - 1.0
            result[slot] = min(1.5, max(-1.5, value))
        return tuple(result)

    def as_norm_stat(self) -> dict:
        """Return the JSON-compatible 30-channel layout used by the patch."""
        def scatter(xs):
            row = [0.0] * WIDTH
            for index, x in zip(CHANNELS, xs):
                row[index] = x
            return row
        return {"norm_stat": {"q01": scatter(self.low), "q99": scatter(self.high)}}


def trim_bounds(actions: Sequence[Sequence[float]]) -> tuple[int, int]:
    """Keep up to 3 leading and 8 trailing idle frames, then trim to 1 + 4k.

    These thresholds match the recorded preprocessing, in metres and gripper
    command units. Use the same half-open bounds for both synchronized views.
    """
    rows = [_row(row, 4) for row in actions]
    moves = [i for i, (a, b) in enumerate(zip(rows, rows[1:]))
             if dist(a[:3], b[:3]) > 1e-4 or abs(a[3] - b[3]) > 0.1]
    if not moves:
        raise ValueError("No motion found")
    start = max(0, moves[0] - 3)
    end = min(len(rows), moves[-1] + 1 + 8)
    if end - start < 5:
        raise ValueError("Fewer than five frames after trimming")
    return start, end - (end - start - 1) % STRIDE


def training_slots(actions: Sequence[Sequence[float]], stats: Quantiles):
    """Pad in raw space before normalization, with one final unpaired frame."""
    if len(actions) < 5 or (len(actions) - 1) % STRIDE:
        raise ValueError("Expected T = 1 + 4k aligned frames, k >= 1")
    rows = [_row(row, 4) for row in actions]
    return (stats.normalize(ZERO),) * STRIDE + tuple(map(stats.normalize, rows[:-1]))


def active_slots(block: Sequence[Sequence[float]], *, first: bool):
    """Select valid rows from one time-major (16,30) model block for scoring.

    This function keeps values normalized. The model never sends its condition
    group to the evaluator as a physical target.
    """
    if len(block) != LATENTS_PER_CHUNK * STRIDE or not isinstance(first, bool):
        raise ValueError("Expected a full chunk and a boolean first flag")
    rows = [_row(row, WIDTH) for row in block]
    return tuple(tuple(x[i] for i in CHANNELS) for x in rows[STRIDE if first else 0:])


def chunk_sizes(frames: int) -> tuple[int, ...]:
    """Count scored targets per call, including the partial last call."""
    if type(frames) is not int or frames < 5 or (frames - 1) % STRIDE:
        raise ValueError("Expected an integer aligned frame count")
    first = min(STRIDE * (LATENTS_PER_CHUNK - 1), frames - 1)
    full, tail = divmod(frames - 1 - first, STRIDE * LATENTS_PER_CHUNK)
    return (first,) + (STRIDE * LATENTS_PER_CHUNK,) * full + ((tail,) if tail else ())


if __name__ == "__main__":
    # Synthetic example only. Fit quantiles to your own training split.
    stats = Quantiles((0.3, -0.4, 0.2, 0), (0.6, 0.1, 0.65, 255))
    slots = training_slots([(0.45, 0.0, 0.4, 0.0)] * 29, stats)
    print("Synthetic raw-zero condition:", [round(slots[0][i], 4) for i in CHANNELS])
    print("Normalized zero condition:    ", [0.0] * 4)
    print("29 frames -> targets by chunk:", chunk_sizes(29))

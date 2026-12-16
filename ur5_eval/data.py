"""Read the five public CSVs and check the experiment's structural invariants."""

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, get_type_hints

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Trial:
    trial: int
    stages: int
    carry: str
    stop: str
    disturbed: int
    chunks: int
    writes: int
    last_close: int
    wall_ms: float

    @property
    def success(self) -> bool:
        return self.stages == 4

    @property
    def release(self) -> bool:
        return self.stop == "black_release"


@dataclass(frozen=True)
class Chunk:
    trial: int
    chunk: int
    writes: int
    captures: int
    measured: int
    infer_ms: float
    infer_server_ms: float
    execution_ms: float
    kv_ms: float | None
    kv_server_ms: float | None
    cycle_ms: float | None
    bridge_ms: float | None
    within_mean_ms: float | None
    age_ms: float


@dataclass(frozen=True)
class Retry:
    split: str
    case_id: int
    closure: int
    closed_steps: int
    open_steps: int
    closed_ms: float | None
    retry_ms: float | None


@dataclass(frozen=True)
class Replay:
    history: str
    checkpoint: int
    video_cfg: int
    video_steps: int
    action_steps: int
    xyz_mae_mm: float
    close_f1: float
    cycle_s: float


@dataclass(frozen=True)
class Padding:
    scene: int
    pairs: int
    first_a_mm: float
    first_b_mm: float
    first_wins: int
    mae_a_mm: float
    mae_b_mm: float
    mae_wins: int


@dataclass(frozen=True)
class Study:
    trials: list[Trial]
    chunks: list[Chunk]
    recovery: list[Retry]
    offline: list[Replay]
    padding: list[Padding]


T = TypeVar("T")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _parse(raw: str, kind: type):
    if kind is str:
        return raw
    if kind is int:
        if not re.fullmatch(r"[0-9]+", raw):
            raise ValueError("expected a nonnegative integer")
        return int(raw)
    if raw == "" and kind == (float | None):
        return None
    number = float(raw)
    if not math.isfinite(number) or number < 0:
        raise ValueError("expected a finite nonnegative number")
    return number


def _read(path: Path, cls: type[T]) -> list[T]:
    columns = get_type_hints(cls)
    result = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        _require(next(reader, None) == list(columns), f"{path.name}: unexpected header")
        for row in reader:
            location = f"{path.name}:{reader.line_num}"
            _require(len(row) == len(columns), f"{location}: unexpected column count")
            values = []
            for value, (name, kind) in zip(row, columns.items()):
                try:
                    values.append(_parse(value, kind))
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid {name}") from exc
            result.append(cls(*values))
    return result


def _check_chunks(t: Trial, rows: list[Chunk]) -> None:
    ctx = f"trial {t.trial}"
    _require(2 <= t.chunks <= 64 and len(rows) == t.chunks, f"{ctx}: chunk count")
    _require(sum(c.writes for c in rows) == t.writes, f"{ctx}: write count")
    if t.stop == "chunk_limit":
        _require(t.chunks == 64 and t.writes == 1020, f"{ctx}: incomplete budget")
    elapsed = 0.0
    for i, c in enumerate(rows, 1):
        loc = f"{ctx}, chunk {i}"
        _require(c.chunk == i, f"{loc}: missing, duplicate or out of order")
        capacity = 12 if i == 1 else 16
        terminal = i == t.chunks
        _require(0 < c.writes <= capacity, f"{loc}: invalid writes")
        _require(c.writes - 1 <= c.measured <= c.captures <= c.writes, f"{loc}: feedback counts")
        _require((c.within_mean_ms is None) == (c.writes == 1), f"{loc}: within-chunk mean")
        _require(0 < c.infer_server_ms <= c.infer_ms <= c.age_ms, f"{loc}: inference times")
        _require(c.execution_ms > 0, f"{loc}: execution span")
        if c.within_mean_ms is not None:
            _require(
                0 < c.within_mean_ms * (c.writes - 1) <= c.execution_ms,
                f"{loc}: write intervals exceed span",
            )
        timing = (c.kv_ms, c.kv_server_ms, c.cycle_ms, c.bridge_ms)
        if terminal:
            _require(all(x is None for x in timing), f"{loc}: terminal chunk has a successor")
            elapsed += c.infer_ms + c.execution_ms
        else:
            _require(c.measured == capacity, f"{loc}: incomplete nonterminal chunk")
            if None in timing:
                raise ValueError(f"{loc}: missing writeback or cycle")
            _require(0 < c.kv_server_ms <= c.kv_ms < c.bridge_ms, f"{loc}: writeback timing")
            _require(
                c.infer_ms + c.execution_ms + c.kv_ms <= c.cycle_ms,
                f"{loc}: disjoint phases exceed cycle",
            )
            elapsed += c.cycle_ms
    _require(elapsed <= t.wall_ms, f"{ctx}: phases exceed PC elapsed time")


def validate(study: Study) -> None:
    """Reject broken joins and truncated exports before selecting denominators."""
    groups = {t.trial: [] for t in study.trials}
    _require(sorted(t.trial for t in study.trials) == list(range(1, 21)), "expected trials 1..20")
    for c in study.chunks:
        _require(c.trial in groups, "orphan chunk")
        groups[c.trial].append(c)

    stops = {"black_release", "chunk_limit", "control_deadline", "gripper_deadline", "state_check"}
    for t in study.trials:
        ctx = f"trial {t.trial}"
        _require(t.stop in stops and t.disturbed in (0, 1), f"{ctx}: stop or disturbance flag")
        _require(0 < t.last_close <= t.writes, f"{ctx}: last closure index")
        _require(re.fullmatch(r"E*RE*[GY]?", t.carry) is not None, f"{ctx}: carry sequence")
        _require(
            t.stages in (2, 3, 4) and (t.stages >= 3) == ("G" in t.carry),
            f"{ctx}: stages inconsistent with carry sequence",
        )
        _check_chunks(t, groups[t.trial])

    # A completed retry starts with an empty closure and has a later closure.
    expected = Counter(
        (t.trial, i) for t in study.trials for i, mark in enumerate(t.carry[:-1], 1) if mark == "E"
    )
    live = Counter((r.case_id, r.closure) for r in study.recovery if r.split == "live")
    _require(expected == live, "retry rows do not match completed empty-close events")
    for split, size in (("train", 6), ("val", 1)):
        ids = sorted(r.case_id for r in study.recovery if r.split == split)
        _require(ids == list(range(1, size + 1)), f"missing or repeated {split} event")
    for r in study.recovery:
        _require(r.closure > 0 and min(r.closed_steps, r.open_steps) > 0, "invalid retry interval")
        if r.split == "live":
            _require(
                r.closed_ms is not None and r.retry_ms is not None and 0 < r.closed_ms < r.retry_ms,
                "invalid live retry time",
            )
        else:
            _require(
                r.split in ("train", "val") and r.closed_ms is None and r.retry_ms is None,
                "invalid demonstration retry",
            )

    conditions = {
        ("model", step, 5, 5, 10) for step in (60, 100, 140, 180, 200, 220, 240, 260, 280, 300)
    }
    conditions.update(("demo", step, 5, 5, 10) for step in (180, 220, 260, 300))
    conditions.update(
        {
            ("model", 220, 1, 5, 10),
            ("model", 260, 1, 5, 10),
            ("model", 260, 3, 5, 10),
            ("model", 260, 1, 3, 5),
        }
    )
    keys = [
        (r.history, r.checkpoint, r.video_cfg, r.video_steps, r.action_steps) for r in study.offline
    ]
    _require(len(keys) == len(conditions) and set(keys) == conditions, "unexpected replay grid")
    for row in study.offline:
        _require(0 <= row.close_f1 <= 1 and row.cycle_s > 0, "invalid replay metric")

    _require(
        sorted(r.scene for r in study.padding) == [1, 2, 3, 4, 5], "expected five padding scenes"
    )
    for p in study.padding:
        _require(p.pairs == 5, "expected five paired seeds per scene")
        for a, b, wins in (
            (p.first_a_mm, p.first_b_mm, p.first_wins),
            (p.mae_a_mm, p.mae_b_mm, p.mae_wins),
        ):
            _require(0 <= wins <= p.pairs, "padding wins exceed pairs")
            if wins in (0, p.pairs):
                _require((b < a) == (wins == p.pairs), "padding mean contradicts win count")


def load(directory: Path = DEFAULT_DATA) -> Study:
    study = Study(
        _read(directory / "trials.csv", Trial),
        _read(directory / "chunks.csv", Chunk),
        _read(directory / "recovery.csv", Retry),
        _read(directory / "offline.csv", Replay),
        _read(directory / "padding.csv", Padding),
    )
    validate(study)
    return study

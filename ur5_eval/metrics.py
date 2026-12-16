"""Task, event and timing metrics. Each calculation states its sampling unit."""

from collections import Counter
from dataclasses import asdict
from math import fsum, sqrt
from statistics import fmean, median, quantiles

from .data import Chunk, Padding, Replay, Retry, Study, Trial


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 6) if n else None


def wilson95(hits: int, n: int) -> list[float]:
    """Two-sided Wilson score interval under an independent-trial approximation."""
    if not 0 <= hits <= n or not n:
        raise ValueError("expected 0 <= hits <= n, n > 0")
    z = 1.959963984540054
    p = hits / n
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    radius = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return [round(max(0, center - radius), 6), round(min(1, center + radius), 6)]


def _spread(values) -> dict:
    values = list(values)
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": len(values), "min": min(values), "median": median(values), "max": max(values)}


def release_proxy(trials: list[Trial]) -> dict:
    """Compare the location-based stop signal with human-scored completion."""
    tp = sum(t.release and t.success for t in trials)
    fp = sorted(t.trial for t in trials if t.release and not t.success)
    fn = sorted(t.trial for t in trials if not t.release and t.success)
    tn = len(trials) - tp - len(fp) - len(fn)
    return {
        "positive": tp + len(fp),
        "tp": tp,
        "fp": len(fp),
        "fn": len(fn),
        "tn": tn,
        "false_positive_trials": fp,
        "false_negative_trials": fn,
        "precision": _rate(tp, tp + len(fp)),
        "recall": _rate(tp, tp + len(fn)),
    }


def outcomes(trials: list[Trial]) -> dict:
    successful = [t for t in trials if t.success]
    clean = [t for t in trials if not t.disturbed]
    clean_hits = sum(t.success for t in clean)
    failed = [t for t in trials if not t.success]
    stages = ["red_carried", "red_in_brown", "green_carried", "green_in_black"]
    reached = {key: sum(t.stages >= i for t in trials) for i, key in enumerate(stages, 1)}
    # The stop event and the observed task error answer different questions.
    details = [
        {
            "trial": t.trial,
            "stop": t.stop,
            "stages": t.stages,
            "carry": t.carry,
            "group": "wrong_object" if "Y" in t.carry else t.stop,
        }
        for t in sorted(failed, key=lambda x: x.trial)
    ]
    failures = Counter(row["group"] for row in details)
    return {
        "trials": len(trials),
        "successes": len(successful),
        "success_rate": _rate(len(successful), len(trials)),
        "wilson95": wilson95(len(successful), len(trials)),
        "disturbed_trials": sorted(t.trial for t in trials if t.disturbed),
        "excluding_disturbance": {
            "successes": clean_hits,
            "trials": len(clean),
            "success_rate": _rate(clean_hits, len(clean)),
        },
        "milestones": reached,
        "milestone_fraction": _rate(sum(reached.values()), len(stages) * len(trials)),
        "release_proxy": release_proxy(trials),
        "failure_groups": dict(sorted(failures.items())),
        "failure_trials": details,
        "successful_transfer_steps": _spread(t.writes - t.last_close for t in successful),
        "budget_stops": [
            {"trial": t.trial, "steps_after_last_close": t.writes - t.last_close}
            for t in failed
            if t.stop == "chunk_limit"
        ],
    }


def recovery(trials: list[Trial], events: list[Retry]) -> dict:
    """Summarize completed empty-to-reclose events separately from rollouts."""
    live = [r for r in events if r.split == "live"]
    retried = {r.case_id for r in live}
    post_red = [t for t in trials if t.carry.partition("R")[2].startswith("E")]
    summary = {}
    for split in ("train", "val", "live"):
        group = [r for r in events if r.split == split]
        summary[split] = {
            "cases": len({r.case_id for r in group}),
            "closed_steps": _spread(r.closed_steps for r in group),
            "open_steps": _spread(r.open_steps for r in group),
            "retry_steps": _spread(r.closed_steps + r.open_steps for r in group),
        }
    return {
        "closure_counts": dict(sorted(Counter("".join(t.carry for t in trials)).items())),
        "empty_without_reclose": sorted(t.trial for t in trials if t.carry.endswith("E")),
        "retried_trials": sorted(retried),
        "successful_retry_trials": sorted(
            t.trial for t in trials if t.trial in retried and t.success
        ),
        "empty_immediately_after_red": {
            "trials": len(post_red),
            "later_carried_green": sum("G" in t.carry for t in post_red),
            "completed_task": sum(t.success for t in post_red),
        },
        "completed_events": summary,
        "live_closed_ms": _spread(e.closed_ms for e in live),
        "live_retry_ms": _spread(e.retry_ms for e in live),
    }


def _latency(values) -> dict:
    values = list(values)
    if not values:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    p95 = quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]
    return {
        "n": len(values),
        "mean_ms": round(fmean(values), 4),
        "p50_ms": round(median(values), 4),
        "p95_ms": round(p95, 4),
    }


def timing(trials: list[Trial], chunks: list[Chunk]) -> dict:
    """Server timings sit inside client timings. Only disjoint spans enter the budget."""
    updates = [c for c in chunks if c.kv_ms is not None]
    wall = fsum(t.wall_ms for t in trials)
    budget = {
        "inference": fsum(c.infer_ms for c in chunks),
        "writeback": fsum(c.kv_ms for c in updates),
        "execution": fsum(c.execution_ms for c in chunks),
    }
    budget["other"] = wall - fsum(budget.values())
    intervals = sum(c.writes - 1 for c in chunks)
    gap_time = fsum(c.within_mean_ms * (c.writes - 1) for c in chunks if c.writes > 1)
    writes = sum(c.writes for c in chunks)
    return {
        "wall_s": round(wall / 1000, 6),
        "writes": writes,
        "captures": sum(c.captures for c in chunks),
        "measurements": sum(c.measured for c in chunks),
        "writes_per_s": round(1000 * writes / wall, 4),
        "within_chunk": {
            "n": intervals,
            "mean_ms": round(gap_time / intervals, 4),
            "writes_per_s": round(1000 * intervals / gap_time, 4),
        },
        "budget": {
            k: {"seconds": round(v / 1000, 6), "fraction": _rate(v, wall)}
            for k, v in budget.items()
        },
        "latency": {
            "inference_round_trip": _latency(c.infer_ms for c in chunks),
            "inference_server": _latency(c.infer_server_ms for c in chunks),
            "writeback_round_trip": _latency(c.kv_ms for c in updates),
            "writeback_server": _latency(c.kv_server_ms for c in updates),
            "writeback_outside_server": _latency(c.kv_ms - c.kv_server_ms for c in updates),
            "request_cycle": _latency(c.cycle_ms for c in updates),
            "first_cycle_12": _latency(c.cycle_ms for c in updates if c.chunk == 1),
            "regular_cycle_16": _latency(c.cycle_ms for c in updates if c.writes == 16),
            "between_chunk_writes": _latency(c.bridge_ms for c in updates),
            "later_observation_age": _latency(c.age_ms for c in chunks if c.chunk > 1),
        },
    }


def replay(rows: list[Replay]) -> dict:
    """Rebuild the experiment's ranking from rounded aggregate measurements."""
    groups = {"standard": [], "demo_history": [], "sampling": []}
    for r in rows:
        if r.history == "demo":
            key = "demo_history"
        else:
            key = "standard" if r.video_cfg == 5 else "sampling"
        score = r.xyz_mae_mm + 50 * (1 - r.close_f1)
        groups[key].append({**asdict(r), "score": round(score, 3)})
    for group in groups.values():
        group.sort(key=lambda r: r["score"])
    baseline = next(r for r in groups["standard"] if r["checkpoint"] == 260)
    selected = next(
        r
        for r in groups["sampling"]
        if r["checkpoint"] == 260
        and r["video_cfg"] == 1
        and r["video_steps"] == 3
        and r["action_steps"] == 5
    )
    return {
        "tables": groups,
        "baseline": baseline,
        "deployed": selected,
        "local_cycle_speedup": round(baseline["cycle_s"] / selected["cycle_s"], 4),
    }


def paired_padding(scenes: list[Padding]) -> dict:
    """Pool scene-level means by pair counts. Individual seeds are not available."""
    n = sum(s.pairs for s in scenes)

    def pool(field):
        return round(fsum(getattr(s, field) * s.pairs for s in scenes) / n, 6)

    return {
        "scenes": len(scenes),
        "pairs": n,
        "first_a_mm": pool("first_a_mm"),
        "first_b_mm": pool("first_b_mm"),
        "first_wins": sum(s.first_wins for s in scenes),
        "mae_a_mm": pool("mae_a_mm"),
        "mae_b_mm": pool("mae_b_mm"),
        "mae_wins": sum(s.mae_wins for s in scenes),
    }


def summarize(study: Study) -> dict:
    return {
        "outcomes": outcomes(study.trials),
        "recovery": recovery(study.trials, study.recovery),
        "timing": timing(study.trials, study.chunks),
        "offline": replay(study.offline),
        "padding": paired_padding(study.padding),
    }

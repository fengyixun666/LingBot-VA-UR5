"""Compute an offline report from the public, anonymized CSVs."""

import argparse
import csv
import json
from pathlib import Path

from .data import DEFAULT_DATA, load
from .metrics import summarize


def _ids(trials):
    return ", ".join(map(str, trials)) or "none"


def _pct(rate):
    return "n/a" if rate is None else f"{rate:.1%}"


def display(report):
    o = report["outcomes"]
    lo, hi = o["wilson95"]
    clean = o["excluding_disturbance"]
    print("UR5 | Ordered red then green placement")
    print(
        f"Completed   {o['successes']}/{o['trials']} = {o['success_rate']:.1%}"
        f"   Wilson 95% [{lo:.1%}, {hi:.1%}]"
    )
    print(
        f"Excluding disturbed trials ({_ids(o['disturbed_trials'])})"
        f"   {clean['successes']}/{clean['trials']} = {_pct(clean['success_rate'])}"
    )
    print("Milestones  " + "  ".join(f"{k}={v}" for k, v in o["milestones"].items()))
    p = o["release_proxy"]
    print(
        f"Release proxy   {p['positive']} positive   TP {p['tp']}   FP {p['fp']}"
        f"   FN {p['fn']}   TN {p['tn']}   precision {_pct(p['precision'])}"
        f"   recall {_pct(p['recall'])}"
    )
    print(
        f"False positive IDs  {_ids(p['false_positive_trials'])}"
        f"   False negative IDs  {_ids(p['false_negative_trials'])}"
    )
    print("\nFailure group           Count    Trial IDs")
    for group, count in o["failure_groups"].items():
        ids = [r["trial"] for r in o["failure_trials"] if r["group"] == group]
        print(f"{group:<24}{count:>5}    {_ids(ids)}")
    print(
        "Intervals after last close at budget cutoff    "
        + ", ".join(f"#{r['trial']} = {r['steps_after_last_close']}" for r in o["budget_stops"])
    )

    r = report["recovery"]
    print("\nCompleted retries       Events   Cases  Closed    Open   Total")
    for split, cells in r["completed_events"].items():
        med = [cells[k]["median"] for k in ("closed_steps", "open_steps", "retry_steps")]
        print(
            f"{split:<24}{cells['closed_steps']['n']:>6}{cells['cases']:>8}"
            + "".join(f"{value:>8.1f}" for value in med)
        )
    print(
        "Medians computed per column, in action intervals. Task completed after retries in "
        f"{len(r['successful_retry_trials'])}/{len(r['retried_trials'])} live trials."
    )
    print(f"Empty final closures without a subsequent closure   {_ids(r['empty_without_reclose'])}")

    t = report["timing"]
    print("\nLatency (ms)                 Count       Mean        P50        P95")
    for label, row in t["latency"].items():
        print(
            f"{label:<29}{row['n']:>5}"
            + "".join(f"{row[k]:>11.2f}" for k in ("mean_ms", "p50_ms", "p95_ms"))
        )
    print(
        f"PC elapsed    {t['wall_s']:.3f} s   {t['writes']} writes"
        f"   {t['captures']} captures   {t['measurements']} measurements"
    )
    print("Time split    " + "  ".join(f"{k}={v['fraction']:.2%}" for k, v in t["budget"].items()))
    print(
        f"Writes/s    {t['within_chunk']['writes_per_s']:.2f} within chunks,"
        f" {t['writes_per_s']:.2f} including all waits"
    )

    a = report["padding"]
    print(f"\nOffline padding A/B    {a['scenes']} scenes, {a['pairs']} matched pairs")
    print(
        f"First target distance    {a['first_a_mm']:.2f} -> {a['first_b_mm']:.2f} mm"
        f"   B lower in {a['first_wins']}/{a['pairs']}"
    )
    print(
        f"First 12 targets, per-axis MAE    {a['mae_a_mm']:.2f} -> {a['mae_b_mm']:.2f} mm"
        f"   B lower in {a['mae_wins']}/{a['pairs']}"
    )
    off = report["offline"]
    print("\nReplay               Step   CFG    V/A     MAE mm   Close F1   Cycle s   Score")
    for group, rows in off["tables"].items():
        for row in rows:
            va = f"{row['video_steps']}/{row['action_steps']}"
            print(
                f"{group:<20}{row['checkpoint']:>5}{row['video_cfg']:>6}{va:>7}"
                f"{row['xyz_mae_mm']:>11.2f}{row['close_f1']:>11.2%}"
                f"{row['cycle_s']:>10.3f}{row['score']:>8.3f}"
            )
    print(
        f"Step 260 with model history yielded {off['local_cycle_speedup']:.2f}x local replay speedup."
        " See docs/evaluation.md for timing boundaries."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable metrics")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA, help="folder of exported CSVs"
    )
    args = parser.parse_args(argv)
    try:
        report = summarize(load(args.data_dir))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)


if __name__ == "__main__":
    main()

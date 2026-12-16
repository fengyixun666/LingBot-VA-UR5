# LingBot-VA on a real UR5

[中文](README_CN.md) · [Training and action alignment](docs/training.md) · [Evaluation protocol](docs/evaluation.md) · [Upstream patch](patches/ur5-adaptation.patch) · [Credits](PROVENANCE.md)

A UR5 had to place the red cylinder in the brown box, then the green cylinder in the black box. **13 of 20 physical trials completed both placements.** On trial 10 the gripper opened over the correct box carrying the wrong object. That one discrepancy changed the measured result.

![Four milestones across 20 physical trials. Trial 10 carried a yellow star. Twenty red placements, 17 green lifts and 13 completed sequences.](assets/overview.svg)

This independent [LingBot-VA](https://github.com/Robbyant/lingbot-va) adaptation covers dual-camera demonstrations, full-parameter post-training, first-chunk alignment and outcome-based evaluation. The setup used a UR5 CB3, a Robotiq 2F-85 parallel gripper, one fixed RGB view and one wrist view.

## Inspect a trial on your laptop

Use Python 3.10+ from the repository root. The following commands use the standard library only and run without hardware or model weights.

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

Open **`outputs/report.html`** locally. Select a trial to inspect its four milestones, stable grasps, termination event and per-chunk timings. Try **10** for a false positive, **2** for a successful recovery and **17** for an unresolved placement. Export the audit with `python -m ur5_eval --json`.

## One signal, two different outcomes

The controller recorded 14 releases near the black box. Manual object-level review found 13 green cylinders and one yellow star. The audit keeps that false positive in the denominator. Trial 13 included an object disturbance before the first grasp. Excluding it gives **12/19**. The same rig, task and small cohort limit generalization.

| Recorded outcome | Trials | Interpretation |
|---|---|---|
| Ordered placement | 13 | Both target objects reached their assigned boxes |
| Chunk budget exhausted | 7, 15, 17 | The green cylinder was recovered but remained in the gripper |
| Execution interrupted | 8, 9, 12 | Cadence deadline, gripper deadline and controller state check |
| Wrong object | 10 | The stop flag indicated a release in the intended region |

After placing red, **six** trials lifted an empty gripper on the next attempt. Four later picked up green. Only trial 2 finished. Trial 17 had 145 action intervals left after its final close, equal to the successful transfers' median. A longer budget remains an untested intervention.

[Trial labels](data/trials.csv) · [Retry events](data/recovery.csv) · [873 chunk records](data/chunks.csv)

## Four skipped slots changed the first prediction

The training pipeline pads raw commands before quantile normalization. The initial service used zero in normalized space. Although execution skips those four slots, other actions in the same block can read their values.

| Paired offline test | Original condition | Training-aligned condition |
|---|---:|---:|
| Mean first-target distance to demonstration | 22.58 mm | 9.26 mm |
| First 12 targets, per-axis MAE | 15.58 mm | 7.83 mm |

All **25 paired replays** reduced first-target distance. The experiment shared video context and action noise within each pair across **five held-out scenes**, with five seeds per scene. This measures an offline prediction error. Estimating its effect on task success would require a separate controlled physical comparison.

[Scene summaries](data/padding.csv) · [Reference implementation](adapter/actions.py) · [Patch and setup](docs/training.md)

## Training and timing

- **65 demonstrations**, split by episode into 60 training and 5 validation sequences. The four commanded channels are XYZ and gripper. The 5B-class model was fine-tuned with FSDP2, including CPU offload and per-microstep gradient synchronization. Restarts preserved weights and step counts, with fresh optimizer state.
- **18 offline settings** across checkpoint, history and sampling comparisons. At step 260, reducing video guidance and denoising steps changed the local prediction-plus-cache cycle from **1.833 s to 0.981 s**. Gripper-closure F1 changed from 84.09% to 87.92% on the same five episodes.
- **4.290 s mean request cycle** over 833 continuing 16-target chunks on the physical system. Cache writeback alone averaged 2.028 s on that subset. Offline inference excludes robot execution and the remote transport path.

The [training guide](docs/training.md) explains the 12/16 target layout, distributed training changes and how to apply the portable patch to the pinned upstream revision. The [audit protocol](docs/evaluation.md) defines all denominators and exclusions. The release omits private recordings, raw trajectories, weights and live motion code.

# LingBot-VA · From dual-camera demonstrations to continuous UR5 sorting

[中文](README.md) · [Engineering log](docs/engineering.md) · [Training](docs/training.md) · [Videos](docs/media.md) · [Adaptation patch](patches/ur5-adaptation.patch)

The UR5 must place the red cylinder in the brown box, then the green cylinder in the black box, with two distractors on the table. I recorded **65 demonstrations**, fine-tuned the 5B-class model and evaluated it on hardware. The synchronous policy completed both placements in order in **13 of 20 trials** with varied object positions.

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/ordered-sort.gif" width="840" alt="Trial 1, complete red and green placements viewed from the external and wrist cameras"></a>
</p>

*Trial 1, fixed camera on the left and wrist camera on the right. The accelerated preview omits planning pauses. Click for four selected trials.*

## From teleoperation to training

I recorded target positions and gripper commands as labels, keeping measured positions for analysis. With a fixed wrist orientation, I mapped XYZ and gripper commands to channels 0, 1, 2 and 28 of the 30-dimensional interface and masked the other channels.

I split complete episodes into 60 for training and five for validation. After conversion to LeRobot v2.1, the streaming VAE encoded the initial frame separately and then processed groups of four. The training split contained 40,732 frames.

I fine-tuned the shared backbone for **300 updates** on two to six A800s. FSDP2, CPU offload and per-microbatch gradient synchronization addressed long-sequence memory pressure. I used Gloo for CPU collectives and NCCL for GPU collectives, adapting gradient accumulation to keep the global batch at 24.

[Camera views](assets/media/views.jpg) · [Action mapping](adapter/actions.py) · [Training issues](docs/engineering.md)

## Step 60 · The forecast lifted the cylinder, the gripper missed

[![Prediction above, observed end frame below](assets/media/step60.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4)

*At 6.9 s in the full video the predicted lift appears above the actual scene. Each lower panel holds the last observation of its chunk.*

The first hardware run yielded 30 chunks. I suspected underfitting. On five held-out demonstrations, gripper closure F1 was 85.75%, yet the mean absolute target error across axes was 68.67 mm. A correctly timed close can still miss. I tracked both measures alongside latency and scored physical placements from footage.

## Choosing a deployment setting from ten checkpoints

The replay used demonstration images and model-generated action history. Action guidance was fixed at 1. Times include local prediction and cache updates.

| Step | Video CFG | Video / action steps | XYZ MAE | Closure F1 | Local cycle |
|---|---:|---:|---:|---:|---:|
| 220 | 5 | 5 / 10 | **51.97 mm** | 80.52% | 1.834 s |
| 300 | 5 | 5 / 10 | 64.21 mm | 79.06% | 1.847 s |
| 260 | 5 | 5 / 10 | 58.39 mm | 84.09% | 1.833 s |
| 260 | 3 | 5 / 10 | 64.23 mm | 84.06% | 1.839 s |
| 260 | 1 | 5 / 10 | 61.04 mm | **89.09%** | 1.402 s |
| **260** | **1** | **3 / 5** | **55.44 mm** | **87.92%** | **0.981 s** |

Step 220 led on position under the reference settings. Step 260 gained 3.57 percentage points in closure F1 and outperformed step 300 on both measures. With two grips and releases per trial, I explored step 260 further. Video CFG 1 skips the extra unconditional pass. Reducing both step counts then brought the mean cycle to **0.981 s**. Both schedules run to their endpoints.

I also kept the video fixed and replaced the previous model actions with the corresponding demonstration commands. At step 260 with the reference settings, the error dropped from 58.39 to **4.92 mm**. This measures sensitivity to the action history supplied during replay.

[All 18 configurations](data/offline.csv) · [History experiment](docs/engineering.md)

<details>
<summary>Why four skipped action slots affected the first target</summary>

Training padded commands before normalization. Inference initially padded after normalization, mapping zero back to a gripper value near 127.5. Aligning the order reduced first-target error in all 25 paired replays, from 22.58 to 9.26 mm on average.

![Initial action alignment](assets/padding.svg)

[Paired measurements](data/padding.csv) · [Per-target curve](data/padding_curve.csv)
</details>

## Synchronous evaluation · Where did the 20 trials stop?

A Windows client requested predictions from the A800 over WebSocket. After each chunk it returned the camera observations for a cache update before requesting the next plan. I matched **873 predictions** across both logs.

![Progress through the four milestones](assets/overview.svg)

All 20 trials completed the red placement, 17 carried green and 13 completed the task, including one with a human disturbance. Three hit the chunk limit, three stopped on control checks and one picked the wrong object.

![Final scenes from trials 1, 10 and 17](assets/media/end-states.jpg)

Trial 10 triggered the release event above the black box while carrying a yellow star. Checking object identity in the videos resolved 14 release events into 13 successes. [Trial data](data/trials.csv) · [Scoring](docs/evaluation.md)

### What slowed recovery?

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/recovery.gif" width="840" alt="Trial 2. Green slips toward the brown box, then the gripper retrieves it and completes the task."></a>
</p>

*Trial 2 recovered the green cylinder after a slip.*

[![Accelerated retry and gripper trace](assets/media/retry.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4)

*Trial 15. Blue indicates the command, yellow the position readback.*

Of the 524 command intervals between an empty close and the next close, **475 elapsed before reopening**. Repositioning took 49. I would test early empty-grip detection using gripper feedback.

[Four frames](assets/media/empty-close.jpg) · [Recovery events](data/recovery.csv) · [Chunk timings](data/chunks.csv)

### Predictions and observations

[![Top row shows predictions. Bottom row shows observations paired by action index.](assets/media/prediction.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4)

*Trial 1. Forecasts above and camera observations below. I decoded 37 chunks continuously and paired the 574 submitted targets by action index.*

## Reproduce the analysis

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

Use Python 3.10+ and the standard library. Open `outputs/report.html` and the [local video player](showcase.html) in a downloaded checkout. [Upstream](https://github.com/Robbyant/lingbot-va) · [Paper](https://arxiv.org/abs/2601.21998) · [Contributions](PROVENANCE.md)

## Asynchronous execution · Planning while the arm moves

![Plan the next chunk while the arm moves](assets/execution.svg)

The synchronous request cycle averaged **4.290 s** across 833 continuing, regular chunks. Prediction took 1.147 s, execution about 1.115 s and the feedback round trip 2.028 s.

I kept the step-260 weights and started planning during execution. The forward dynamics model (FDM) uses the previous camera feedback and current actions to forecast the end of the active chunk. This estimate conditions the next plan until fresh observations arrive.

[![Accelerated preview of the asynchronous trial](assets/media/async-fdm.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4)

*Run 4. Click for the 15 fps recording. The 560 commands spanned **37.27 s**. At all 35 transitions the next chunk arrived at least 118.6 ms early.*

| Cohort | Transitions | Mean gap between commands across chunks |
|---|---:|---:|
| Synchronous, 20 trials including initial chunks | 853 | 3,236.9 ms |
| Asynchronous, four runs including a short test | 113 | **66.5 ms** |

The next plan was ready at all 113 transitions, keeping the gap close to the nominal 66.7 ms period. After one short test, one of three full-task attempts completed. A controller disconnect and contact with the box rim interrupted the other two. A matched evaluation would establish how the change affects completion rates.

[Timing and offline comparison](docs/async.md) · [Transition records](data/async_transitions.csv)

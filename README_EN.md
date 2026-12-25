# LingBot-VA · Dual-camera post-training and closed-loop deployment on UR5

I collected **65 dual-camera demonstrations**, fine-tuned a 5B-class shared backbone and deployed it on a UR5. The task required placing red in the brown box, then green in the black box. With fixed cameras and varied object positions, the policy completed **13 of 20 synchronous trials (65%)**.

[Data alignment](#data-alignment)　·　[Post-training](#post-training)　·　[Early hardware test](#early-hardware-test)　·　[Offline selection](#offline-selection)　·　[Closed-loop evaluation](#closed-loop-evaluation)　·　[Asynchronous inference](#asynchronous-inference)

**[Project demo ↗](https://fengyixun666.github.io/LingBot-VA-UR5/)**　 /　 **[Explore results ↗](https://fengyixun666.github.io/LingBot-VA-UR5/report.html)**　 /　 **[Watch trials ↗](https://fengyixun666.github.io/LingBot-VA-UR5/showcase.html)**

![LingBot-VA · Red to brown, then green to black](assets/ur5.svg)

[中文](README.md) · [Engineering log](docs/engineering.md) · [Training](docs/training.md) · [Videos](docs/media.md) · [Adaptation patch](patches/ur5-adaptation.patch)

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/ordered-sort.gif" width="840" alt="Trial 1, complete red and green placements viewed from the external and wrist cameras"></a>
</p>

*Trial 1, fixed camera on the left and wrist camera on the right. The accelerated preview omits planning pauses. Click for four selected trials.*

## Data alignment

I recorded target positions and gripper commands as labels, keeping measured positions for analysis. With a fixed wrist orientation, I mapped XYZ and gripper commands to channels 0, 1, 2 and 28 of the 30-dimensional interface and masked the other channels.

I split complete episodes into 60 for training and five for validation. After conversion to LeRobot v2.1, the streaming VAE encoded the initial frame separately and then processed groups of four. The training split contained 40,732 frames.

[Camera views](assets/media/views.jpg) · [Action mapping](adapter/actions.py) · [Training issues](docs/engineering.md)

## Post-training

I fine-tuned the shared backbone for **300 updates** on two to six A800s. FSDP2, CPU offload and per-microbatch gradient synchronization addressed long-sequence memory pressure. I used Gloo for CPU collectives and NCCL for GPU collectives, adapting gradient accumulation to keep the global batch at 24.

| Retained updates | A800s | Accumulation steps | Global batch |
|---|---:|---:|---:|
| 1–60 | 6 | 4 | 24 |
| 61–100 | 2 | 12 | 24 |
| 101–220 | 6 | 4 | 24 |
| 221–300 | 4 | 6 | 24 |

Each device processed one demonstration at a time. I restored weights and step numbers across stages and restarted the optimizer and schedule. The final 80 updates used four A800s. [Training log](docs/training.md) · [Patch](patches/ur5-adaptation.patch)

## Early hardware test

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4"><img src="assets/media/step60.gif" width="512" alt="Prediction above, observed end frame below"></a>
</p>

*Step 60 on the UR5. The upper row shows the forecast. The lower row holds the final camera observation for each chunk.*

**Where did the forecast drift?** The first run captured 30 chunks. At 6.9 seconds in chunk 8, the model predicted that the gripper lifted the red cylinder. The cameras showed it still on the table. It reappeared on the table in the very next forecast.

I suspected underfitting at step 60. Mean absolute target error across axes was **91.72 mm on three training demonstrations and 68.67 mm on five held-out demonstrations**. Held-out closure F1 reached 85.75%. A correctly timed close can still miss. I continued training, checked the action history against the camera observations and compared checkpoints on position, closure timing and latency. [Step 60 observations](docs/async.md)

## Offline selection

I compared ten checkpoints on the same five held-out demonstrations. The replay used recorded camera images and model-generated action history. Action CFG stayed at 1. Times cover prediction and KV cache updates on the server, excluding network transfers and robot motion.

| Step | Video CFG | Video / action steps | XYZ MAE | Closure F1 | Local cycle |
|---|---:|---:|---:|---:|---:|
| 220 | 5 | 5 / 10 | **51.97 mm** | 80.52% | 1.834 s |
| 300 | 5 | 5 / 10 | 64.21 mm | 79.06% | 1.847 s |
| 260 | 5 | 5 / 10 | 58.39 mm | 84.09% | 1.833 s |
| 260 | 3 | 5 / 10 | 64.23 mm | 84.06% | 1.839 s |
| 260 | 1 | 5 / 10 | 61.04 mm | **89.09%** | 1.402 s |
| **260** | **1** | **3 / 5** | **55.44 mm** | **87.92%** | **0.981 s** |

Step 220 led on position under the reference settings. Step 260 gained 3.57 percentage points in closure F1 over step 220. Compared with step 300 it reduced position error by **5.82 mm** and gained **5.03 percentage points** in closure F1. With two grips and releases per trial, I explored step 260 further.

At step 260, I kept five video and ten action denoising steps. Video CFG 3 still required both conditional and unconditional predictions. Lowering it from 5 to 1 removed the unconditional branch and cut mean cycle time from **1.833 s to 1.402 s**. Reducing video and action steps to three and five then cut it from **1.402 s to 0.981 s**. Both schedules reached their denoising endpoints.

I also kept the video fixed and replaced the previous model actions with the corresponding demonstration commands. At step 260 with the reference settings, the error dropped from 58.39 to **4.92 mm**. This measures sensitivity to the action history supplied during replay.

[All 18 configurations](data/offline.csv) · [History experiment](docs/engineering.md)

<details>
<summary>Why four skipped action slots affected the first target</summary>

Training padded commands before normalization. Inference initially padded after normalization, mapping zero back to a gripper value near 127.5. Aligning the order reduced first-target error in all 25 paired replays, from 22.58 to 9.26 mm on average.

![Initial action alignment](assets/padding.svg)

[Paired measurements](data/padding.csv) · [Per-target curve](data/padding_curve.csv)
</details>

## Closed-loop evaluation

A Windows client requested predictions from the A800 over WebSocket. After each chunk it returned the camera observations for a cache update before requesting the next plan. I matched **873 predictions** across both logs.

![Progress through the four milestones](assets/overview.svg)

All 20 trials completed the red placement, 17 lifted the green cylinder and **13 completed both placements in order (65%)**, including trial 13 with a human disturbance.

| Reason for failure | Trials | Observation |
|---|---|---|
| 64-chunk limit | 7, 15, 17 | Still holding the green cylinder after a retry |
| Control checks | 8, 9, 12 | Control deadline, gripper deadline and state check, respectively |
| Wrong object | 10 | Yellow star in the black box, green cylinder on the table |

![Final scenes from trials 1, 10 and 17](assets/media/end-states.jpg)

Trial 10 triggered the release event above the black box while carrying a yellow star. Checking object identity in the videos resolved 14 release events into 13 successes. [Trial data](data/trials.csv) · [Scoring](docs/evaluation.md)

### What slowed recovery?

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/recovery.gif" width="840" alt="Trial 2. Green slips toward the brown box, then the gripper retrieves it and completes the task."></a>
</p>

*Trial 2 recovered the green cylinder after a slip.*

In six trials the gripper came up empty on the first attempt after placing red. Four recovered the green cylinder. Only trial 2 placed it in the black box. The other three reached the 64-chunk limit. Trial 17 had 145 command intervals left after securing green, exactly the median transport time in successful trials.

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4"><img src="assets/media/retry.gif" width="840" alt="Accelerated retry and gripper trace"></a>
</p>

*Trial 15. Blue indicates the command, yellow the position readback.*

Six of 60 training demonstrations included retries. Across six complete retry events in training and ten on hardware, the median time from an empty close to reopening was **30.5 and 154 command intervals**, respectively.

Of the 524 command intervals between an empty close and the next close, **475 elapsed before reopening**. Repositioning took 49. I would test early empty-grip detection using gripper feedback.

[Four frames](assets/media/empty-close.jpg) · [Recovery events](data/recovery.csv) · [Chunk timings](data/chunks.csv)

### Predictions and observations

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="840" alt="Top row shows predictions. Bottom row shows observations paired by action index."></a>
</p>

*Trial 1. Forecasts above and camera observations below. Each forecast uses observations from earlier chunks.*

Continuous decoding of 37 chunks yielded 588 forecast positions after dropping the initial conditioning image. The final 14 targets were never sent. I matched **574 pairs** by action index, using server observations for the first 572 and the client recording from the same trial for the last two. [Alignment method](docs/media.md)

<details>
<summary>Local reproduction and offline video player</summary>

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

Use Python 3.10+ and the standard library. Open `outputs/report.html` and the [local video player](showcase.html) in a downloaded checkout. [Upstream](https://github.com/Robbyant/lingbot-va) · [Paper](https://arxiv.org/abs/2601.21998) · [Contributions](PROVENANCE.md)

</details>

## Asynchronous inference

![Plan the next chunk while the arm moves](assets/execution.svg)

The synchronous request cycle averaged **4.290 s** across 833 continuing, regular chunks. Prediction took 1.147 s, execution about 1.115 s and the feedback round trip 2.028 s.

I kept the step-260 weights and started planning during execution. The forward dynamics model (FDM) uses the previous camera feedback and current actions to forecast the end of the active chunk. This estimate conditions the next plan until fresh observations arrive.

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4"><img src="assets/media/async-fdm.gif" width="840" alt="Accelerated preview of the asynchronous trial"></a>
</p>

*Run 4. Click for the 15 fps recording. The 560 commands spanned **37.27 s**. At all 35 transitions the next chunk arrived at least 118.6 ms early.*

| Cohort | Transitions | Mean gap between commands across chunks |
|---|---:|---:|
| Synchronous, 20 trials including initial chunks | 853 | 3,236.9 ms |
| Asynchronous, four runs including a short test | 113 | **66.5 ms** |

The next plan was ready at all 113 transitions, keeping the gap close to the nominal 66.7 ms period. After one short test, one of three full-task attempts completed. A controller disconnect and contact with the box rim interrupted the other two. A matched evaluation would establish how the change affects completion rates.

[Timing and offline comparison](docs/async.md) · [Transition records](data/async_transitions.csv)

### Planning with fresh feedback

Each mode predicted 196 chunks from the same five held-out demonstrations. The asynchronous replay received the current demonstration actions while the synchronous reference waited for real observations.

| Path | Position MAE | Closure F1 | Median server time |
|---|---:|---:|---:|
| Synchronous feedback | 4.99 mm | 96.71% | 594 ms |
| Reuse the stale forecast | 6.97 mm | 95.54% | 644 ms |
| Regenerate from feedback | 5.56 mm | 96.17% | 768 ms |
| Feedback plus current actions | **5.28 mm** | **96.46%** | 800 ms |

Forward prediction took 156 ms more than reusing a stale forecast and reduced the error by 1.69 mm. The median computation fits inside a nominal 1.07 s chunk. The 113 transitions above measure actual command continuity.

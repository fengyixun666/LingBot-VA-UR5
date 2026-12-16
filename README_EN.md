# LingBot-VA on a real UR5

[中文](README.md) · [Engineering log](docs/engineering.md) · [Video index](docs/media.md) · [Training notes](docs/training.md) · [Upstream patch](patches/ur5-adaptation.patch)

I taught a UR5 to place the red cylinder in the brown box, then the green cylinder in the black box. I collected **65 dual-camera demonstrations**, fine-tuned the released 5B-class model and evaluated it over **20 physical trials** on one rig. **13 trials completed both placements in order.**

<p align="center">
  <a href="assets/media/trials.mp4"><img src="assets/media/ordered-sort.gif" width="840" alt="Trial 1, complete red and green placements viewed from the external and wrist cameras"></a>
</p>

*Trial 1. Left is the external camera, right is the wrist view. The preview samples action-indexed observations and omits planning pauses. The measured reset-to-stop interval was 154.34 seconds.*

[Four trials · 52 s](assets/media/trials.mp4) · [Synchronized gripper trace](assets/media/retry.mp4) · [Forecast and observation · 38 s](assets/media/prediction.mp4) · [Trial-level results](data/trials.csv)

## Why I counted 13 successes from 14 releases

I matched 873 predicted chunks between the client and server. I then checked the object in the gripper and its final location in both views. The three trials below all reached the black box.

![Trial 1 completed the task. Trial 10 deposited a yellow star. Trial 17 was still holding green.](assets/media/end-states.jpg)

On trial 10 the controller reported `black_release`. The wrist view showed a yellow star in the box. The green cylinder was still on the table. On trial 17 the gripper reached the rim but never released. I tracked the stop event, object identity and placement separately.

| Physical outcome | Trials | What I observed |
|---|---:|---|
| Ordered placement | 13 | Includes one disturbance before the first grasp |
| Budget reached | 3 | Trials 7, 15 and 17 recovered green and ended holding it |
| Interrupted | 3 | Cadence deadline, gripper deadline and a state check on trials 8, 9 and 12 |
| Wrong object | 1 | Trial 10 deposited the star |

[All 20 trials](assets/overview.svg) · [Scoring and exclusions](docs/evaluation.md) · [Chunk timings](data/chunks.csv)

## Where did the retry budget go?

<p align="center">
  <a href="assets/media/trials.mp4"><img src="assets/media/recovery.gif" width="840" alt="Trial 2. Green slips toward the brown box, then the gripper retrieves it and completes the task."></a>
</p>

*Trial 2. The cylinder slipped toward the brown box. The gripper lifted empty, returned for a second attempt, then placed green in the black box.*

Six trials lifted an empty gripper on the first attempt after the red placement. Four subsequently picked up green. Of those four, only trial 2 finished. I initially suspected the 64-chunk limit. To test that explanation I aligned the gripper log with the footage.

![Trial 15. The gripper remained closed for 475 action intervals before 49 intervals of repositioning.](assets/media/empty-close.jpg)

The repeated lifts on trial 15 looked like multiple attempts. I found one empty closure lasting **132.397 seconds**. Of the 524 action intervals before the next close, 475 passed before the gripper reopened. Trial 17 still had 145 intervals after recovery, exactly the median transfer length for successful runs. I would test earlier reopening and longer budgets separately.

[Trial 15 with synchronized telemetry](assets/media/retry.mp4) · [Retry events](data/recovery.csv) · [Why successful demonstrations can contain retries](docs/engineering.md)

## Four skipped slots changed the first target

During commissioning, one initial prediction landed 30.65 mm from the recorded home position. The controller rejected the first move. I kept the limit in place and traced four condition slots that the client skips. The dataset normalizes a raw zero, whereas the original inference path inserted zero after normalization. The other actions in the block could attend to those slots.

![Four condition slots, 12 action targets and the 12-point Euclidean error curves](assets/padding.svg)

I held the checkpoint, video context and action noise fixed within each pair. Across five validation scenes and five seeds each, the mean first-target distance to the demonstration fell from **22.58 to 9.26 mm**. It improved in all 25 pairs. This is an offline comparison with five distinct scenes. I did not run a matched hardware A/B test.

[Action representation](adapter/actions.py) · [Scene means](data/padding.csv) · [Error by target](data/padding_curve.csv)

### Did the demonstrations include recovery behavior?

I wondered what a policy could learn about retries from successful demonstrations alone. I reviewed both cameras and found **six successful training episodes with a regrasp** among 60. All six corrections began near the table. Among complete retry events, the median time from an empty close to reopening was 30.5 action intervals in training and 154 during physical evaluation. This suggests a new data collection experiment. I have yet to test it.

[Collection decisions and checks](docs/engineering.md) · [Two starting views](assets/media/views.jpg)

## How I got from training to a physical trial

| Symptom | Change and verification |
|---|---|
| Training stalled at `Setting up datasets...` | I bypassed the per-rank initialization pool for a single dataset. The next run entered training. |
| Long sequences exhausted memory after a short smoke test | I enabled FSDP2 CPU offload and gradient synchronization every microstep. After a new gradient-clipping error, I routed CPU collectives through Gloo and CUDA collectives through NCCL. The next run saved step 60. |
| A local replay cycle took 0.981 s but the robot still paused | I timed 833 continuing 16-target chunks. Of the 4.290 s mean request interval, cache writeback took 2.028 s, including 0.706 s on the server. |

I split complete demonstrations into 60 training and five validation episodes. I retained 300 full-parameter updates across stages. Restarts loaded weights and step counts and initialized fresh optimizer and scheduler state. At step 260, changing video guidance and denoising counts reduced the mean local prediction-plus-cache cycle from 1.833 to 0.981 seconds.

[Training guide](docs/training.md) · [18 replay settings](data/offline.csv) · [Engineering log](docs/engineering.md)

## Comparing predicted frames with the cameras

[![Top row shows predictions. Bottom row shows observations paired by action index.](assets/media/prediction.jpg)](assets/media/prediction.mp4)

I decoded the latent sequence continuously and matched trial 1's **574 submitted targets** to post-action observations. I recovered the last two pairs from the client recording and left out 14 unissued predictions. Each successive prediction used earlier camera feedback.

## Reproduce the analysis

Run at the repository root with Python 3.10+ and the standard library. These commands run offline without hardware.

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

Open `outputs/report.html` to inspect individual chunk timings. Open [showcase.html](showcase.html) locally with the full repository to play the chaptered videos.

I used the [upstream architecture, weights and training framework](https://github.com/Robbyant/lingbot-va). I worked on data collection, action alignment, training adaptation, integration and experimental analysis, with AI assistance for implementation and debugging. [Provenance](PROVENANCE.md) · [Paper](https://arxiv.org/abs/2601.21998)

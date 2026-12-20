# LingBot-VA on a real UR5

[中文](README.md) · [Engineering log](docs/engineering.md) · [Video index](docs/media.md) · [Training notes](docs/training.md) · [Upstream patch](patches/ur5-adaptation.patch)

I collected **65 dual-camera demonstrations**, fine-tuned the released LingBot-VA model and tested it on a UR5. The task required placing the red cylinder in the brown box, then the green cylinder in the black box. **13 of 20 synchronous trials** completed both placements in order on the same rig.

## From a missed grasp at step 60 to asynchronous execution at step 260

| Dec 14 · Early hardware trial | Dec 17 · Asynchronous follow-up |
|:---|:---|
| [![Predicted lift above, observed miss below](assets/media/step60.jpg)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4) | [![Accelerated preview of the asynchronous trial](assets/media/async-fdm.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4) |
| [Watch predictions and observations · 26 s](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4) | [Watch both cameras at 15 fps · 37 s](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4) |

**Step 60.** At about 6.9 s, the forecast shows the red cylinder moving with the gripper. The recorded scene shows it still on the table. The bottom row holds the last observation of each chunk. This motivated checking position error, gripper timing and actual object transfer separately. I compared ten checkpoints on five held-out demonstrations before deployment.

**Asynchronous follow-up.** A collaborative experiment used the previous real observation and current actions to forecast the scene at the end of the chunk. Planning ran while the arm moved. In the completed run, 560 commands spanned **37.27 seconds** and all 35 transitions had the next chunk ready in time. The follow-up comprised one short test and three full-task attempts, with one completion and two stops. The **13/20** result belongs to the earlier synchronous evaluation. [Methods and timing](docs/async.md) · [113 transitions](data/async_transitions.csv)

## Synchronous evaluation · 20 trials

<p align="center">
  <a href="assets/media/trials.mp4"><img src="assets/media/ordered-sort.gif" width="840" alt="Trial 1, complete red and green placements viewed from the external and wrist cameras"></a>
</p>

*Trial 1. The left camera covers the workspace, and the right camera is mounted on the wrist. The preview samples by action index and omits planning pauses. The client recorded 154.35 seconds from reset to stop.*

[Four trials · 52 s](assets/media/trials.mp4) · [Synchronized gripper trace](assets/media/retry.mp4) · [Forecast and observation · 38 s](assets/media/prediction.mp4) · [Trial-level results](data/trials.csv)

## Scoring physical placement

The client and server logs contain **873 matched prediction chunks**. They document the commands and stop events. The two camera views establish which object reached each box.

![Trial 1 completed the task. Trial 10 deposited a yellow star. Trial 17 was still holding green.](assets/media/end-states.jpg)

Trial 1 ended with the green cylinder in the black box. Trial 10 also triggered `black_release`, but the box contained the yellow star. Trial 17 ended with green still in the gripper. Of 14 recorded releases near the black box, 13 completed the task.

| Physical outcome | Trials | Evidence from logs and video |
|---|---:|---|
| Ordered placement | 13 | Includes one disturbance before the first grasp |
| Budget reached | 3 | Trials 7, 15 and 17 recovered green and ended holding it |
| Interrupted | 3 | Cadence deadline, gripper deadline and a state check on trials 8, 9 and 12 |
| Wrong object | 1 | Trial 10 deposited the star |

[All 20 trials](assets/overview.svg) · [Scoring and exclusions](docs/evaluation.md) · [Chunk timings](data/chunks.csv)

## Time spent recovering from an empty grasp

<p align="center">
  <a href="assets/media/trials.mp4"><img src="assets/media/recovery.gif" width="840" alt="Trial 2. Green slips toward the brown box, then the gripper retrieves it and completes the task."></a>
</p>

*Trial 2. The cylinder slipped toward the brown box. The gripper lifted empty, returned for a second attempt, then placed green in the black box.*

Six trials lifted an empty gripper on the first attempt after placing red. Four subsequently picked up green. Only trial 2 finished the placement. The other three reached the 64-chunk limit.

![Trial 15. The gripper remained closed for 475 action intervals before 49 intervals of repositioning.](assets/media/empty-close.jpg)

The arm rose and fell several times in trial 15. The gripper log records a single empty closure at index 444, a reopening at 919 and the next closure at 968. **Of 524 action intervals between closures, 475 elapsed before reopening** and 49 during repositioning.

Trial 17 had 145 action intervals left after the final grasp, equal to the median transfer length in successful trials. Whether extra chunks would have helped remains untested.

[Trial 15 with synchronized telemetry](assets/media/retry.mp4) · [Retry events](data/recovery.csv) · [Why successful demonstrations can contain retries](docs/engineering.md)

## First-target error and the order of padding

During commissioning, the controller rejected a first target that measured 30.65 mm from the recorded home position in offline analysis. The training pipeline padded before normalization. Inference inserted zeros after normalization. The four skipped slots still participated in attention within the action block.

![Four condition slots, 12 action targets and the 12-point Euclidean error curves](assets/padding.svg)

Five held-out scenes and five seeds per scene produced 25 pairs. Each pair shared the checkpoint, video context and action noise. Aligning the padding reduced the mean first-target distance to the demonstration from **22.58 to 9.26 mm**. All 25 pairs improved. The effect on physical success would require a controlled hardware comparison.

[Action representation](adapter/actions.py) · [Scene means](data/padding.csv) · [Error by target](data/padding_curve.csv)

### Retries within successful demonstrations

Six of the 60 training demonstrations contained a regrasp. All six corrections started near the table. Among complete retry events, the median interval from empty closure to reopening was 30.5 action steps in training (six events) and 154 on hardware (ten events).

[Collection decisions and checks](docs/engineering.md) · [Two starting views](assets/media/views.jpg)

## Training and deployment

| Symptom | Change and verification |
|---|---|
| Training stalled at `Setting up datasets...` | Initializing a single dataset directly bypassed the extra process pool on each rank. The next run entered training. |
| Long sequences exhausted memory | FSDP2 offload with per-microstep synchronization exposed a CPU collective failure during gradient clipping. Routing CPU collectives through Gloo and CUDA collectives through NCCL allowed training to reach checkpoint 60. |
| Pauses persisted on hardware | Across 833 continuing 16-target chunks, the request cycle averaged 4.290 s. Cache writeback accounted for 2.028 s, including 0.706 s on the server. |

The episode split reserved 60 demonstrations for training and five for validation. The 5B-class model received 300 full-parameter updates. Restarts restored weights and step counts with fresh optimizer and scheduler state. At checkpoint 260, changing the video guidance scale and denoising steps reduced the mean local prediction-plus-cache cycle from **1.833 to 0.981 seconds**.

[Training guide](docs/training.md) · [18 replay settings](data/offline.csv) · [Engineering log](docs/engineering.md)

## Comparing predicted frames with the cameras

[![Top row shows predictions. Bottom row shows observations paired by action index.](assets/media/prediction.jpg)](assets/media/prediction.mp4)

Trial 1 produced 588 predictions across 37 chunks. Of these, **574 targets were submitted**. The server recorded the first 572 observation pairs and the client recording supplied the final two. The comparison omits the 14 unused targets. Each prediction chunk conditions on earlier observations.

## Reproduce the analysis

Run at the repository root with Python 3.10+ and the standard library. These commands run offline without hardware.

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

Open `outputs/report.html` to inspect individual chunk timings. Open [showcase.html](showcase.html) locally with the full repository to play the chaptered videos.

The [upstream project](https://github.com/Robbyant/lingbot-va) provides the architecture, initial weights and training framework. My work covered data collection, action alignment, training, integration and evaluation. [Contributions and sources](PROVENANCE.md) · [Paper](https://arxiv.org/abs/2601.21998)

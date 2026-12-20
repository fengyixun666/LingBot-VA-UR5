# Debugging a two-object policy on a UR5

[中文](engineering.zh-CN.md) · [Overview](../README_EN.md) · [Training notes](training.md) · [Evaluation protocol](evaluation.md)

On trial 15 the arm rose and descended several times near the green cylinder. The gripper trace shows **one empty closure lasting 132.397 seconds**. Counting lifts would overstate the number of grasp attempts.

I collected 65 dual-camera demonstrations by teleoperation, deployed the fine-tuned LingBot-VA policy on a UR5 and ran 20 ordered sorting trials. The architecture, initial weights and training framework came from upstream. AI tools assisted with implementation, troubleshooting, analysis and writing. The [provenance notes](../PROVENANCE.md) describe the scope of the work and release.

## Two questions during data collection

**Would an incomplete view of the boxes at the start affect training?** The fixed camera covered both boxes and the distractors. The wrist view showed the objects below the gripper. The model concatenates the two views’ features along the width axis. Quantifying each view’s contribution would require a camera ablation.

![Trial 1 starts with the boxes in the external view and the objects in the wrist view](../assets/media/views.jpg)

**Should the dataset include failed demonstrations?** I kept demonstrations that ended in success, including attempts that required another grasp. The supervised objective fits recorded commands, so including whole failures would also train the model to imitate erroneous actions. Screening for more than two stable closures followed by a two-camera review identified **six regrasp episodes among the 60 training demonstrations**. Five involved green and one involved red.

All six corrections began near the table. A demonstration with a slip after lift belonged to the validation split. In physical trial 2 the policy recovered a displaced green cylinder and completed the placement. No training ablation removed the six examples, so their contribution to recovery remains unresolved. Section 6 compares the [observed retry intervals](../data/recovery.csv).

## 1. Training stalled before the first batch

All eight latent extraction shards completed. The trainer’s last message was `Setting up datasets...`, even though a standalone dataset check had passed. In the distributed run, each rank had already initialized the GPU and distributed model before dataset construction.

The `MultiLatentLeRobotDataset` constructor creates its own process pool. Even with **one dataset repository**, the default requested `Pool(128)` per rank, or up to 1,024 children across eight ranks. Changing the DataLoader worker count alone would leave this earlier pool in place.

The [adaptation patch](../patches/ur5-adaptation.patch) loads a single repository in the current process and caps the pool size at the number of repositories otherwise. The training preset separately sets `load_worker` to zero. A subsequent six-rank run took about 2.4 seconds from dataset setup to entering the training loop.

The run progressed past the stall. A fork-related deadlock remains a hypothesis. The rank count changed and no child stack traces were available to identify a specific lock or confirm that all 1,024 workers started.

## 2. A memory fix exposed a CPU collective failure

The smoke test passed at 30 latent frames. The longest retained demonstration had **253 latent frames**, more than eight times the test sequence length. The short run could not establish a peak memory bound for training.

The training logs show three distinct stages of failure.

| Training record | Follow-up |
| --- | --- |
| `CUDA out of memory` on a 2.82 GiB allocation, with 10.62 GiB reserved but unallocated | An allocator adjustment tested the fragmentation hypothesis. The reserved total alone cannot establish whether a specific request can succeed. |
| A five-rank run failed on a 426 MiB request. Two attempts with CPU offload also ran out of memory. | The offload path changed to synchronize gradients at every microstep. |
| The first update reached `clip_grad_norm_` and raised `No backend type associated with device type cpu`. | The process group gained a Gloo backend for CPU collectives. |

**Gradient synchronization and weight updates can run at different frequencies.** Deferring synchronization can keep unsharded gradients on the GPU longer. Per-microstep synchronization allows earlier reduction, sharding and offload. With six ranks and one example per rank per microstep, the trainer divided each loss by four and updated weights every four microsteps. This retained a global batch of 24 at the cost of extra communication.

Gradient clipping requires a global norm across shards. With offload enabled, CPU collectives used Gloo, GPU collectives used NCCL and fused AdamW was disabled. The next run saved step 60. Subsequent restarts loaded weights and step numbers with fresh optimizer and scheduler state, reaching step 300. The logs cannot identify which example triggered each memory peak or isolate the savings from each change.

The relevant [patch](../patches/ur5-adaptation.patch) entries are `CPUOffloadPolicy`, `set_requires_gradient_sync` and `cpu:gloo,cuda:nccl`. The [training notes](training.md) show the batch calculation for each restart.

## 3. What the 4.92 mm replay result measures

The teleoperation logs separate commands from measured feedback. Training used commanded translations and gripper commands as targets. In replay, the cache update field `state` holds an action block. Recorded images reflect human commands. If the cache holds previous model predictions, the next block may receive images and actions describing different motions.

The comparison held five validation recordings, evaluation targets, video guidance of 5 and denoising counts of 5/10 fixed. At each checkpoint, only the valid historical action slots in the cache update changed.

| Training step | Predicted history, XYZ MAE | Demonstrated history, XYZ MAE |
| ---: | ---: | ---: |
| 180 | 72.15 mm | 4.98 mm |
| 220 | 51.97 mm | 4.93 mm |
| 260 | 58.39 mm | 4.92 mm |
| 300 | 64.21 mm | 5.12 mm |

With demonstrated history the lowest position error shifted from step 220 to step 260. At step 260 closure F1 rose from 84.09% to 96.84%. **The 4.92 mm figure is mean absolute error per coordinate under demonstration history.** That history itself supplies motion and phase cues. Isolating the contribution of vision would require controls such as constant-velocity extrapolation and shuffled visual history.

The [replay analysis](../ur5_eval/metrics.py) ranks the standard and demo-history groups separately. Matching their checkpoint numbers in [offline.csv](../data/offline.csv) reproduces the table. Rerunning the experiment requires the original recordings and model.

## 4. Four skipped slots affected the first executable target

During commissioning, the first predicted target was 30.648 mm from the saved start, beyond the existing 30 mm limit. The client stopped before submitting a task command. The log showed four gripper values near 128 before the first usable command.

The client skipped the first four slots. The model could still read them while predicting the rest of the block. Training inserted zeros in raw command units, then normalized, clipped and masked the channels. The original inference path inserted zeros in normalized units. For a gripper range of 0 to 255, normalized zero maps back to about 127.5. Raw zero maps to −1 in normalized space. That explained the otherwise puzzling sequence.

The correction retained the original limit and applied the same conditioning before and after each scheduler update. It covered five denoising passes and one final cache pass on the first chunk, with zero replacements on later chunks. The physical experiment used a wrapper. The [portable patch](../patches/ur5-adaptation.patch) integrates the equivalent operation using `ur5_pad` and `action_cond.copy_`.

Each CPU FP32 replay pair shared the video cache and action noise. Across five held-out scenes with five action seeds each, mean Euclidean distance to the first demonstrated target fell from **22.58 to 9.26 mm**, with lower error in all 25 pairs. The replay reference is the first demonstration target. The commissioning check measured distance to the saved start.

The [synthetic adapter](../adapter/actions.py) illustrates the channel math and the [scene summaries](../data/padding.csv) give the effect size. All 20 formal physical trials used the corrected configuration. A matched physical A/B comparison would be needed to estimate its effect on task success.

![Condition slots and mean error by target](../assets/padding.svg)

## 5. Tracing pauses in the synchronous control loop

An early one-chunk run lasted 117.854 s on the client. Inference took 1.312 s and cache writeback 2.716 s. Twelve commands at the nominal cadence account for another 0.8 s. That leaves **about 113 s unexplained**. Synchronous console output occurred between prediction and execution. Video writes and process scheduling were also possible contributors. The timestamps could not locate the stall.

The response to a pause was testable offline. With a simulated clock and fake devices, a 112 s pause before dispatch left the old client able to submit all 12 stale targets. Its run-level timeout check came after the entire chunk and cache update. The revised client checked monotonic deadlines around requests and submissions, scheduled each interval from the completed write and moved video encoding outside the execution loop. In regression tests a pause before target one yielded zero submissions. A pause during filtering of target six left exactly five, with no catch-up writes. These tests covered the experimental motion client, which is excluded from this repository. Software cannot retract an already submitted command.

The formal runs produced 873 chunks. Excluding the shorter first chunk and the terminal chunk of each trial leaves **833 regular 16-target chunks**. Every mean below uses this same subset.

| Mean duration | Seconds |
| --- | ---: |
| Client prediction round trip | 1.147 |
| First target write through chunk exit, excluding cache update | 1.115 |
| Client cache update round trip | 2.028 |
| Request start to next request start | 4.290 |

The server cache function averaged 0.706 s within the writeback round trip. The remaining 1.322 s includes transport and work outside that function. A network-only attribution would require additional instrumentation. In this same subset, the mean gap from the last write of one chunk to the next chunk’s first write was **3.246 s**. The 4.290 s cycle includes execution. The 0.981 s offline figure covers local prediction and cache update only.

The following calculation reproduces these means from [chunks.csv](../data/chunks.csv) at the repository root.

```python
from statistics import fmean
from ur5_eval import load

rows = [c for c in load().chunks if c.writes == 16 and c.cycle_ms is not None]
assert len(rows) == 833
for key in ("infer_ms", "execution_ms", "kv_ms", "kv_server_ms", "cycle_ms", "bridge_ms"):
    print(key, round(fmean(getattr(c, key) for c in rows) / 1000, 3))
```

## 6. Would more chunks have rescued every near miss?

![Trial 2 recovery and placement](../assets/media/recovery.gif)

During evaluation I suspected the 64-chunk budget was too short. Trials 7, 15 and 17 exhausted it with green in the gripper. Successful transfers took 132–174 action intervals from the last stable closure to confirmed release, with a median of 145.

| Trial | Last close index | Remaining intervals out of 1,020 | Observed outcome |
| ---: | ---: | ---: | --- |
| 7 | 974 | 46 | Still far from the box |
| 15 | 968 | 52 | Transfer unfinished |
| 17 | 875 | 145 | Above the box, still holding green |

Trials 7 and 15 had fewer intervals left than the shortest observed successful transfer. Trial 17 had 145, exactly the successful median. All three hit the cap. No experiment tested a longer budget, so the number of additional successes remains unknown.

On trial 15 the gripper closed empty at index 444, reopened at 919 and closed again at 968. Of the 524 intervals spent retrying, **475 elapsed before reopening** and 49 elapsed during repositioning. The median wait to reopen was 154 intervals across ten complete live retries and 30.5 across six training examples. Two trials ended without a reclose after an empty lift. Both count toward task outcomes, while recovery durations use only complete events.

Earlier empty-grasp detection and a larger action budget can be tested separately. Trial 10 involved a yellow star, so detecting an empty gripper alone would still miss that object-identity error.

[Trial records](../data/trials.csv) · [Retry intervals](../data/recovery.csv) · [Regression tests](../tests/test_evaluation.py) · [Definitions and exclusions](evaluation.md)

[Trial 15 with synchronized gripper feedback](../assets/media/retry.mp4)

![Trial 15, one 475-interval empty closure](../assets/media/empty-close.jpg)

## Follow-up · Overlapping prediction and motion

![Synchronous and asynchronous scheduling](../assets/execution.svg)

The 4.290 s synchronous cycle includes execution. To check continuity, I measured the time between the last command of one chunk and the first command of the next. Including initial chunks, 853 synchronous transitions averaged 3,236.9 ms. The four asynchronous runs yielded 113 transitions averaging 66.5 ms. [Protocol](async.md) · [Per-transition data](../data/async_transitions.csv)

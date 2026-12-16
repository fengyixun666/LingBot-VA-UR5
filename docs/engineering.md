# Debugging a two-object policy on a UR5

[中文](engineering.zh-CN.md) · [Overview](../README_EN.md) · [Training notes](training.md) · [Evaluation protocol](evaluation.md)

On one run I saw the gripper moving up and down near the green cylinder. It looked like repeated attempts. When I lined up the video with the gripper transitions, I found **one empty closure lasting 132.397 seconds**. That distinction changed the next experiment I would run.

I collected the dual-camera demonstrations, adapted the action representation, fine-tuned the released LingBot-VA model and evaluated ordered placement on a UR5. The architecture, weights and original trainer came from upstream. I used AI assistance in development, analysis and writing. The [provenance notes](../PROVENANCE.md) describe the division of work. Below I distinguish what I saw in the original runs from what I can recompute with this repository.

## Two decisions during collection

**Should I move the wrist camera until it can see both boxes?** I compared synchronized views. Both boxes were already visible in the fixed camera. Near contact, the wrist view showed the workspace immediately below the gripper. I kept the mount and concatenated the two latent views along the width axis. Quantifying the contribution of either view would require a camera ablation.

![Trial 1 starts with the boxes in the external view and the objects in the wrist view](../assets/media/views.jpg)

**Did a success-only dataset contain any retries?** The supervised objective treats recorded actions as targets. Adding whole failed episodes without changing the loss could teach unwanted actions. I searched my successful demonstrations for more than two stable closes and reviewed both camera streams. **Six of the 60 training episodes** contained a regrasp. Five involved green and one involved red.

All six corrections started near the table. An episode with a slip after lift was held out for validation. Trial 2 shows a recovery after the object moved. It does not identify a particular training example as the cause or establish that the policy has an explicit failure detector. Section 6 compares timing across the [observed retry events](../data/recovery.csv).

## 1. Training stalled before the first batch

The eight preprocessing workers finished their latent extraction shards. The distributed trainer then stopped reporting progress at `Setting up datasets...`. A standalone dataset check had succeeded. I first looked at data loading, but checking the DataLoader worker count alone missed an earlier stage.

I traced the call from the trainer to `MultiLatentLeRobotDataset`. By then the process had already initialized the accelerator and distributed model. Each rank could ask a separate constructor to create a `Pool(128)` for just **one** dataset repository. The eight-rank launch could therefore request 1,024 children before the DataLoader served a single example.

I changed the constructor to load a single repository in the current process and capped the pool for multiple repositories at the number of inputs. I also used zero DataLoader workers for this run. The next six-rank run moved from dataset setup to the training loop in about 2.4 seconds. It then failed during training, which was useful evidence that initialization had progressed.

I initially suspected a fork deadlock. The missing child stacks and the change in rank count prevent me from identifying a specific lock or claiming that 1,024 workers actually started. The change removed a reproducible process-creation path. The [adaptation patch](../patches/ur5-adaptation.patch) shows the two independent settings under `construct_lerobot_multi_processor` and `load_worker`.

## 2. A memory fix exposed a CPU collective failure

My first smoke test passed with 30 latent frames. I had taken that as evidence of comfortable memory headroom. The longest retained demonstration had **253 latent frames**. At more than eight times the sequence length, the smoke test had covered a different workload.

I kept the failed runs separate when reviewing the training logs.

| Observation | What I checked next |
| --- | --- |
| `CUDA out of memory` on a 2.82 GiB allocation, with 10.62 GiB reserved but unallocated | I tested allocator settings. That amount of reserved memory alone says little about whether a particular allocation can succeed. |
| A five-rank run still failed on a 426 MiB request. Two attempts with CPU offload also ran out of memory. | I inspected which gradients stayed resident across accumulation microsteps. |
| With synchronization on each offloaded microstep, the first update reached `clip_grad_norm_` and raised `No backend type associated with device type cpu`. | I checked the device of the gradient shards and the process group's communication backends. |

The key distinction was between **synchronizing gradients** and **updating weights**. Deferring synchronization on intermediate microsteps can retain unsharded gradients. I enabled synchronization on every microstep with CPU offload so reduction and offload could happen earlier. In the six-rank segment each microstep still contributed one quarter of the loss, with one optimizer update after four microsteps. That preserved a global batch of 24 at the cost of additional communication.

Clipping needed a global norm across shards, some on the CPU. I routed CPU collectives through Gloo and GPU collectives through NCCL, and disabled fused AdamW on the offload path. The next run saved step 60. The retained chain later reached step 300 across restarts. I resumed weights and step numbers with fresh optimizer and scheduler state. The logs cannot identify the exact example that caused each memory peak or isolate the savings of each change.

I kept these changes visible in [the patch](../patches/ur5-adaptation.patch) under `CPUOffloadPolicy`, `set_requires_gradient_sync` and `cpu:gloo,cuda:nccl`. The [training notes](training.md) give the batch arithmetic for each restart.

## 3. A 4.92 mm replay result needed a better label

During teleoperation I logged both commands and measured feedback. The training targets were commanded translations and gripper commands. Later I found that the field named `state` in the cache update carried an action block. A recorded image showed what happened after the human command, while the model could receive its own previous prediction as history. A deviation in one block could leave the next image and action history describing different motions.

I held the five validation recordings, evaluation targets, video guidance of 5 and denoising counts of 5/10 fixed. I changed only the valid historical action slots passed into the next cache update. I compared both conditions at four checkpoints.

| Training step | Predicted history, XYZ MAE | Demonstrated history, XYZ MAE |
| ---: | ---: | ---: |
| 180 | 72.15 mm | 4.98 mm |
| 220 | 51.97 mm | 4.93 mm |
| 260 | 58.39 mm | 4.92 mm |
| 300 | 64.21 mm | 5.12 mm |

The best checkpoint by position error changed when I changed the history. At step 260 the closure F1 also moved from 84.09% to 96.84%. I now describe 4.92 mm as **mean absolute error per coordinate under demonstration history**. The demonstration supplies strong motion and phase cues. I would compare against a constant-velocity predictor before attributing that gain to visual reasoning.

I can reproduce the table from [offline.csv](../data/offline.csv) by matching checkpoints in the standard and demo-history groups of [the replay analysis](../ur5_eval/metrics.py). The published rows contain pooled metrics. Rerunning the counterfactual requires the original recordings and model.

## 4. Four skipped slots affected the first executable target

An early run stopped before the first task command. The first target was 30.648 mm from the saved starting position, just beyond the existing 30 mm limit. I kept the limit and traced the conditioning inputs. One clue was a run of four gripper values near 128 before the first usable command.

The client skipped the first four slots. The model could still read them while predicting the rest of the block. Training inserted zeros in raw command units, then normalized, clipped and masked the channels. The original inference path inserted zeros in normalized units. For a gripper range of 0 to 255, normalized zero maps back to about 127.5. Raw zero maps to −1 in normalized space. That explained the otherwise puzzling sequence.

I changed the first group's condition on both sides of each scheduler update. At the deployment setting I checked for five denoising passes and one final cache pass, with zero replacements on subsequent chunks. The experiment used a wrapper. I folded the equivalent operation into the [portable patch](../patches/ur5-adaptation.patch) at `ur5_pad` and `action_cond.copy_`.

In CPU FP32 replay I reused the video cache and action noise within each pair. Across five held-out scenes with five action seeds each, mean Euclidean distance to the first demonstrated target fell from **22.58 to 9.26 mm**, with lower error in all 25 pairs. The denominator is five scenes with repeated draws. The distance to a demonstration target also differs from the distance to the saved starting position that triggered the stop.

I used [the synthetic adapter](../adapter/actions.py) to check the channel math and [scene summaries](../data/padding.csv) to verify the effect size. The 20 physical trials all used the correction. I have no matched physical A/B estimate for task success.

![Condition slots and mean error by target](../assets/padding.svg)

## 5. The missing 113 seconds and the recurring four-second pause

I separated two timing problems. In an early one-chunk run the client recorded 117.854 s elapsed, 1.312 s for inference and 2.716 s for cache writeback. Twelve commands at the nominal cadence accounted for another 0.8 s. That left **about 113 s unexplained**. Synchronous console output occurred between prediction and execution. Video writes and scheduling were also possible contributors. The old timestamps could not locate the stall.

I could test what happened *after* a pause. With a simulated clock and fake devices, a 112 s pause before dispatch left the old client able to submit all 12 stale targets. The old run-level time check happened after the entire chunk and cache update. I added monotonic deadlines around requests and individual submissions, based the next interval on the completed write, and moved video encoding out of the execution loop. In the revised simulation a pause before the first target yielded zero submissions. A pause during filtering of target six left exactly five, with no catch-up writes. These were offline regression tests of the experimental client. The motion client is excluded here, and software cannot retract an already submitted command.

The recurring delay in the formal runs had a different explanation. I chose the **same 833 continuing 16-target chunks** for all four measurements below. I excluded each trial’s shorter first chunk and its terminal chunk, which had no successor.

| Mean duration | Seconds |
| --- | ---: |
| Client prediction round trip | 1.147 |
| First target write through chunk exit, excluding cache update | 1.115 |
| Client cache update round trip | 2.028 |
| Request start to next request start | 4.290 |

Only 0.706 s on average was inside the server cache function. The remaining 1.322 s includes transport and work outside that function. A network-only attribution would require more instrumentation. This breakdown explains why the 0.981 s local replay measurement could coexist with a 4.290 s physical cycle.

I used this small calculation to guard against silently changing denominators. It runs at the repository root using [chunks.csv](../data/chunks.csv).

```python
from statistics import fmean
from ur5_eval import load

rows = [c for c in load().chunks if c.writes == 16 and c.cycle_ms is not None]
assert len(rows) == 833
for key in ("infer_ms", "execution_ms", "kv_ms", "kv_server_ms", "cycle_ms"):
    print(key, round(fmean(getattr(c, key) for c in rows) / 1000, 3))
```

## 6. Would more chunks have rescued every near miss?

![Trial 2 recovery and placement](../assets/media/recovery.gif)

I had three reasons to suspect the 64-chunk limit. Trials 7, 15 and 17 all ended with green in the gripper. I used each trial's last stable closure as a common reference. Successful transfers used 132–174 action intervals from that point to confirmed release, with a median of 145.

| Trial | Last close index | Remaining intervals out of 1,020 | Observed outcome |
| ---: | ---: | ---: | --- |
| 7 | 974 | 46 | Still far from the box |
| 15 | 968 | 52 | Transfer unfinished |
| 17 | 875 | 145 | Above the box, still holding green |

Trial 17 had as many intervals as the median successful transfer. It undermined my assumption that all three failures followed the same timing pattern. It leaves open what one more chunk would have done.

For trial 15, I looked earlier. The gripper closed empty at index 444, reopened at 919 and closed again at 968. Of the 524 intervals spent retrying, **475 elapsed before reopening** and 49 elapsed during repositioning. The same split across the ten complete retry events put the median wait to reopen at 154 intervals, versus 30.5 in six training examples. Two further empty closures had no observed reclose. I excluded them from retry durations and kept both trials in the outcome count.

I would test earlier recognition of an empty grasp separately from a larger chunk budget. I would also retain object-level scoring. In trial 10 the gripper carried a yellow star, so even perfect empty-grasp detection would have missed that error.

[Trial records](../data/trials.csv) · [Retry intervals](../data/recovery.csv) · [Regression tests](../tests/test_evaluation.py) · [Definitions and exclusions](evaluation.md)


[Trial 15 with synchronized gripper feedback](../assets/media/retry.mp4)

![Trial 15, one 475-interval empty closure](../assets/media/empty-close.jpg)

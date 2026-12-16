# Reproducing the UR5 evaluation

Run from the repository root with Python 3.10 or newer. The audit needs only the standard library. It reads local CSVs, performs no network or hardware operations and does not load model weights.

```sh
python -m ur5_eval
python -m ur5_eval --json
python -m unittest discover -s tests
```

Pass `--data-dir PATH` to check another copy of the same export. The schema, trial IDs, replay grid and chunk protocol are specific to this study. A malformed join, missing terminal record or inconsistent duration fails the command before it prints any statistics. The JSON contains fractions in [0, 1], while the terminal report displays percentages.

The release supports recomputing the statistics and checking consistency between tables. The object labels come from a manual review of the physical outcomes and two camera views. I included [selected visual evidence](media.md). Independent relabeling of all 20 trials would require the full recordings. The source archive, absolute timestamps, poses, operator details, machine identifiers and raw logs remain excluded.

## What counts as a trial

One task requires placing the red cylinder in the brown box, **then** the green cylinder in the black box. The workspace also contains two distractors. A successful retry counts if the final placements follow the requested order. Trial 5, for example, starts with an empty closure near the green object. The first object successfully carried is red.

The cohort includes all 20 started evaluation runs on one rig under one instruction, checkpoint 260, video and action guidance scales of 1, three video and five action denoising steps, corrected first-chunk padding and a 64-chunk limit. It excludes earlier commissioning runs, passive predictions, single-chunk checks and exits before policy execution. Deadline and state-check stops during execution stay in the denominator. Client and server runs were matched by comparing the complete per-chunk predictions before export. Trial IDs follow the recorded run order.

| Outcome | Count | Interpretation |
| --- | ---: | --- |
| Red carried | 20/20 | First milestone |
| Red placed in brown | 20/20 | Both red milestones met |
| Green carried after red placement | 17/20 | Third milestone |
| Green placed in black | 13/20 | All four milestones met |

The primary endpoint is **13/20 (65%)**. The Wilson 95% interval of 43.3% to 81.9% is descriptive under an independent binary trial approximation. Reusing the same rig and task limits generalization. Trial 13 had a layout disturbance before the first grasp. Excluding it gives 12/19. Counting completed milestones instead gives 70/80, which measures partial progress.

### A stop signal can misidentify task completion

The release flag tracks a gripper opening in the black-box region. It carries no information about object identity. The trial-level confusion matrix uses physical completion as the reference label.

| Stop signal | Task completed | Incomplete |
| --- | ---: | ---: |
| Black-region release | 13 | 1 |
| Other stop | 0 | 6 |

Trial 10 placed a yellow star in the black box while the green object stayed on the table. Counting all 14 release signals would raise the reported rate by five percentage points. Zero observed false negatives is specific to this cohort.

| Failure group | Trial IDs | Evidence at termination |
| --- | --- | --- |
| Chunk budget exhausted | 7, 15, 17 | Green held, placement incomplete |
| Control deadline | 8 | Green left on table |
| Gripper command deadline | 9 | Green held during transfer |
| State check | 12 | Green did not travel with the gripper |
| Wrong object | 10 | Yellow star in black box |

These are observed outcomes and stop conditions. The logs do not identify a unique physical cause of the three abnormal stops. The budget-limited trials had 46, 52 and 145 action intervals after their last stable closure. Successful transfers used 132 to 174 intervals, median 145. An extension of the budget was never tested.

## Recovery events

A closure is marked empty if the gripper carried no object at the reviewed lift, including a slip before that point. The 50 closures comprised 20 red, 17 green, one yellow and 12 empty lifts. Ten empty closures had a subsequent reopen and reclose. The last closures of trials 8 and 12 had no observed reclose and contribute no complete recovery interval. The ten complete events occurred in seven trials, four of which ultimately succeeded. Trial 5 illustrates why another closure can target a different object.

| Split | Complete events | Closed | Open before next close | Total to next close |
| --- | ---: | ---: | ---: | ---: |
| Training demonstrations | 6 | 30.5 | 74.5 | 104.5 |
| Held-out demonstrations | 1 | 80 | 69 | 149 |
| Physical evaluation | 10 | 154 | 52 | 235.5 |

Each column reports the median of its own per-event action interval counts. The total is computed per event **before** taking the median. Among complete events, the largest difference appears before reopening. Live closed time had a median of 41.759 s, including waits across chunks. Converting action counts using a nominal control rate would miss these waits. The groups differ in sampling and scene histories, events can repeat within a trial, and incomplete intervals are censored. These observations cannot isolate a training-data effect.

## Timing boundaries

Timing uses client monotonic durations from the model reset request through the end of stopping. Homing, waiting for user confirmation and encoding the final video are excluded. Each inference produces one chunk. The first chunk skips four conditioning slots and has 12 executable targets. Subsequent chunks have up to 16. Each trial ends with one terminal chunk, possibly partial, with no further cache update or request.

| Quantity | Events | Mean |
| --- | ---: | ---: |
| Client inference round trip | 873 | 1,150.20 ms |
| Server inference function | 873 | 1,059.31 ms |
| Client KV cache update round trip | 853 | 2,019.92 ms |
| Server KV update function | 853 | 705.25 ms |
| Request start to next request start | 853 | 4,278.57 ms |
| First 12-target cycle | 20 | 3,787.19 ms |
| Regular 16-target cycle | 833 | 4,290.37 ms |
| Last write to next chunk's first write | 853 | 3,236.91 ms |

The 853 cycles equal 873 requests minus 20 final chunks. Removing 20 initial chunks leaves 833 regular cycles. Percentiles use linear interpolation at rank `p * (n - 1)` in the sorted event sample. Each round trip contains its server function. The remainder includes transport, serialization, queueing and other overhead. It cannot be assigned entirely to network latency.

The disjoint budget totals 3,693.857 s. Inference accounts for 27.18%, cache updates 46.64%, and the execution span 25.95%. The remaining 0.23% includes reset, dispatch and stopping. The program uses unrounded input sums for shares. Execution includes capture, checks and waits. Among later chunks, the latest observation is already 3.194 s old on average when predictions become ready.

The mean within-chunk write interval pools 12,879 gaps by weighting each chunk mean by `writes - 1`. Its reciprocal is 14.35 writes/s. Over the full client time, 13,752 writes yield 3.72 writes/s. There are 13,750 post-write captures and 13,749 feedback measurements. Keep each count separate to preserve the missing tail samples of trials 8, 9 and 12.

## Offline experiments

**Checkpoint and sampling comparisons.** The 18 rows use the same five held-out demonstration trajectories from a 60/5 split. Each setting covers 3,236 valid target points, 205 inference calls and 201 complete local cycles. The five trajectories were reused for selection. Model-history replay feeds prior predicted actions alongside recorded observations. The separate demo-history control instead supplies demonstrated action history. The step-260 demo-history MAE of 4.92 mm only describes that conditional replay.

Position MAE averages absolute coordinate errors across axes and valid points. Closed-command F1 pools predictions and demonstration commands thresholded at greater than 127.5. The study ranked each group by `xyz_mae_mm + 50 * (1 - close_f1)`, lower first. This heuristic ranks step 220 first among ten standard settings. The deployment choice was step 260 from a smaller sampling sweep. At step 260 with model history, switching from CFG 5 and 5/10 denoising steps to CFG 1 and 3/5 steps changed per-axis MAE from 58.39 to 55.44 mm, closure F1 from 84.09% to 87.92% and the local prediction-plus-cache-update time from 1.833 to 0.981 s. This 1.87x ratio excludes robot execution and transport. The grid does not include step 220 at 3/5. The CSV contains aggregate metrics rounded at source, so the audit can reconstruct the ranking but cannot recompute F1 from raw labels.

**First-chunk padding.** A uses zero in normalized space. B uses the training transform of raw zero, including clipping. In CPU FP32 replay at step 260, each pair shares its video cache and action noise. Five validation scenes use five action seeds each (42 through 46), with video seed 42. After skipping four padding slots, mean Euclidean distance from the first predicted target to the first demonstration target changed from 22.58 to 9.26 mm. Across the first 12 valid targets, per-axis MAE changed from 15.58 to 7.83 mm. B was lower in all 25 pairs for both metrics. The export contains per-scene means and win counts. It supports weighted aggregation, with five distinct scenes and no independent seed-level reconstruction. Physical trials used B only, so their success rate cannot establish an A/B deployment effect.

## Data dictionary

[padding_curve.csv](../data/padding_curve.csv) contains the first 12 target positions in the chunk as ordinal indices and their mean 3D distances (mm) across 25 paired replays. These are the per-target means used by [the curve generator](../tools/padding_figure.py). This supplementary plot table is validated by its own tests. It is not needed by the five-table CLI audit.

All IDs and indices start at one. Duration columns ending in `_ms` use milliseconds. Empty cells indicate structurally unavailable measurements. The loader checks exact headers, valid joins, timing containment and missingness.

### [trials.csv](../data/trials.csv)

| Column | Meaning |
| --- | --- |
| `trial`, `stages` | Run index and number of ordered physical milestones reached |
| `carry` | Object at each reviewed lift in closure order. R red, G green, Y yellow star, E empty |
| `stop` | Client stop condition. The wrong-object label is derived separately from the carry review |
| `disturbed` | 1 for a pre-grasp layout disturbance, 0 otherwise |
| `chunks`, `writes`, `last_close` | Prediction count, submitted target count and target index of the last stable closure |
| `wall_ms` | Total client duration under the stated timing boundary |

### [chunks.csv](../data/chunks.csv)

| Column | Meaning |
| --- | --- |
| `trial`, `chunk` | Trial key and sequential chunk number |
| `writes`, `captures`, `measured` | Submitted targets, paired-camera samples and subsequent robot feedback samples |
| `infer_ms`, `infer_server_ms` | Prediction round trip and nested server function |
| `execution_ms` | First target write through chunk exit, excluding KV update |
| `kv_ms`, `kv_server_ms` | Cache update round trip and nested server function, blank on final chunks |
| `cycle_ms`, `bridge_ms` | Request start to next start, and last write to next first write, blank on final chunks |
| `within_mean_ms` | Mean adjacent target-write gap inside this chunk, blank with one write |
| `age_ms` | Age of latest source observation at prediction readiness |

### [recovery.csv](../data/recovery.csv)

Each row describes one completed retry. `split` is train, val or live. Within each split, `case_id` identifies a demonstration or trial. Only live IDs join to the trial table. `closure` is the empty closure's ordinal. `closed_steps` counts intervals until reopening and `open_steps` counts intervals from reopening to the next closure. Live-only `closed_ms` and `retry_ms` measure time to reopening and to the next closure, both relative to the same initial closure.

### [offline.csv](../data/offline.csv)

`history` indicates model or demo actions. `checkpoint` is the training update number. `video_cfg` is the video guidance scale. `video_steps` and `action_steps` are denoising counts. `xyz_mae_mm`, `close_f1` and `cycle_s` report per-axis error, closed-command F1 and local cycle duration in seconds.

### [padding.csv](../data/padding.csv)

`scene` is a local validation index and `pairs` is the seed count. Prefixes `first_` and `mae_` denote first-target Euclidean distance and 12-target per-axis error. Suffixes `a_mm` and `b_mm` denote the condition means. Suffix `wins` counts pairs in which B had strictly lower error.

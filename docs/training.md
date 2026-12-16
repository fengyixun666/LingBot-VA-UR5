# From two RGB streams to one policy

The experiment used the released [LingBot-VA source](https://github.com/Robbyant/lingbot-va/tree/7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb). The released checkpoint used a shared transformer with 30 layers and 30 action channels. The diagrams here describe that implementation.

## 1. Data and time

The task was ordered placement of two cylinders, with two distractors. Teleoperation produced 65 episodes, 44,556 paired instants and 89,112 RGB images. Whole episodes went to either training (60) or validation (5). Rotation was fixed during the task. Generalization to other orientations, instructions or rigs remains untested.

| Field | Meaning | Representation |
|---|---|---|
| `observation.images.cam_high` | Global, cropped to 4:3 before scaling | RGB |
| `observation.images.cam_left_wrist` | Wrist-mounted camera | RGB |
| `action` | Commanded XYZ and commanded gripper | Four scalars per time step |
| `observation.state` | Measured TCP translation and measured gripper | Separate feedback for analysis |

Each model input view is 192 × 256 pixels. Each encoded view has a 12 × 16 spatial grid. Concatenation across width yields 12 × 32. The image and action clocks matter more than nominal frame rates here. Use a common time base and trim both views and the command stream together.

The offline [action reference](../adapter/actions.py) implements the trimming and mapping contracts. It finds motion from consecutive commanded translations or gripper changes, keeps up to three initial and eight trailing idle frames, and trims the end to a valid length. It assumes synchronized, complete inputs, as in the conversion run. Check for late or missing captures before using it on another dataset.

```text
29 synchronized frames → 28 action transitions
                         + 4 leading conditions
                         = 32 action slots
first block   [condition × 4][targets × 12]
next block    [targets × 16]
```

For a retained sequence of T = 1 + 4k observations, the encoder yields 1 + k latent frames. Four slots per latent frame give T + 3 rows. Prefix four raw zero rows, then take T + 3 rows. The last observation has no following transition. A final incomplete block is scored only for valid targets. The notebook-free demo uses synthetic quantiles.

```bash
python -m adapter.actions
python -m unittest discover -s tests -p test_alignment.py
```

The command channels map to zero-based slots 0, 1, 2 and 28. Compute the 1st and 99th percentiles per active channel using the training split only. Use `Quantiles(...).as_norm_stat()` to form the 30-channel JSON structure. Pad, normalize, clip, then mask inactive channels.

```text
u = clip(2 * (a - q01) / (q99 - q01 + 1e-6) - 1, -1.5, 1.5)
```

## 2. A first-block discrepancy

Four condition slots are skipped by the client. They still participate in the action block's computation. A zero in normalized space represents approximately the midpoint of the quantile range. The dataset passed a **raw zero** through the transformation above. For one example channel that value clipped to −1.5. After alignment the four condition slots share this vector, with all other channels masked.

The correction must reach both the forward pass and the scheduler's restoration of the first group. The [patch](../patches/ur5-adaptation.patch) prepares the normalized template once at reset and reuses it at each applicable iteration. Later chunks receive no start padding. At the selected setting the first block uses five denoising steps plus the final cache pass.

With cached video and action noise shared within each pair, the mean first-target Euclidean distance to the demonstration fell from **22.58 to 9.26 mm**. All 25 pairs improved. These represent five held-out episodes with five action seeds each. The first 12 targets' coordinate MAE fell from 15.58 to 7.83 mm. The former measures one 3D distance, the latter averages scalar errors. See the [scene means](../data/padding.csv). The comparison used offline FP32. No before/after causal claim about hardware success follows from it.

## 3. Post-training on long trajectories

The longest raw episode had 1,026 steps. Trimming left 1,009 frames, or 253 latent frames. A smoke test at 30 latent frames missed the memory peak. In the main run each stage kept one example per worker per microstep.

| Retained updates | Devices | Accumulation | Global batch |
|---|---:|---:|---:|
| 1–60 | 6 | 4 | 24 |
| 61–100 | 2 | 12 | 24 |
| 101–220 | 6 | 4 | 24 |
| 221–300 | 4 | 6 | 24 |

This counts the lineage of retained checkpoints. Each restart loaded transformer weights and restored a step counter. AdamW and the learning-rate scheduler were re-created. Equal global batch size leaves the restart dynamics different from uninterrupted training.

| Symptom | Engineering change | Trade-off |
|---|---|---|
| Data initialization stalled | Create one repository directly, bound the process pool otherwise | Less process creation after accelerator setup |
| Memory exhaustion during accumulation | FSDP2 CPU offload with synchronization on each microstep, disable fused AdamW in that mode | More communication and host work |
| Gradient clipping failed on CPU shards | Route CPU collectives through Gloo and CUDA collectives through NCCL | Requires both backends |
| Missing optional kernel package | Allow non-FlashAttention paths to import, fail clearly when a missing kernel is requested | Flex/torch and FlashAttention can differ in speed |

## 4. Apply the port to a clean checkout

The portable patch is for upstream commit `7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb`. Start at this repository's root. Use a new checkout and leave a running installation untouched.

```bash
patch_file="$PWD/patches/ur5-adaptation.patch"
git clone https://github.com/Robbyant/lingbot-va.git lingbot-upstream
cd lingbot-upstream
git checkout --detach 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb
git apply --check "$patch_file"
git apply "$patch_file"
```

Follow the pinned [upstream installation instructions](https://github.com/Robbyant/lingbot-va/blob/7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb/INSTALL.md). The historical environment used Python 3.10, PyTorch 2.9.0+cu126, LeRobot 0.3.3, diffusers 0.36.0, transformers 4.55.2 and NumPy 1.26.4. These packages are only needed for model work.

Set `UR5_ENABLE=1` to register the custom preset. Local paths and statistics are deliberately required. The patch also supports the normal upstream configurations with this opt-in unset.

| Variable | Expected input |
|---|---|
| `UR5_MODEL_PATH` | Complete model folder with transformer, VAE, tokenizer and text encoder |
| `UR5_NORM_STAT_JSON` | Train-derived JSON with a `norm_stat` object and finite length-30 `q01` and `q99` arrays |
| `UR5_DATASET_PATH` | Training only. LeRobot v2.1 root with metadata, precomputed latents and `empty_emb.pt` |
| `UR5_SAVE_ROOT` | Training only. Dedicated output directory |
| `UR5_FSDP_CPU_OFFLOAD` | Set to 1 for the recorded offload and mixed-backend policy |
| `UR5_GRAD_ACCUM` | Match the worker count to the table above |
| `UR5_RESUME_FROM` and `UR5_START_STEP` | Optional matched checkpoint directory containing `transformer/` and numeric step |
| `UR5_GUIDANCE_SCALE`, `UR5_VIDEO_STEPS`, `UR5_ACTION_STEPS` | For the evaluated inference setting use 1, 3 and 5 respectively. Keep `UR5_ACTION_GUIDANCE_SCALE=1` as in every recorded run. |

The dataset uses a single `action_config` interval per episode, from frame 0 up to its exclusive length, with the instruction in `action_text`. Precompute features using the pinned dataset layout and keep the five validation episodes out of the training root. Verify that the two camera keys match your feature files. The prepared training preset is `ur5_train`, with learning rate 1e−4 and checkpoint interval 20 by default. Use the upstream trainer only on allocated resources with your own data. A six-worker initial segment uses four accumulation steps. The model-only preset is `ur5`.

The patch applied cleanly to the pinned sources. Isolated CPU checks compared preprocessing and the padding update with the experiment implementation, including FP32 and BF16. These checks do not train a model or validate an installation on another robot. The original start-condition change ran as a wrapper. This port moves it into the inference loop, replaces machine-specific defaults with explicit inputs, and makes an unavailable optional kernel fail at selection time.

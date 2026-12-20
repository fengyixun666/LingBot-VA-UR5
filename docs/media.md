# 真机录像与判分 / Field video index

动图为抽帧预览，点击查看完整视频。 / Click each animated preview for the full video.

[中文首页](../README.md) · [English](../README_EN.md) · [工程复盘](engineering.zh-CN.md) · [Local player](../showcase.html)

轮次按控制端执行顺序编号。视频保留双相机画面和动作阶段标注，省略段间等待。实际用时见[控制端计时](../data/trials.csv)。

## 早期与后续实验 / Additional runs

[Step 60 · 预测与段末实拍](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4) · [异步成功录像](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4) · [时间线与评测条件](async.md)

[![早期预测与段末实拍](../assets/media/step60.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4)

[![异步录像双相机画面](../assets/media/async-fdm.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4)

Step 60 uses a held observation below each independently decoded forecast. The async video preserves the 561 recorded camera pairs in order. Both sessions were separate from the 20 scored trials.

## 01　四次执行 / Four physical trials

[![Trial 1, accelerated preview](../assets/media/ordered-sort.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4)

[播放四段实机录像 / Open the 52-second reel](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4)

| 片中起点 · Start | 轮次 · Trial | 原录像帧号 · Source frames | 画面记录 |
|---|---|---|---|
| 00:00.00 | 1 | 0–574 | 红柱进入棕盒，然后绿柱进入黑盒 |
| 00:20.17 | 2 | 403–885 | 绿柱滑向棕盒旁，随后被重新抓起并放好 |
| 00:37.27 | 10 | 375–548 | 夹爪在黑盒上方松开，盒中是黄色星星 |
| 00:44.07 | 17 | 815–1,020 | 绿柱到了盒口，达到段数限制时仍被夹持 |

The left panel shows the fixed camera, the right the wrist camera. Each excerpt preserves capture order at 30 fps with a one-second hold at the end. Source frame indices start at zero. The reel omits planning pauses. For performance measurements see [chunk timings](../data/chunks.csv).

## 02　逐段预测 / Rolling predictions

[![Predicted and observed global and wrist views](../assets/media/prediction.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4)

[第 1 轮逐点对照 / Play 574 paired observations](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4)

第 1 轮的 37 个动作块共 148 个潜帧。连续解码并去掉首个条件画面后，共得到 588 个预测位置。最后 14 个目标没有下发，因此对照视频只保留了 574 对画面。前 572 对来自服务端回传，最后 2 对由同轮控制端录像补齐。

Each chunk uses earlier observations as context. Predictions appear above the post-action camera samples. Pairing by action index can include sensing and actuation lag. The 15 fps playback omits the gaps between chunks. The client recorded 154.35 seconds from reset to stop.

## 03　重试花在哪里 / Retry timing

[![Trial 15, accelerated gripper trace](../assets/media/retry.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4)

[第 15 轮 · 同步夹爪读数 / Watch the synchronized trace](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4)

图中蓝线为夹爪指令，黄线为位置读数，白线跟随第 420 至 1,020 点的画面。计时从第 444 点开始，包含实际等待时间。

The plot follows target index, 420 through 1,020. Blue is the command and yellow is the position readback in device units. The counter uses logged target-write times relative to index 444. Its jumps include real waits that are absent from the action-indexed frames.

![Global-camera samples at frames 444, 584, 765 and 919](../assets/media/empty-close.jpg)

第 15 轮的四帧只是动作窗口的取样。连续闭合的判断来自[夹爪事件表](../data/recovery.csv)。从 444 到 919 是 475 个动作间隔，从 919 到 968 是 49 个。这里的 132.397 秒是第一次闭空到再次张开的实测经过时间。

The gripper history distinguishes a prolonged empty closure from repeated grasp attempts. The frames illustrate the positions reached during this interval. They cannot establish what the model recognized or when.

The clips are selected excerpts from one evaluation cohort. The full raw data, device details, controller software and operator footage remain outside this repository.

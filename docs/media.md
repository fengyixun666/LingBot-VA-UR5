# 真机录像与判分 / Field video index

[中文首页](../README.md) · [English](../README_EN.md) · [工程复盘](engineering.zh-CN.md) · [Local player](../showcase.html)

我按控制电脑的执行顺序编号。回放只保留两路相机画面，加上视角、动作阶段和结果说明。它没有声音，不能用片长估计实机耗时。

## 01　四次执行 / Four physical trials

[![Three terminal observations](../assets/media/end-states.jpg)](../assets/media/trials.mp4)

[播放四段实机录像 / Open the 52-second reel](../assets/media/trials.mp4)

| 片中起点 · Start | 轮次 · Trial | 原录像帧号 · Source frames | 我核对的现象 |
|---|---|---|---|
| 00:00.00 | 1 | 0–574 | 红柱进入棕盒，然后绿柱进入黑盒 |
| 00:20.17 | 2 | 403–885 | 绿柱滑向棕盒旁，随后被重新抓起并放好 |
| 00:37.27 | 10 | 375–548 | 夹爪在黑盒上方松开，盒中是黄色星星 |
| 00:44.07 | 17 | 815–1,020 | 绿柱到了盒口，达到段数限制时仍被夹持 |

The left panel is the fixed camera. The right panel is the wrist camera. I kept the order of captured frames within each excerpt and encoded the reel at 30 fps, with a one-second hold at each chapter end. Frame indices are zero-based. The camera sequence follows action submissions, with planning pauses omitted. The homepage GIFs are further subsampled. The time base for performance analysis is the client log in [chunks.csv](../data/chunks.csv).

## 02　逐段预测 / Rolling predictions

[![Predicted and observed global and wrist views](../assets/media/prediction.jpg)](../assets/media/prediction.mp4)

[第 1 轮逐点对照 / Play 574 paired observations](../assets/media/prediction.mp4)

我沿时间维连续解码 37 个块，共 148 个潜帧。去掉首个条件画面后得到 588 个预测位置。最后一次释放后，这轮结束，14 个后续预测没有提交。我只把 574 个已提交位置放进视频。前 572 对使用服务端回传画面，最后 2 对补自控制端同轮录像。

Each chunk conditions on earlier observations. I show forecasts on the top row and post-action camera samples on the bottom. Pairing is by action index and can include sensing and actuation lag. The 15 fps playback deliberately leaves out gaps between chunks. The full reset-to-stop time was 154.34 seconds.

## 03　重试花在哪里 / Retry timing

[第 15 轮 · 同步夹爪读数 / Watch the synchronized trace](../assets/media/retry.mp4)

我将第 420 至 1,020 点的指令和实测夹爪位置叠在同一条动作轴上。蓝线为指令，黄线为读数。白线跟随当前画面，计时从第 444 点起算，包含停顿。

The plot follows target index, 420 through 1,020. Blue is the command and yellow is the position readback in device units. The counter uses logged target-write times relative to index 444. Its jumps include real waits that are absent from the action-indexed frames.

![Global-camera samples at frames 444, 584, 765 and 919](../assets/media/empty-close.jpg)

第 15 轮的四帧只是动作窗口的取样。连续闭合的判断来自[夹爪事件表](../data/recovery.csv)。从 444 到 919 是 475 个动作间隔，从 919 到 968 是 49 个。这里的 132.397 秒是第一次闭空到再次张开的实测经过时间。

I used the gripper history to distinguish one prolonged empty close from several attempts. The images illustrate the positions reached during this interval. This event does not establish what the model recognized or when.

The clips are selected excerpts from one evaluation cohort. The full raw data, device details, controller software and operator footage remain outside this repository.

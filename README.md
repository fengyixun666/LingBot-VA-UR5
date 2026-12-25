# LingBot-VA · 从双相机示教到 UR5 连续分拣

**[项目在线展示 ↗](https://fengyixun666.github.io/LingBot-VA-UR5/)**　 /　 **[直接看实验 ↗](https://fengyixun666.github.io/LingBot-VA-UR5/report.html)**　 /　 **[真机视频 ↗](https://fengyixun666.github.io/LingBot-VA-UR5/showcase.html)**

![LingBot-VA · Red to brown, then green to black](assets/ur5.svg)

从四件物体里挑出红柱放进棕盒，再把绿柱放进黑盒。两个盒子固定，每轮改变物体摆位。**20 轮同步评测中，红柱全部放对，17 轮带起绿柱，13 轮按序完成。**

我用手柄采集 65 条双相机示教，将 5B 级 LingBot-VA 适配到单臂 UR5，完成全参微调、离线选型和真机部署。后续单独测试了异步推理，检查下一段动作能否在当前段结束前到达。

[English](README_EN.md) · [工程日志](docs/engineering.zh-CN.md) · [训练适配](docs/training.md) · [真机录像](docs/media.md) · [源码补丁](patches/ur5-adaptation.patch)

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/ordered-sort.gif" width="840" alt="第 1 轮完整顺序分拣。左侧全局相机，右侧腕部相机。点击查看四个代表案例。"></a>
</p>

*同步评测第 1 轮。左侧看运动路径，右侧看夹爪和物体。动图按动作序号加速，省略段间等待。点击查看四轮实拍。*

## 从手柄指令到模型的动作空间

| 实际问题 | 我的处理 |
|---|---|
| 夹爪有响应延迟，训练标签取哪个值？ | 同步记录下发指令和实测状态，用目标位置与夹爪指令作标签，用传感器读数复盘执行偏差。 |
| 模型预留了 30 维，分拣需要几维？ | 固定手腕朝向，把 x、y、z 和夹爪指令映射到第 0、1、2、28 通道，屏蔽其余通道的动作损失。 |
| 怎样对齐图像与动作？ | 按完整轨迹划分 60 条训练、5 条验证。转换为 LeRobot v2.1，流式 VAE 单独编码首帧，之后每 4 帧生成一个潜帧。 |

训练集裁剪后共 40,732 帧。全参微调时，长序列带来的显存峰值触发了溢出。我用 FSDP2 分片和 CPU 卸载，在梯度累积的每个微步同步梯度，并让 CPU 和 GPU 的通信分别走 Gloo 和 NCCL。训练分段使用 2 至 6 张 A800，调整累积步数保持全局批量 24，累计更新 **300 步**。

[双相机视野](assets/media/views.jpg) · [动作表示代码](adapter/actions.py) · [显存与分布式排障](docs/engineering.zh-CN.md)

## 第 60 步上机 · 预测里抓起了红柱，实拍里却抓空了

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4"><img src="assets/media/step60.gif" width="512" alt="上排模型预测，下排逐段显示末帧实拍"></a>
</p>

*点击查看 26 秒完整回放。上排模型预测，下排固定显示每段最后一张实拍。约 6.9 秒看第 8 段，预测中红柱跟着夹爪抬起，实拍中红柱留在桌上。*

这次联调留下 30 段预测、动作和实拍。最初我怀疑模型欠拟合。回放 5 条留出示教时，闭爪 F1 达到 85.75%，末端目标位置逐轴平均误差仍有 68.67 mm。**夹爪可以在正确的时间合上，却在错误的位置抓空。** 后续选型同时看位置、开合时序和计算时间，实际抓放结果由录像核对。

## 离线选型 · 为什么用第 260 步上机？

标准回放用示教录像作视觉输入，把模型上一段的预测动作写回历史。5 条留出示教上共比较 10 个检查点，下表列出主要候选，动作 CFG 始终为 1。位置误差取 XYZ 逐轴 MAE，闭爪 F1 衡量合爪时机与示教的吻合程度。

| 权重 | 视频 CFG | 视频 / 动作去噪步数 | 位置误差 | 闭爪 F1 | 本地预测 + KV 更新 |
|---|---:|---:|---:|---:|---:|
| 220 | 5 | 5 / 10 | **51.97 mm** | 80.52% | 1.834 s |
| 300 | 5 | 5 / 10 | 64.21 mm | 79.06% | 1.847 s |
| 260 | 5 | 5 / 10 | 58.39 mm | 84.09% | 1.833 s |
| 260 | 3 | 5 / 10 | 64.23 mm | 84.06% | 1.839 s |
| 260 | 1 | 5 / 10 | 61.04 mm | **89.09%** | 1.402 s |
| **260** | **1** | **3 / 5** | **55.44 mm** | **87.92%** | **0.981 s** |

**选权重。** 第 220 步在标准回放中位置误差最小。第 260 步的闭爪 F1 比第 220 步高 3.57 个百分点。对比最终第 300 步，260 的位置误差低 **5.82 mm**，闭爪 F1 高 **5.03 个百分点**。分拣要求连续抓放两次，因此我继续测试 260 的推理配置。

**调推理。** 视频 CFG 从 5 降到 3，仍要计算两份结果。降到 1 后只算有文本指令的分支，周期缩短至 **1.402 秒**。再同时减少两路去噪步数，单段本地用时从 1.833 降至 **0.981 秒**。最终选用表中最后一行，视频和动作均去噪到终点。

**查误差。** 离线录像沿着示教走，模型却可能预测了另一个方向。我固定录像和第 260 步的标准设置，仅把历史换成与录像匹配的示教动作，逐轴 MAE 从 58.39 降到 **4.92 mm**。这项对照说明回放误差对历史输入很敏感。真机表现另按物体是否入盒评估。

[18 组实验数据](data/offline.csv) · [历史动作对照](docs/engineering.zh-CN.md)

<details>
<summary>上机排障 · 被跳过的四个动作槽为什么还会影响起步？</summary>

训练先在原始指令上补零，再归一化。推理曾直接在归一化空间填零，夹爪通道反算后约为 127.5。四个槽虽然跳过执行，模型仍会读取。统一处理顺序后，5 个场景各跑 5 个随机种子，25 组离线配对的首点误差均下降，平均从 22.58 降到 9.26 mm。

![首段对齐实验](assets/padding.svg)

[配对数据](data/padding.csv) · [逐点曲线](data/padding_curve.csv)
</details>

## 同步闭环 · 7 轮失败都发生在第二次分拣

Windows PC 通过 WebSocket 请求 A800 推理。每段动作执行完，PC 把两路实拍传回服务器更新 KV 缓存，再计算下一段。控制端与服务端共匹配 **873 段预测**。

![20 轮抓取与放置阶段](assets/overview.svg)

**20 轮都放好了红柱，17 轮带起绿柱，13 轮放进黑盒。** 第 13 轮有人为扰动，最终完成。7 轮失败中，3 轮达到动作段上限，3 轮被控制保护中止，1 轮抓错目标。

![第 1、10、17 轮的终态](assets/media/end-states.jpg)

第 10 轮触发了黑盒区松爪，盒子里却是黄色星星。把录像和控制端日志对齐后，14 次黑盒区松爪中有 13 次符合完整任务要求。[逐轮记录](data/trials.csv) · [判分规则](docs/evaluation.md)

### 抓空以后，时间花在了哪里？

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/recovery.gif" width="840" alt="第 2 轮，绿柱滑到棕盒旁，夹爪空着抬起，随后重新定位、抓取并放入黑盒"></a>
</p>

*第 2 轮，绿柱滑走后，机械臂重新抓取并完成放置。*

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4"><img src="assets/media/retry.gif" width="840" alt="第 15 轮重抓与夹爪曲线 · 加速回放"></a>
</p>

*第 15 轮，画面下方的蓝线是夹爪指令，黄线是位置反馈。点击查看曲线与实拍。*

第 15 轮从夹空到再次闭合用了 524 个动作间隔，其中 **475 个间隔花在重新张开之前**，重新定位只用了 49 个。下一步值得优先测试能否结合夹爪读数更早识别空抓。

[空爪四帧对照](assets/media/empty-close.jpg) · [重试间隔](data/recovery.csv) · [逐段计时](data/chunks.csv)

### 模型预测和实拍怎样对齐？

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="840" alt="第 1 轮模型预测在上、执行后的相机画面在下，两排各有全局和腕部视角"></a>
</p>

*第 1 轮，上排预测，下排实拍。37 个动作块连续解码，按 574 个实际下发的目标配对。每段预测都会用到之前的真实反馈。*

<details>
<summary>本地复核 · 运行代码与离线播放器</summary>

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

Python 3.10+ 标准库即可运行。打开 `outputs/report.html` 查看逐轮分析，下载仓库后可用 [本地播放器](showcase.html) 浏览录像。[上游模型](https://github.com/Robbyant/lingbot-va) · [论文](https://arxiv.org/abs/2601.21998) · [工作分工](PROVENANCE.md)

</details>

## 异步推理 · 跨段指令间隔从 3.24 秒到 66.5 毫秒

![Plan the next chunk while the arm moves](assets/execution.svg)

本地计算已经低于一秒，真机为什么仍然走走停停？同步组 833 个常规段平均每 **4.290 秒**发起一次新预测，其中预测往返 1.147 秒、执行约 1.115 秒、缓存更新往返 2.028 秒。三项顺序发生。

我沿用 step 260，把下一段预测提前到当前段的执行期间。前向动力学模型（FDM）根据上一段实拍和正在执行的动作推演本段结束时的画面，再据此规划下一段。新的实拍传回后刷新历史。

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4"><img src="assets/media/async-fdm.gif" width="840" alt="异步真机双相机录像，加速预览"></a>
</p>

*异步第 4 次运行。点击看完整 15 fps 录像。560 个目标从首条写入到末条写入相隔 **37.27 秒**，35 次换段时，下一段最少提前 118.6 ms 到达。*

| 记录 | 换段次数 | 上段末条指令到下段首条指令的平均间隔 |
|---|---:|---:|
| 同步 · 20 轮，含首段 | 853 | 3,236.9 ms |
| 异步 · 4 次运行，含短测 | 113 | **66.5 ms** |

15 Hz 对应每拍约 66.7 ms。异步 113 次换段都提前收到下一段指令，跨段节拍接近段内节拍。4 次运行包含一次短测和三次完整任务尝试，其中一次完成，另外两次分别因手柄断开、碰盒后停机而中止。后续可在相同摆位上配对评测两种方式的成功率。

[异步实现与四组离线对照](docs/async.md) · [113 次换段原始计时](data/async_transitions.csv)

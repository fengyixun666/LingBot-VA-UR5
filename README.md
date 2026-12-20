# LingBot-VA · 从双相机示教到 UR5 真机分拣

[English](README_EN.md)  ·  [工程复盘](docs/engineering.zh-CN.md)  ·  [真机录像](docs/media.md)  ·  [训练与适配](docs/training.md)  ·  [上游补丁](patches/ur5-adaptation.patch)

我用手柄采集了 **65 条双相机示教**，对 LingBot-VA 做全参数微调，并在 UR5 上测试了双物体顺序分拣。任务要求先把红柱放进棕盒，再把绿柱放进黑盒。固定台架和指令的同步评测中，**20 轮中有 13 轮按序完成**。

## 第 60 步上机，预测抓起的红柱还在桌面上

我在训练到第 60 步时用 UR5 做了首次联调，保存了 30 段预测、动作和实拍。看第 8 段末尾（约 6.9 秒），模型预测红柱随夹爪抬起，实拍里红柱还在桌上。下排每段固定显示段末实拍。

[![上排模型预测，下排逐段显示末帧实拍](assets/media/step60.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4)

动图截取第 3 至 12 秒并加速。 [播放预测与实拍 · 26 秒](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/step60.mp4) · [早期联调记录](docs/async.md)

当时我怀疑早期权重欠拟合。回放 5 条留出示教时，夹爪闭合 F1 达到 85.75%，但末端目标逐轴平均误差仍有 68.67 mm。夹爪可以在正确的时间闭合，却在错误的位置抓空。因此后续选型同时检查位置、夹爪开合和推理耗时，最终按实物入盒判分。

## 训练与部署

| 问题 | 处理与验证 |
|---|---|
| 训练停在 `Setting up datasets...` | 只有一个数据集时直接初始化，跳过每个训练进程额外创建的进程池。后续运行进入训练循环 |
| 短序列通过，长序列显存不足 | 启用 FSDP2 CPU 卸载，每个微步同步梯度。针对梯度裁剪时的 CPU 规约错误，改为 CPU 用 Gloo、GPU 用 NCCL，随后保存了第 60 步检查点 |
| 本地回放周期缩短，真机仍有明显停顿 | 833 个有后续请求的 16 点常规段，平均请求周期为 4.290 秒，其中 KV 写回往返占 2.028 秒，含服务端计算 0.706 秒 |

训练集和验证集按完整轨迹划分，分别为 60 条和 5 条。5B 级模型累计更新 300 步。切换卡数时恢复模型权重与步号，优化器和调度器重新初始化。固定第 260 步权重，调整视频引导系数和两路去噪步数后，离线预测与缓存更新的平均耗时从 **1.833 降至 0.981 秒**。

[训练适配记录](docs/training.md) · [18 组离线指标](data/offline.csv) · [六次排障复盘](docs/engineering.zh-CN.md)

## 首段动作偏移与补零顺序

一次联调中，控制端拦下了首个目标。离线回算时，该目标距保存的起始位 **30.65 mm**。训练端先补零再归一化，推理端却在归一化之后填零。前四个动作槽虽然不下发，仍会参与块内注意力计算。

![首段四个条件槽和十二个有效目标，修正前后逐点距离曲线](assets/padding.svg)

修正补零顺序后，在 5 条留出示教上各用 5 个动作种子进行配对回放。每对共享权重、视频缓存和动作噪声。首个有效目标与示教点的平均欧氏距离从 **22.58 降至 9.26 mm**，25 对均下降。这项实验衡量离线首点误差，真机成功率增幅还需单独验证。

[动作处理实现](adapter/actions.py) · [逐场景结果](data/padding.csv) · [首段逐点均值](data/padding_curve.csv)

### 成功示教里的重抓动作

60 条训练示教中，**6 条包含重抓**，都在桌面附近开始纠正。只统计夹空后重新张开、再闭合的完整事件，训练集有 6 次，真机评测有 10 次。夹空到重新张开的中位间隔分别为 **30.5 和 154 个动作间隔**。

[采集时的两个判断与后续核验](docs/engineering.zh-CN.md) · [两路相机的起始视野](assets/media/views.jpg)

## 同步闭环评测 · 20 轮

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/ordered-sort.gif" width="840" alt="第 1 轮完整顺序分拣。左侧全局相机，右侧腕部相机。点击查看四个代表案例。"></a>
</p>

*第 1 轮。左侧为全局视角，右侧为腕部视角。动图按动作序号抽帧，省略段间等待。控制端记录的首轮用时为 154.35 秒。*

[四轮实拍 · 52 秒](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4)  ·  [夹爪曲线与实拍同步回放](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4)  ·  [模型预测与相机对照 · 38 秒](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4)  ·  [逐轮数据](data/trials.csv)

## 真机评测按物体和放置顺序计分

控制端与服务端共记录了 **873 段可逐一匹配的预测**。日志能确认指令和停止原因。判断放进去的是哪个物体，还需要结合两路录像。

![第 1 轮绿柱入盒，第 10 轮误放黄星，第 17 轮仍持绿柱。每列上方为全局、下方为腕部画面。](assets/media/end-states.jpg)

第 1 轮的绿柱已经落进黑盒。第 10 轮也触发了 `black_release`，但盒里是黄星，绿柱还在桌面。第 17 轮则停在盒口，绿柱还夹在爪间。20 轮中共记录到 14 次黑盒区松爪，只有 13 次满足任务要求。

| 现场结果 | 轮数 | 日志与录像 |
|---|---:|---|
| 两次放置均完成 | 13 | 红柱先入棕盒，绿柱再入黑盒。含 1 轮人为扰动 |
| 达到 64 段上限 | 3 | 第 7、15、17 轮重抓后仍持有绿柱 |
| 执行中止 | 3 | 第 8、9、12 轮分别为节拍超时、夹爪超时、状态检查异常 |
| 抓错目标 | 1 | 第 10 轮实际放入黄星 |

[20 轮分阶段结果](assets/overview.svg) · [判分标准及排除条件](docs/evaluation.md) · [逐段计时](data/chunks.csv)

## 夹空后，时间花在了哪里？

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/trials.mp4"><img src="assets/media/recovery.gif" width="840" alt="第 2 轮，绿柱滑到棕盒旁，夹爪空着抬起，随后重新定位、抓取并放入黑盒"></a>
</p>

*第 2 轮。绿柱滑向棕盒，机械臂先空爪抬起，后来重新抓到绿柱并完成放置。*

放好红柱后，6 轮在下一次抓取时空爪抬起。其中 4 轮随后抓到了绿柱，只有第 2 轮最终放入黑盒。其余 3 轮都在第 64 段结束。

[![第 15 轮重抓与夹爪曲线 · 加速回放](assets/media/retry.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4)

[静态四帧对照](assets/media/empty-close.jpg)

第 15 轮的录像里，机械臂在绿柱上方反复升降。夹爪记录显示，从第 444 点夹空到第 919 点重新张开，经过了 **475 个动作间隔**。重新定位到第 968 点再次闭合，只用了 **49 个间隔**。

第 17 轮重抓后仍有 145 个动作间隔，恰好等于成功组从抓稳绿柱到放下的中位数。只看停止原因，还无法判断多给几段能否完成放置。

[第 15 轮 · 画面与夹爪指令、位置读数逐点同步](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/retry.mp4) · [空抓恢复事件](data/recovery.csv) · [重试与中止记录](docs/engineering.zh-CN.md)

## 预测与实拍怎样对齐？

[![第 1 轮模型预测在上、执行后的相机画面在下，两排各有全局和腕部视角](assets/media/prediction.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/prediction.mp4)

第 1 轮的 37 个动作块连续解码后共有 588 个预测位置，其中 **574 个目标已下发**。按动作序号配对实拍，前 572 对来自服务端记录，最后两对由控制端录像补齐。剩余 14 个预测目标未下发。每段预测都会用到此前的实拍反馈。

## 在普通电脑上复核

仓库根目录下使用 Python 3.10 或以上版本。以下命令只依赖标准库，不启动模型或机器人。

```bash
python -m ur5_eval
python -m tools.explore
python -m adapter.actions
python -m unittest discover -s tests
```

双击 `outputs/report.html` 逐轮查看时延与终止记录。下载完整仓库后，也可以直接打开 [showcase.html](showcase.html) 分段看录像。

架构、初始权重和训练框架来自 [LingBot-VA 上游](https://github.com/Robbyant/lingbot-va)。我主要负责双相机采集、动作表示与训练适配、真机集成和评测。[实现分工与来源](PROVENANCE.md) · [论文](https://arxiv.org/abs/2601.21998)

## 异步推理 · 让下一段动作提前就绪

12 月 15 日的同步评测中，跨段两条指令平均相隔 3.237 秒。12 月 17 日，我沿用第 260 步权重，把下一段预测提前到当前段执行期间。用最近的实拍和正在下发的动作推演本段结束时的画面（FDM），再据此规划下一段。新实拍返回后更新历史。

[![异步真机双相机录像，加速预览](assets/media/async-fdm.gif)](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4)

[播放双相机录像 · 37 秒，15 fps](https://raw.githubusercontent.com/fengyixun666/LingBot-VA-UR5/main/assets/media/async-fdm.mp4) · [方法与分析](docs/async.md) · [113 次换段明细](data/async_transitions.csv)

这次完成分拣时，560 个动作目标从首条到末条相隔 **37.27 秒**。35 次换段时，下一段至少提前 **118.6 ms** 就绪。上方动图加速展示，完整录像保留了全部 561 对画面。

异步共跑了 1 次短测和 3 次完整任务尝试，1 次按序完成，另两次因手柄掉线和碰盒后停机而中止。4 次运行共有 **113 次换段**，跨段指令间隔平均 **66.5 ms**。这些数据说明提前规划能让指令连续下发。前文的 **13/20** 只统计同步组。

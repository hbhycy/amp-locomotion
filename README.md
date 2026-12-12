# AMP Locomotion · F3 人形机器人走停控制

在平地仿真里，F3 从行走切换到零速时，怎样让它少退几步？本项目用对抗运动先验（AMP）和 PPO 训练步行策略，再在原生 MuJoCo 中比较不同的速度反馈方式。保持策略权重不变，在零速指令到来时清零积分，默认站姿下的**累计后退距离从 36.8 cm 降到 1.4 cm**。

## 最终成果演示

[![F3 在 MuJoCo 中行走、减速并停下的环绕录像](evidence/preview.gif)](https://github.com/hbhycy/amp-locomotion/releases/download/v0.1.0-sim/F3_AMP_360.mp4)

**[下载 1080p 环绕演示](https://github.com/hbhycy/amp-locomotion/releases/download/v0.1.0-sim/F3_AMP_360.mp4)**　·　[观看左右对照](evidence/stop-comparison.mp4)　·　[查看验证报告](docs/results.md)

`v0.1.0-sim` 使用经过 4,000 次更新的策略。20 秒内连续切换三段前向指令，中间不重置。下表给出的是目标速度。

| 时间 | 指令 | 观察重点 |
| --- | ---: | --- |
| 00:00–00:06 | 0.60 m/s | 起步和连续迈步 |
| 00:06–00:12 | 0.30 m/s | 降速时步幅的变化 |
| 00:12–00:20 | 0.00 m/s | 对照视频左侧持续积分、右侧立即清零，留意停步后的反向移动 |

## 成长时间线

| 日期 | 问题与改动 | 验证结果 |
| --- | --- | --- |
| 2026-11-25 | 训练前先核对专家观测与在线观测的坐标系和顺序 | 用两帧检查 195 维特征，保存后恢复训练，策略与判别器都继续更新 |
| 2026-11-26 至 27 | 从两环境短训扩到 8,192 个并行环境 | 4,000 次更新，共 2,097,152,000 个采样步 |
| 2026-11-27 | 固定增益 0.68 时，默认站姿下慢行段均速达到 0.418 m/s。加入积分反馈 | 均速降到 0.330 m/s，但[停车后出现后退](evidence/walk-stop-feedback-side.mp4) |
| 2026-11-27 | [切到零速立即清零积分](evidence/walk-stop-immediate-side.mp4) | 保留慢行效果，默认站姿下停步最大位移从 28.9 cm 降到 11.2 cm |
| 2026-12-03 | 扩到五档起始速度，比较立即清零与接近静止后清零 | 后者在 22 对试验中有 19 对最大位移更小，但 1.20 m/s 档的最差结果变大 |

## 目录和快速验证

[源码](src/) 包含专家数据转换、训练、速度控制和仿真评估。[证据目录](evidence/) 保存录像、试验汇总和校验值。[测试](tests/) 覆盖速度控制与配对统计。

在仓库根目录用 Python 3.11 运行以下命令，无需 GPU、模型或动作文件。

```bash
python3 -m unittest discover -s tests -v
python3 src/report.py
sha256sum -c evidence/SHA256SUMS
```

预期 6 个测试通过，终端输出 `64/64` 和 `19/22`，校验项全部为 `OK`。这里重新计算的是已公布的试验统计。要运行合成数据上的 CPU 训练示例，或用自备资产做完整仿真，请按[复跑指南](docs/reproduction.md)操作。

## 上游、许可和版本

- [v0.1.0-sim](https://github.com/hbhycy/amp-locomotion/releases/tag/v0.1.0-sim) 覆盖平地仿真、短训恢复与原生 MuJoCo 评估。尚未做实机验证。
- 训练适配 [ccrpRepo/AMP_mjlab · 6c7a2947](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc)，使用其 RSL-RL 实现和观测历史补丁。依赖见 [CPU 环境](requirements.txt) 和 [仿真环境](requirements-sim.txt)。
- 仓库未附带上游源码、机器人模型、动作数据或训练权重。第三方组件遵循各自的许可条款。本版本未为项目代码或演示录像另行授予开源许可。

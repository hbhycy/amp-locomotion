# 复跑指南

[返回首页](../README.md) · [验证报告](results.md)

从仓库根目录执行。以下命令使用 Linux、Bash 和 Python 3.11。选择与手头资源相符的部分。

## 一　只用公开文件复核统计

```bash
python3 -m unittest discover -s tests -v
python3 src/report.py
sha256sum -c evidence/SHA256SUMS
```

这三步只读仓库，输出在终端。6 个测试应全部通过。报告读取 64 条汇总记录，按起始速度和初态配对，打印五档最差值及 `19/22`。校验覆盖四段 MP4、一个 GIF 和汇总 JSON。

## 二　运行 CPU 训练示例

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python src/smoke.py
```

示例在内存中生成圆周参考信号和阻尼质点运动。判别器用 512 对参考状态和 256 对策略状态学习区分动作风格，策略使用任务奖励和风格奖励进行裁剪目标更新。检查终端 JSON 中的 `actor_change` 和 `discriminator_change` 均大于零。此例只演示更新过程，不加载 F3，也不生成检查点。

## 三　用自备资产做仿真

完整训练需要 CUDA。原生 MuJoCo 评估在 CPU 上运行。以下使用独立虚拟环境和仓库外的工作目录，训练与评估共用同一份上游代码。

```bash
python3.11 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-sim.txt
export AMP_WORK="$(mktemp -d "$HOME/amp-work.XXXXXXXX")"
export AMP_UPSTREAM="$AMP_WORK/AMP_mjlab"
export AMP_OUTPUT="$AMP_WORK/runs"
mkdir -p "$AMP_OUTPUT" "$AMP_WORK/overlay"
git clone --filter=blob:none --no-checkout https://github.com/ccrpRepo/AMP_mjlab.git "$AMP_UPSTREAM"
git -C "$AMP_UPSTREAM" sparse-checkout init --cone
git -C "$AMP_UPSTREAM" sparse-checkout set rsl_rl src/tasks src/assets/robots mjlab_patch
git -C "$AMP_UPSTREAM" checkout --detach 6c7a2947fccc973e4af8e6d90e550400f1b6fcfc
cp -R "$(python -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("mjlab").origin).parent)')" "$AMP_WORK/overlay/"
cp "$AMP_UPSTREAM/mjlab_patch/mjlab/managers/observation_manager.py" "$AMP_WORK/overlay/mjlab/managers/"
export PYTHONPATH="$AMP_WORK/overlay"
export OMP_NUM_THREADS=1
export MUJOCO_GL=egl
```

保存 `AMP_WORK` 的实际路径，以便新终端复用。上游任务依赖按时间拼接的历史观测。补丁只覆盖工作目录中的 mjlab 副本。脚本优先导入固定提交里的 RSL-RL。版本组合按实测环境固定，详见 [requirements-sim.txt](../requirements-sim.txt)。

### 准备输入

将下表中的环境变量设为你有权使用的**仓库外绝对路径**。脚本不会下载模型、动作和权重。

| 变量 | 输入与适用步骤 |
| --- | --- |
| `AMP_SCENE` | 原生 MuJoCo 场景 XML，含自由根、28 个铰链关节、力矩执行器、地面和 IMU。评估使用 0.005 s 物理步长 |
| `AMP_ROBOT` | 对应的单机器人 MJCF，供 mjlab 构建并行环境。需匹配上游身体、足部和传感器命名 |
| `AMP_MOTIONS` | 单个 50 Hz 专家 NPZ 所在目录。需覆盖第 210 帧，关节和刚体顺序与场景一致 |
| `AMP_CSV` | 可选的 120 Hz 源文件。帧号列为从零连续的 Frame，关节列按场景关节命名，角度为度，root_translateXYZ 三列为厘米，root_rotateXYZ 三列为 XYZ 欧拉角，各列名以单个轴字母结尾 |
| `AMP_RUN` | 训练生成的目录，含 result.json 和 pilot-final.pt，仅回放与评估使用 |

已有匹配的 NPZ 可跳过转换。若从 CSV 开始，将 `AMP_CSV` 和 `AMP_SCENE` 指向实际文件，再执行以下命令。

```bash
export AMP_MOTIONS="$AMP_WORK/expert"
mkdir -p "$AMP_MOTIONS"
python src/export_expert.py
```

### 训练与恢复

```bash
python src/training_check.py
python src/train.py --envs 2 --updates 1
```

检查 `$AMP_OUTPUT/mjlab-smoke-*/result.json` 中的对齐误差和恢复参数变化量，再检查 `$AMP_OUTPUT/pilot-*/` 中的训练报告与检查点。短训只用于验证入口。历史演示的长训参数如下，需另行评估可用显存和耗时。

```bash
python src/train.py --envs 8192 --steps-per-env 64 --updates 4000 \
  --actor-hidden 1024 512 256 --critic-hidden 1024 512 256 \
  --amp-discr-hidden 2048 1024 512 --mini-batches 16
```

### 回放和评估

将 `AMP_RUN` 设成选定训练目录。加载器需要反序列化 Python 对象，仅对自己生成或确认可信的检查点启用以下开关。不要对来源未知的文件启用。

```bash
export AMP_TRUST_LOCAL_RUN=1
python src/sim2sim.py --command-gain 0.68 --stop-test --compare-release
python src/stop_sweep.py
python src/report.py "$AMP_OUTPUT/stop-summary.json"
```

第一条评估命令生成两种初态 × 四种控制方式的报告。第二条扩至 64 次试验。第三条汇总结果。结果写在 `AMP_OUTPUT` 下，默认使用仓库中被忽略的 `runs/`。同参数复跑时请切换输出目录以保存旧报告。

有桌面显示和 CUDA 时可运行 `MUJOCO_GL=glfw python src/play.py` 查看训练环境回放。原生场景额外诊断可运行 `python src/sim2sim.py --command-gain 0.68 --touchdown` 和 `python src/matched_impacts.py`，分别分析落脚附近的高频角速度和同侧、相近前向速度下的接触差异。

公开仓库不包含演示用的原始输入。换用其他动作、初态、模型或重新训练的权重后，结果可能不同。

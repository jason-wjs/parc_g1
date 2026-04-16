# `parc_g1` 项目实施计划

## 概述

`parc_g1` 作为独立仓库实现面向 Unitree G1 的 PARC pipeline，运行时依赖官方 `mjlab==1.3.0`，不 fork `mjlab`、不复制官方 G1 资产。项目长期目标是覆盖原 PARC 的 `parc_0` 到 `parc_4` 闭环；当前第一阶段完成定义锁定为 **Tracker MVP**：先打通 terrain-aware mjlab tracker，并让 `motionscope` 先承担 stage 4 的 batch `phys_record` 功能。

已锁定的关键决策：

- 规范数据格式：**PARC 原生 motion-terrain paired 数据** 为主格式，mjlab 侧通过 adapter 桥接。
- 第一阶段目标：**Tracker MVP**，含 `train/play/evaluate` 与 `motionscope/phys_record.py`。
- 顶层命名：原 `anim/` 改为 **`motion/`**，不使用 `motion_process/`。
- 资产策略：**不维护独立 `data/assets/`**；G1 的 XML/constants/STL 全部从 `mjlab` 官方 asset zoo 引用。
- 顶层只保留一个 **`motionscope/`** 模块；当前只实现 stage 4，后续再补完整交互工作台。

## 目标结构与接口

### 仓库骨架

- `docs/plans/`：存放项目计划、阶段计划、后续 RFC/设计记录。
- `data/configs/`：统一存放 `parc_0..4` 默认配置与各阶段子配置。
- `scripts/`：只放 shell 入口，保留语义化脚本：`setup_iter.sh`、`train_gen.sh`、`synthesize.sh`、`train_tracker.sh`、`play_tracker.sh`、`eval_tracker.sh`、`record_phys.sh`。
- `src/parc_g1/motion/`：承接原 `anim/` 的职责，放 motion library、共享运动表示与运动学辅助。
- `src/parc_g1/robot/`：只放 G1-specific 适配，统一封装官方 `mjlab` G1 asset zoo 的入口、joint/contact/body 映射。
- `src/parc_g1/utils/`：放共享工具，尤其是 `$DATA_DIR` 路径解析与配置加载辅助；不单独引入顶层 `config/` family。
- `src/parc_g1/motion_tracker/`：放 tracker 的用户入口与 mjlab task family。
- `src/parc_g1/motionscope/`：当前只实现 `phys_record.py`；后续扩展 `app.py/video.py/inspect.py`。
- `src/parc_g1/motion_generator/`、`motion_synthesis/`：先搭骨架，后续按阶段接通。

### 目标 Skeleton

```text
parc_g1/
├── docs/
│   └── plans/
│       └── parc_g1_implementation_plan.md
├── data/
│   └── configs/
│       ├── user_config.yaml
│       ├── parc_1_train_gen_default.yaml
│       ├── parc_2_synthesis_default.yaml
│       ├── parc_3_tracker_default.yaml
│       └── parc_4_phys_record_default.yaml
├── scripts/
│   ├── setup_iter.sh
│   ├── train_gen.sh
│   ├── synthesize.sh
│   ├── train_tracker.sh
│   ├── play_tracker.sh
│   ├── eval_tracker.sh
│   └── record_phys.sh
├── src/
│   └── parc_g1/
│       ├── motion/
│       │   ├── __init__.py
│       │   ├── io.py
│       │   └── kinematics.py
│       ├── robot/
│       │   ├── __init__.py
│       │   └── g1.py
│       ├── utils/
│       │   ├── __init__.py
│       │   └── path.py
│       ├── motion_tracker/
│       │   ├── __init__.py
│       │   ├── dataset_adapter.py
│       │   ├── train.py
│       │   ├── play.py
│       │   ├── evaluate.py
│       │   └── tasks/
│       │       └── parc_tracking/
│       ├── motionscope/
│       │   ├── __init__.py
│       │   └── phys_record.py
│       ├── motion_generator/
│       │   ├── __init__.py
│       │   └── train.py
│       ├── motion_synthesis/
│       │   ├── __init__.py
│       │   └── synthesize.py
│       └── __init__.py
├── tests/
├── pyproject.toml
└── README.md
```

### 规范数据接口

- 规范数据保持为 **PARC-style paired dataset**：
  - dataset manifest：`motions.yaml`
  - 每条 motion 文件包含 `motion_data + terrain_data + misc_data`
- `motion_tracker/dataset_adapter.py` 是唯一桥接层：
  - 输入：PARC 规范数据
  - 输出：tracker task 所需的 motion、terrain、hf mask、contacts、metadata 访问接口
- `motion_tracker/play.py` 与 `evaluate.py` 必须复用同一 adapter，避免训练、播放、评估读取逻辑分叉。

### Tracker 入口接口

- `motion_tracker/train.py`：项目内训练入口，内部调用 `mjlab` task/runner。
- `motion_tracker/play.py`：策略可视化入口，语义对齐官方 `mjlab play.py`，但额外支持 PARC 数据集语义。
- `motion_tracker/evaluate.py`：批量评估入口，输出 success rate 与 tracking metrics。
- `motion_tracker/tasks/parc_tracking/`：新的自定义 mjlab task family，不塞进官方 `tracking/`。

### Motionscope 入口接口

- `motionscope/phys_record.py`：当前阶段对应原 `parc_4_phys_record.py` 的 batch rollout/record 功能。
- 后续 `motionscope` 扩展只在此模块内进行，不新开 `motion_record/` 顶层模块。

## 实施里程碑

### 里程碑 0：仓库基础骨架与共享层

- 初始化 `parc_g1` 独立 repo，`pyproject.toml` 直接 pin `mjlab==1.3.0`。
- 在 `project.entry-points."mjlab.tasks"` 中注册 `parc_g1` 任务包。
- 建立 `motion/`、`robot/`、`motion_tracker/`、`motionscope/`、`motion_generator/`、`motion_synthesis/` 骨架。
- 建立 `data/configs/user_config.yaml` 与 `$DATA_DIR` 风格的路径解析层，保持与原 PARC 用法一致。
- 在 `robot/g1.py` 中统一封装官方 G1 资产入口；仓库内不复制 XML/STL/constants。

完成标准：

- `uv run` 能导入 `parc_g1`
- `mjlab` 能发现 `parc_g1` 自定义 task entry point
- 配置加载与路径替换单独 smoke test 通过

### 里程碑 1：Tracker MVP

- 实现 `motion_tracker/tasks/parc_tracking/`：
  - 新 env cfg factory
  - terrain-aware command / observation / reward / termination
  - G1 robot cfg 接入
- 实现 `dataset_adapter.py`：
  - 读取 PARC paired dataset
  - 提供 motion-terrain 绑定访问
  - 支持 motion id / name / start state / metadata 查询
- 实现 `train.py`：
  - 通过项目 task id 启动训练
  - 支持本地 dataset/config/checkpoint
- 实现 `play.py`：
  - 对齐官方 `mjlab` 的 `play` 逻辑
  - 支持 `trained/random/zero`
  - 支持 `motion_file` / `dataset_file` / `motion_id|motion_name`
  - 支持 viewer、视频、关闭 terminations、参考动作对比
- 实现 `evaluate.py`：
  - 批量跑 rollout
  - 输出 success rate、tracking error、末端误差等核心指标

完成标准：

- 可用已有 G1 paired 数据启动 tracker 训练
- 可加载 checkpoint 进行 play
- 可运行 evaluate 并产出结构化 metrics
- 不依赖 IsaacGym、本地 mjlab fork 或仓库内资产副本

### 里程碑 2：Motionscope 的 stage 4 能力

- 在 `motionscope/phys_record.py` 中实现 batch physical recording：
  - 加载 tracker checkpoint
  - 遍历 dataset motions
  - 并行 rollout
  - 仅保存成功轨迹
  - 产出可回灌的 PARC paired motion 数据
- 复用 tracker adapter 与 config，不复制一套读取逻辑。
- 为后续 GUI 预留稳定边界：
  - 数据加载层
  - 视频录制层
  - 未来 app 层

完成标准：

- `record_phys.sh` 可完成 stage 4 批处理
- 输出数据可被 `create_dataset` / 后续 pipeline 重新消费
- `motionscope/` 目录内职责不混乱：当前只有 batch record 能力，未来 GUI 扩展不需要推翻接口

### 里程碑 3：`motion_synthesis` 接通

- 迁移原 PARC 的 terrain/path/procgen 与 motion optimization 骨架。
- 将所有 humanoid hardcode 收敛到 `robot/` 与 `motion/` 的共享查询接口，不散落在 synthesis 内。
- 让 synthesis 生成的产物直接落为规范的 PARC paired 数据，而不是先落成 mjlab 独占格式。
- 实现 `synthesize.py` 与对应 shell/config。

完成标准：

- 给定 G1 MDM checkpoint 和 procgen config，可生成至少一批 paired motions
- 输出能直接喂给 tracker 与 phys_record

### 里程碑 4：`motion_generator` 接通

- 迁移 MDM、motion sampler、feature assembly 与训练入口。
- 将网络输入/输出维度、contacts、terrain 条件、normalization 改成 G1 版本。
- 明确 G1 关节顺序、contact bodies、body sampling 只通过共享层提供。
- 实现 `train.py` 与对应 shell/config。

完成标准：

- 可基于 G1 初始数据集训练 generator
- 产出的 checkpoint 可被 synthesis 直接消费

### 里程碑 5：闭环与 `parc_0`

- 实现 `parc_0` 的配置编排与 dataset 维护逻辑。
- 接通完整闭环：
  - `train_gen -> synthesize -> train_tracker -> phys_record -> setup_iter`
- 补全 `motionscope` 的后续能力时，优先做“inspect/compare/video”，最后再做完整 GUI 编辑能力。

完成标准：

- 可以跑完一轮最小闭环
- 每个阶段输入输出目录、命名规则、默认配置都稳定
- 数据不需要人工搬运或手改中间格式

## 测试与验收

### 基础验收

- `parc_g1` 包可导入，自定义 mjlab task 可注册并列出。
- 所有默认配置都能被解析，`$DATA_DIR` 替换正常。
- `robot/g1.py` 能解析到官方 G1 资产，不依赖本地副本。

### Tracker MVP 测试

- 小数据集 smoke test：1-4 条 paired motions 能被 `dataset_adapter` 正确读取。
- 训练 smoke test：极小 `num_envs`、短步数下能完成初始化与若干 rollout。
- `play.py` 测试：
  - `zero/random/trained` 三种 agent 都可启动
  - 指定 `motion_file`、`dataset_file + motion_id` 都可播放
  - `viewer=auto/native/viser` 分支可进入
- `evaluate.py` 测试：
  - 能输出 JSON metrics
  - 没有 motion artifact / checkpoint 时给出明确报错

### Stage 4 测试

- `motionscope/phys_record.py` 在小数据集上能保存成功录制结果。
- 录制结果重新生成 dataset manifest 后，可再次被 tracker 消费。
- 失败 motion 不写入；部分成功的 late-start 逻辑行为与设计一致。

### 后续阶段测试

- synthesis 生成的 paired 数据可被 tracker 直接训练。
- generator 训练出的 checkpoint 可被 synthesis 直接加载。
- 闭环最小跑通一轮，无手工格式转换。

## 默认假设

- v1 只支持 **G1**，不做 humanoid + G1 双支持。
- 官方 `mjlab==1.3.0` 是唯一运行时依赖来源；本地 `mjlab` 仓库只作参考。
- 规范数据格式保持 PARC 原生 paired 格式，不将 mjlab 格式提升为仓库主格式。
- 顶层模块使用 `motion/`，不用 `anim/`、也不用 `motion_process/`。
- 顶层只保留 `motionscope/`，stage 4 先落在其中的 `phys_record.py`。
- 第一阶段的“完成”定义就是 Tracker MVP，而不是一开始就要求 generator/synthesis 可运行。

# RoboWorld · WorldNav

[English](README.md) | **简体中文** | [**在线视频与轨迹展示台（中文 / EN）**](https://fanwu-long.github.io/roboworld-worldnav/)

面向 **NeurIPS 2026 RoboPAD · RoboWorld Track #1 (WorldNav)** 具身导航挑战赛的 SE(2) 机体坐标系控制策略、场景分组首帧视觉路程回归与 Spec Gate 实验评测工程。

**这个项目做什么？**  
输入机器人第一视角首帧图像与自然语言导航指令，在 **15,306 条验证轨迹**（`10,806` 条 `val_seen` + `4,500` 条 `val_unseen`）上预测机体坐标系 `[dx, dy, dyaw]` 动作序列，直接针对官方乘性综合指标（完整路径保真度 `FRF` × 航向转向保真度 `HTF` × 终局精度）做无泄漏建模与消融验证。

![CodaBench Score](https://img.shields.io/badge/CodaBench-45.220_(unseen_59.48)-2ea043)
![Episodes](https://img.shields.io/badge/val_episodes-15%2C306-1f6feb)
![Tests](https://img.shields.io/badge/tests-17%20passing%20(Py%203.10%20%26%203.14)-2ea043)
![Spec Gate](https://img.shields.io/badge/spec--gate-5%2F5%20verified-6e7681)

![真实未见场景 SE(2) 轨迹推演动态对比](docs/assets/worldnav_trajectory_demo.gif)

---

## 实测 CodaBench 提分曲线与诚实证伪记录

从 `B2 (3.493)` 一路迭代至 **`B15 (#1008016, 45.220)`**（`val_unseen = 59.475`，成功率 `SR = 0.472`），同时在本地严格按 `scene_id` 分组留出（`GroupKFold`）证伪并拦截了 6 类无效或负收益方案（整条弯 BC 模仿、RL 探索、CNN 过拟合、P90 强行加长等）。

![RoboWorld WorldNav 提分进展与证伪日志](docs/assets/worldnav_progression.png)

| 迭代 | CodaBench 编号 | 核心单变量改动 | 综合分 | `val_seen` | `val_unseen` | 结论 |
|---|---|---|---:|---:|---:|---|
| `B2` | `#1007109` | 官方示例基线 | `3.493` | — | — | 基线 |
| `B3b` | `#1007295` | 修正机体坐标系 SE(2) 16 步前行（`3.2m`） | `28.023` | — | — | 通过 |
| `B5` | `#1007381` | 关键词触发转向（`+0.064`） | `28.087` | — | — | 通过 |
| `B7` | `#1007444` | 显式祈使转向正则过滤描述性干扰（`+0.899`） | `28.986` | `27.994` | `29.979` | 通过 |
| `B8` | `#1007472` | 转向动作前置（`theta=0.3 rad`） | `29.378` | `27.948` | `30.809` | 通过 |
| `B12` | `#1007734` | **分集路程中位数对齐（seen 12 步 / unseen 43 步）** | **`44.554`**（`+15.18`） | `30.965` | `58.143`（`SR 0.489`） | 通过 |
| **`B15`** | **`#1008016`** | **643 维首帧灰度+梯度 `GroupKFold(scene)` 路程回归** | **`45.220`**（`+0.67`） | **`30.965`** | **`59.475`**（`SR 0.472`） | **现行锚点** |

---

## 核心工程发现

1. **为什么乘性指标 `FRF × (1+HTF)/2` 下盲目 BC / RL 会暴跌？** 模仿整条弯（BC）虽然能压低局部终点误差，但一次错误拐弯会直接击穿整条 Fréchet 路径保真度，导致综合分从 `37` 暴跌至 `18`；RL 探索本地留出 `35.37 < 35.68` 同样被拦截。
2. **机体坐标系 vs. 世界坐标系严谨隔离**：严格区分 `traj_data.pkl` 中的世界坐标位移与控制器输出的局部机体动作 `[dx, dy, dyaw]`（[`worldnav/kinematics.py`](worldnav/kinematics.py)）。
3. **首帧视觉完胜纯文本长度预测（`r = 0.30` vs. `r = 0.00`）**：4,500 条 `val_unseen` 数据上，指令词数与 TF-IDF 邻域路程相关性为 `0.00`（本地留出 `-0.01 ± 0.51`），而首帧 643 维灰度+梯度特征配合 `GroupKFold(scene_id)` HGBR 达到 `r = 0.30`（优于 CNN 的 `0.14`），本地留出 `+1.26 ± 0.48` 并在 CodaBench 兑现 `+0.666`。

---

## 系统架构与证伪闭环（`v2.0`）

![RoboWorld WorldNav 系统架构图](docs/assets/architecture_worldnav.png)

```mermaid
flowchart LR
    IN["第一视角首帧图像<br/>+ 自然语言导航指令"] --> PARSE["显式祈使转向解析器<br/>按首次出现位置判别（过滤描述性从句）"]
    IN --> VIS["643 维首帧空间特征<br/>32×16 灰度 + 16×8 Sobel 梯度 + 统计量"]
    VIS --> REG["VisionLengthRegressor (B15)<br/>GroupKFold(scene_id) HGBR · r=0.30"]
    PARSE --> CTRL["WorldNavPolicy SE(2) 控制器<br/>前置偏航 + 分域步长自适应"]
    REG --> CTRL
    CTRL --> KIN["SE(2) 正逆运动学闭环<br/>integrate_body_actions ↔ world_to_body_actions"]
    KIN --> EVAL["乘性安全评测器<br/>FRF × (1+HTF)/2 × 终点指标 (SR/ATE/RPE)"]
    EVAL --> GATE{"Spec Gate 门禁<br/>场景留出收益 > 噪声底?"}
    GATE -- "通过 (B3b→B15)" --> OUT["生产级导航策略<br/>CodaBench 45.220 / Unseen 59.475"]
    GATE -- "拦截 (BC/RL/CNN/p90)" --> LOG["归档负向账本<br/>零盲目上线/零浪费提交"]
```

---

## 工程与具身机器人落地价值

- **坐标系安全契约**：通过 `integrate_body_actions` 与 `world_to_body_actions` 双向精确逆解闭环，消除 SLAM 世界轨迹与底盘机体控制指令混用的隐蔽灾难。
- **高风险乘性安全指标下的策略治理**：量化揭示为何端到端 BC/RL 在全轨迹 Fréchet + 航向保真安全约束下易崩塌，建立严格按 `scene_id` 分组留出的无泄漏上线门禁。
- **纯 CPU 毫秒级边缘部署**：`VisionLengthRegressor` 支持 `fit/save/load/predict` 完整闭环，无 GPU 依赖即可作为室内移动机器人走廊深度/步长先验控制器运行。

---

## 快速安装与验证

```bash
pip install -e .
python scripts/run_ci.py                    # 17 项单测 + 5/5 Spec Gate + 链接核验
worldnav benchmark --episodes 48            # 一键复现 B3b -> B8 -> B12 -> B15 离线消融对比
worldnav predict --instruction "Turn left and walk straight." --split val_unseen
worldnav check-specs                        # 校验 5/5 Spec Gate 实验账本
```

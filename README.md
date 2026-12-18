# RoboWorld · WorldNav

**English** | [简体中文](README_zh.md) | [**Interactive Video Showcase (中文 / EN)**](https://fanwu-long.github.io/roboworld-worldnav/)

SE(2) body-frame navigation policies, scene-grouped first-frame vision-length regression, and spec-gated evaluation built for **NeurIPS 2026 RoboPAD · RoboWorld Track #1 (WorldNav)**.

Given a robot's first-person camera frame and natural-language navigation goal across **15,306 evaluation episodes** (`10,806` `val_seen` + `4,500` `val_unseen`), `roboworld-worldnav` predicts body-frame `[dx, dy, dyaw]` action trajectories while optimizing the multiplicative Full Route Fidelity (`FRF`) × Heading & Turn Fidelity (`HTF`) composite metric.

![CodaBench Score](https://img.shields.io/badge/CodaBench-45.220_(unseen_59.48)-2ea043)
![Episodes](https://img.shields.io/badge/val_episodes-15%2C306-1f6feb)
![Spec Gate](https://img.shields.io/badge/spec--gate-5%2F5%20verified-6e7681)

![Real Unseen Episode SE(2) Trajectory Rollout Comparison](docs/assets/worldnav_trajectory_demo.gif)

---

## Verified CodaBench Progression & Honest Falsification Log

Every submission (`B2 → B15`) was evaluated on official CodaBench Phase 1, and every rejected hypothesis (`BC`, `RL`, `CNN`, `p90`, `theta=0.5`) was falsified on strict scene-grouped holdout before spending a submission slot.

![RoboWorld WorldNav Progression and Falsification Log](docs/assets/worldnav_progression.png)

| Iteration | Submission | Change | Composite | `val_seen` | `val_unseen` | Status |
|---|---|---|---:|---:|---:|---|
| `B2` | `#1007109` | Official example stub | `3.493` | — | — | Baseline |
| `B3b` | `#1007295` | Valid body-frame 16-step forward rollout (`3.2m`) | `28.023` | — | — | Accepted |
| `B5` | `#1007381` | Naive keyword yaw (`+0.064`) | `28.087` | — | — | Accepted |
| `B7` | `#1007444` | Explicit imperative turn regex (`+0.899`) | `28.986` | `27.994` | `29.979` | Accepted |
| `B8` | `#1007472` | Front-loaded yaw (`theta=0.3 rad`) | `29.378` | `27.948` | `30.809` | Accepted |
| `B12` | `#1007734` | **Split-matched horizon (`12` seen / `43` unseen)** | **`44.554`** (`+15.18`) | `30.965` | `58.143` (`SR 0.489`) | Accepted |
| **`B15`** | **`#1008016`** | **643-D First-Frame Vision-Length `GroupKFold(scene)` HGBR** | **`45.220`** (`+0.67`) | **`30.965`** | **`59.475`** (`SR 0.472`) | **Accepted Anchor** |

---

## Key Engineering Insights

1. **Why Multiplicative `FRF × (1+HTF)/2` Breaks Naive Imitation & RL:** Whole-curve Behavior Cloning (`BC`) and unconstrained RL reduced endpoint error on some episodes, yet crashed composite score (`37 → 18` for BC; `35.37 < 35.68` for RL) because a single hallucinated curve destroys Fréchet route fidelity across the entire rollout.
2. **Coordinate-Frame Discipline:** Verified that `traj_data.pkl` position deltas live in world coordinates while actions must be expressed in the robot's rotating body frame (`integrate_body_actions` in [`worldnav/kinematics.py`](worldnav/kinematics.py)).
3. **Vision Outperforms Text for Corridor Depth (`r = 0.30` vs `r = 0.00`):** Across 4,500 `val_unseen` episodes, instruction word count and TF-IDF neighbor length had `0.00` correlation (`-0.01 ± 0.51` holdout delta), whereas a leak-free scene-grouped `HistGradientBoostingRegressor` on 643-D first-frame grayscale + Sobel gradient features reached `r = 0.30` OOF (`+1.26 ± 0.48` local holdout → `+0.666` verified CodaBench gain in `B15`, outperforming a CNN regressor at `r = 0.14`).

---

## System Architecture

![RoboWorld WorldNav System Architecture](docs/assets/architecture_worldnav.png)

---

## Quickstart & Verification

```bash
pip install -e .
python -m unittest discover -s tests -v     # offline kinematics, policy & CV tests
worldnav check-specs                        # 5/5 Spec Gate experiment ledgers
worldnav demo                               # SE(2) body-frame rollout sanity check
```

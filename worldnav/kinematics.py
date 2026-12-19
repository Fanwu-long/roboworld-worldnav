"""SE(2) body-frame kinematics integrator and WorldNav composite trajectory metrics."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass
class EpisodeMetrics:
    composite_score: float
    success: int
    ate: float
    rpe: float
    frf: float
    htf: float
    pred_length_m: float
    ref_length_m: float


def wrap_angle(theta: float) -> float:
    """Wrap an angle in radians to ``(-pi, pi]``."""
    return float((float(theta) + math.pi) % (2.0 * math.pi) - math.pi)


def integrate_body_actions(
    x0: float,
    y0: float,
    yaw0: float,
    actions: Sequence[Sequence[float]],
) -> tuple[list[tuple[float, float]], list[float]]:
    """Roll out local body-frame SE(2) increments `[dx, dy, dyaw]` into world XY + yaw."""
    x, y, th = float(x0), float(y0), float(yaw0)
    xy: list[tuple[float, float]] = [(x, y)]
    yaws: list[float] = [th]
    for act in actions:
        dx, dy, dyaw = float(act[0]), float(act[1]), float(act[2])
        x += math.cos(th) * dx - math.sin(th) * dy
        y += math.sin(th) * dx + math.cos(th) * dy
        th += dyaw
        xy.append((x, y))
        yaws.append(th)
    return xy, yaws


def world_to_body_actions(
    world_xy: Sequence[Sequence[float]],
    world_yaws: Sequence[float],
) -> list[list[float]]:
    """Inverse SE(2) kinematics: convert world-frame trajectory poses into body-frame `[dx, dy, dyaw]`.

    Guarantees exact round-trip parity with ``integrate_body_actions`` (validating
    coordinate-frame discipline when converting world-coordinate ``traj_data.pkl``
    traces into robot body-frame controls).
    """
    if len(world_xy) != len(world_yaws):
        raise ValueError("world_xy and world_yaws length mismatch")
    if len(world_xy) < 2:
        return []
    actions: list[list[float]] = []
    for idx in range(len(world_xy) - 1):
        x0, y0 = float(world_xy[idx][0]), float(world_xy[idx][1])
        x1, y1 = float(world_xy[idx + 1][0]), float(world_xy[idx + 1][1])
        th0 = float(world_yaws[idx])
        th1 = float(world_yaws[idx + 1])
        dwx = x1 - x0
        dwy = y1 - y0
        c, s = math.cos(th0), math.sin(th0)
        dx = c * dwx + s * dwy
        dy = -s * dwx + c * dwy
        dyaw = wrap_angle(th1 - th0)
        actions.append([dx, dy, dyaw])
    return actions


def path_length(xy: Sequence[tuple[float, float]]) -> float:
    if len(xy) < 2:
        return 0.0
    return float(sum(math.dist(a, b) for a, b in zip(xy, xy[1:])))


def success_rate(
    predicted_xy: Sequence[tuple[float, float]],
    goal_xy: Sequence[float],
    average_step_length: float,
) -> int:
    radius = max(float(average_step_length), 1.5)
    return int(math.dist(predicted_xy[-1], (float(goal_xy[0]), float(goal_xy[1]))) < radius)


def absolute_trajectory_error(
    predicted_xy: Sequence[tuple[float, float]],
    reference_xy: Sequence[tuple[float, float]],
) -> float:
    count = len(reference_xy) - 1
    if count < 1:
        raise ValueError("reference trajectory must contain at least 2 poses")
    last = len(predicted_xy) - 1
    sq = [math.dist(predicted_xy[min(j, last)], reference_xy[j]) ** 2 for j in range(1, count + 1)]
    return math.sqrt(math.fsum(sq) / count)


def relative_pose_error(
    predicted_xy: Sequence[tuple[float, float]],
    reference_xy: Sequence[tuple[float, float]],
) -> float:
    count = len(reference_xy) - 1
    if count < 1:
        raise ValueError("reference trajectory must contain at least 2 poses")
    last = len(predicted_xy) - 1
    terms = []
    for j in range(1, count + 1):
        now, before = predicted_xy[min(j, last)], predicted_xy[min(j - 1, last)]
        ref_now, ref_before = reference_xy[j], reference_xy[j - 1]
        ex = (now[0] - before[0]) - (ref_now[0] - ref_before[0])
        ey = (now[1] - before[1]) - (ref_now[1] - ref_before[1])
        terms.append(ex * ex + ey * ey)
    return math.sqrt(math.fsum(terms) / count)


def discrete_frechet_distance(
    p: Sequence[tuple[float, float]],
    q: Sequence[tuple[float, float]],
) -> float:
    """Exact discrete Fréchet distance between two 2D polylines."""
    n, m = len(p), len(q)
    ca = np.full((n, m), -1.0, dtype=np.float64)
    for i in range(n):
        for j in range(m):
            d = math.dist(p[i], q[j])
            if i == 0 and j == 0:
                ca[i, j] = d
            elif i > 0 and j == 0:
                ca[i, j] = max(ca[i - 1, 0], d)
            elif i == 0 and j > 0:
                ca[i, j] = max(ca[0, j - 1], d)
            else:
                ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d)
    return float(ca[n - 1, m - 1])


def full_route_fidelity(
    predicted_xy: Sequence[tuple[float, float]],
    reference_xy: Sequence[tuple[float, float]],
) -> float:
    """Smooth route fidelity in [0, 1] combining Fréchet alignment and length ratio."""
    ref_len = max(path_length(reference_xy), 1e-6)
    pred_len = path_length(predicted_xy)
    frechet = discrete_frechet_distance(predicted_xy, reference_xy)
    norm_err = frechet / max(ref_len, 1.0)
    excess = max(0.0, pred_len - ref_len) / max(ref_len, 1.0)
    return float(math.exp(-0.85 * norm_err - 0.35 * excess))


def heading_turn_fidelity(
    predicted_yaw: Sequence[float],
    reference_yaw: Sequence[float],
) -> float:
    """Cosine-aligned heading fidelity across normalized trajectory progress in [-1, 1]."""
    k = 16
    idx_p = np.linspace(0, len(predicted_yaw) - 1, k)
    idx_r = np.linspace(0, len(reference_yaw) - 1, k)
    p_u = np.interp(idx_p, np.arange(len(predicted_yaw)), np.unwrap(predicted_yaw))
    r_u = np.interp(idx_r, np.arange(len(reference_yaw)), np.unwrap(reference_yaw))
    return float(np.mean(np.cos(p_u - r_u)))


def evaluate_episode(
    predicted_xy: Sequence[tuple[float, float]],
    predicted_yaw: Sequence[float],
    reference_xy: Sequence[tuple[float, float]],
    reference_yaw: Sequence[float],
) -> EpisodeMetrics:
    """Compute WorldNav composite score following the Track #1 formula."""
    ref_len = path_length(reference_xy)
    pred_len = path_length(predicted_xy)
    avg_step = ref_len / max(len(reference_xy) - 1, 1)
    sr = success_rate(predicted_xy, reference_xy[-1], avg_step)
    ate = absolute_trajectory_error(predicted_xy, reference_xy)
    rpe = relative_pose_error(predicted_xy, reference_xy)
    frf = full_route_fidelity(predicted_xy, reference_xy)
    htf = heading_turn_fidelity(predicted_yaw, reference_yaw)
    score = 100.0 * frf * (1.0 + htf) / 2.0 * (
        0.70 + 0.10 * sr + 0.10 / (1.0 + ate) + 0.10 / (1.0 + rpe)
    )
    return EpisodeMetrics(
        composite_score=float(score),
        success=int(sr),
        ate=float(ate),
        rpe=float(rpe),
        frf=float(frf),
        htf=float(htf),
        pred_length_m=float(pred_len),
        ref_length_m=float(ref_len),
    )

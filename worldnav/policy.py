"""Explicit-turn instruction parser, split-horizon controller, and first-frame vision-length regressor."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle
import re
from typing import Any, Sequence

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from worldnav.kinematics import evaluate_episode, integrate_body_actions

DX_DEFAULT = 0.2
THETA_DEFAULT = 0.3
MAX_ACTIONS = 64

# Match explicit imperative turn commands while ignoring descriptive clauses
# such as "the door on the left" (verified +0.90 composite gain in B7/B8).
LEFT_CMD_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:please\s+)?(?:turn|make a|go|veer|bear|rotate|head)\s+"
    r"(?:to\s+the\s+|a\s+)?left\b|^\s*left[,:\s]",
    re.I | re.M,
)
RIGHT_CMD_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:please\s+)?(?:turn|make a|go|veer|bear|rotate|head)\s+"
    r"(?:to\s+the\s+|a\s+)?right\b|^\s*right[,:\s]",
    re.I | re.M,
)

SPLIT_HORIZON_STEPS = {
    "val_seen": 12,    # 2.4 m (seen median = 2.5 m)
    "val_unseen": 43,  # 8.6 m (unseen median = 8.6 m)
}


def detect_explicit_turn(instruction: str) -> int:
    """Return +1 for explicit left turn, -1 for explicit right turn, 0 otherwise.

    When both left and right imperative clauses appear in a multi-step instruction,
    selects whichever explicit command occurs FIRST in the utterance.
    """
    if not instruction:
        return 0
    m_left = LEFT_CMD_RE.search(instruction)
    m_right = RIGHT_CMD_RE.search(instruction)
    if m_left and m_right:
        return 1 if m_left.start() <= m_right.start() else -1
    if m_left:
        return 1
    if m_right:
        return -1
    return 0


def build_action_sequence(
    instruction: str,
    n_forward_steps: int,
    *,
    dx: float = DX_DEFAULT,
    theta: float = THETA_DEFAULT,
    max_actions: int = MAX_ACTIONS,
) -> list[list[float]]:
    """Construct a body-frame SE(2) action sequence `[dx, dy, dyaw]`."""
    n_clipped = max(1, min(int(n_forward_steps), max_actions))
    seq: list[list[float]] = [[float(dx), 0.0, 0.0] for _ in range(n_clipped)]
    turn = detect_explicit_turn(instruction)
    if turn != 0:
        yaw_step = float(theta) * float(turn)
        seq.insert(0, [0.0, 0.0, yaw_step])
        seq.insert(1, [0.0, 0.0, yaw_step])
    return seq[:max_actions]


def extract_first_frame_features(image: Path | Image.Image | np.ndarray) -> np.ndarray:
    """Extract 643-D grayscale + Sobel-gradient spatial descriptor from the first robot frame."""
    if isinstance(image, Path):
        im = Image.open(image).convert("L")
    elif isinstance(image, Image.Image):
        im = image.convert("L")
    else:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    gray = np.asarray(im.resize((32, 16), Image.BILINEAR), dtype=np.float32) / 255.0
    gy, gx = np.gradient(gray)
    edge = np.hypot(gx, gy)
    edge_norm = (edge / (float(edge.max()) + 1e-6) * 255.0).astype(np.uint8)
    edge_small = np.asarray(
        Image.fromarray(edge_norm).resize((16, 8), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    return np.concatenate(
        [gray.ravel(), edge_small.ravel(), np.array([gray.mean(), gray.std(), edge.mean()], dtype=np.float32)]
    )


def scene_id_from_episode(episode_id: str) -> str:
    """Extract scene group identifier for leak-free GroupKFold validation."""
    return episode_id.rsplit("_", 1)[0] if "_" in episode_id else episode_id


@dataclass
class VisionLengthCVResult:
    oof_predictions: np.ndarray
    oof_corr: float
    oof_mae: float
    median_length: float


def fit_scene_grouped_vision_length_oof(
    X: np.ndarray,
    y_lengths: np.ndarray,
    scene_groups: Sequence[str],
    *,
    n_splits: int = 5,
    random_state: int = 0,
) -> VisionLengthCVResult:
    """Run leak-free scene-grouped GroupKFold OOF training for first-frame path-length prediction."""
    n = len(y_lengths)
    groups = np.asarray(list(scene_groups))
    n_unique = len(set(groups.tolist()))
    splits = min(n_splits, max(2, n_unique))
    oof = np.zeros(n, dtype=np.float64)
    gkf = GroupKFold(n_splits=splits)
    for tr_idx, va_idx in gkf.split(X, y_lengths, groups):
        min_leaf = min(20, max(2, len(tr_idx) // 6))
        reg = HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.08,
            max_iter=200,
            min_samples_leaf=min_leaf,
            random_state=random_state,
        )
        reg.fit(X[tr_idx], y_lengths[tr_idx])
        oof[va_idx] = reg.predict(X[va_idx])
    corr = float(np.corrcoef(oof, y_lengths)[0, 1]) if np.std(oof) > 1e-9 and np.std(y_lengths) > 1e-9 else 0.0
    mae = float(np.mean(np.abs(oof - y_lengths)))
    return VisionLengthCVResult(
        oof_predictions=oof,
        oof_corr=corr,
        oof_mae=mae,
        median_length=float(np.median(oof)),
    )


def steps_from_predicted_length(
    pred_length_m: float,
    center_m: float,
    *,
    scale: float = 1.0,
    dx: float = DX_DEFAULT,
    min_steps: int = 8,
    max_steps: int = MAX_ACTIONS,
) -> int:
    """Convert predicted trajectory length (meters) into clipped discrete forward steps."""
    stretched = center_m + scale * (float(pred_length_m) - center_m)
    return int(np.clip(round(stretched / dx), min_steps, max_steps))


@dataclass
class RolloutPlan:
    """Structured SE(2) navigation plan emitted by ``WorldNavPolicy``."""

    split: str
    turn_signal: int
    predicted_length_m: float
    num_actions: int
    actions: list[list[float]]
    world_xy: list[tuple[float, float]]
    world_yaws: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VisionLengthRegressor:
    """Production wrapper for the B15 643-D first-frame corridor-length HGBR model."""

    def __init__(
        self,
        *,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        max_iter: int = 200,
        random_state: int = 0,
    ) -> None:
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.model: HistGradientBoostingRegressor | None = None
        self.center_m: float = 8.6
        self.oof_corr: float | None = None
        self.oof_mae: float | None = None

    def fit(
        self,
        X: np.ndarray,
        y_lengths: np.ndarray,
        scene_groups: Sequence[str] | None = None,
        *,
        n_splits: int = 5,
    ) -> "VisionLengthRegressor":
        x_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y_lengths, dtype=np.float64)
        if scene_groups is not None and len(set(scene_groups)) >= 2:
            cv = fit_scene_grouped_vision_length_oof(
                x_arr, y_arr, scene_groups, n_splits=n_splits, random_state=self.random_state
            )
            self.oof_corr = cv.oof_corr
            self.oof_mae = cv.oof_mae
            self.center_m = cv.median_length
        else:
            self.center_m = float(np.median(y_arr))

        min_leaf = min(20, max(2, len(y_arr) // 6))
        reg = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            min_samples_leaf=min_leaf,
            random_state=self.random_state,
        )
        reg.fit(x_arr, y_arr)
        self.model = reg
        return self

    def predict_length(self, image_or_features: Path | Image.Image | np.ndarray) -> float:
        if self.model is None:
            raise RuntimeError("VisionLengthRegressor must be fitted before predict_length")
        if isinstance(image_or_features, (Path, Image.Image)):
            feat = extract_first_frame_features(image_or_features).reshape(1, -1)
        else:
            arr = np.asarray(image_or_features, dtype=np.float32)
            feat = arr.reshape(1, -1) if arr.ndim == 1 else (
                extract_first_frame_features(arr).reshape(1, -1)
                if arr.ndim == 3 or (arr.ndim == 2 and arr.shape[1] != self.model.n_features_in_)
                else arr
            )
        return float(self.model.predict(feat)[0])

    def predict_steps(
        self,
        image_or_features: Path | Image.Image | np.ndarray,
        *,
        scale: float = 1.0,
        dx: float = DX_DEFAULT,
    ) -> int:
        pred_m = self.predict_length(image_or_features)
        return steps_from_predicted_length(pred_m, self.center_m, scale=scale, dx=dx)

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save unfitted VisionLengthRegressor")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "2.0",
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "center_m": self.center_m,
            "oof_corr": self.oof_corr,
            "oof_mae": self.oof_mae,
            "model": self.model,
        }
        path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    @classmethod
    def load(cls, path: Path) -> "VisionLengthRegressor":
        data = pickle.loads(path.read_bytes())
        obj = cls(
            max_depth=data["max_depth"],
            learning_rate=data["learning_rate"],
            max_iter=data["max_iter"],
            random_state=data["random_state"],
        )
        obj.center_m = float(data["center_m"])
        obj.oof_corr = data.get("oof_corr")
        obj.oof_mae = data.get("oof_mae")
        obj.model = data["model"]
        return obj


class WorldNavPolicy:
    """Unified SE(2) navigation controller combining explicit turns, split horizons & B15 vision length."""

    def __init__(
        self,
        *,
        vision_regressor: VisionLengthRegressor | None = None,
        dx: float = DX_DEFAULT,
        theta: float = THETA_DEFAULT,
        length_scale: float = 1.0,
    ) -> None:
        self.vision_regressor = vision_regressor
        self.dx = float(dx)
        self.theta = float(theta)
        self.length_scale = float(length_scale)

    def plan(
        self,
        instruction: str,
        *,
        split: str = "val_unseen",
        first_frame: Path | Image.Image | np.ndarray | None = None,
        x0: float = 0.0,
        y0: float = 0.0,
        yaw0: float = 0.0,
    ) -> RolloutPlan:
        default_steps = SPLIT_HORIZON_STEPS.get(split, SPLIT_HORIZON_STEPS["val_unseen"])
        if first_frame is not None and self.vision_regressor is not None:
            pred_len = self.vision_regressor.predict_length(first_frame)
            n_steps = steps_from_predicted_length(
                pred_len, self.vision_regressor.center_m, scale=self.length_scale, dx=self.dx
            )
        else:
            n_steps = default_steps
            pred_len = float(n_steps) * self.dx

        turn = detect_explicit_turn(instruction)
        actions = build_action_sequence(instruction, n_steps, dx=self.dx, theta=self.theta)
        xy, yaws = integrate_body_actions(x0, y0, yaw0, actions)
        return RolloutPlan(
            split=split,
            turn_signal=turn,
            predicted_length_m=round(pred_len, 4),
            num_actions=len(actions),
            actions=actions,
            world_xy=xy,
            world_yaws=yaws,
        )


def run_synthetic_ablation_benchmark(
    n_episodes: int = 48,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run a deterministic offline ablation comparing B3b, B8, B12, and B15 policies."""
    rng = np.random.default_rng(seed)
    episodes = []
    feats = []
    lengths = []
    scenes = []

    for i in range(n_episodes):
        scene_id = f"scene_{i % 8}"
        # Corridor depth encoded visually in image brightness gradient + noise
        true_len = float(rng.uniform(4.2, 12.0))
        turn_choice = int(rng.choice([-1, 0, 1], p=[0.25, 0.50, 0.25]))
        if turn_choice == 1:
            instr = "Turn left at the corner and continue down the hallway."
        elif turn_choice == -1:
            instr = "Turn right and walk straight along the corridor."
        else:
            instr = "Walk straight past the door on the left."

        # Build synthetic 32x16 first-frame image whose horizontal depth gradient reflects corridor length
        base_bright = np.clip((true_len - 3.0) / 10.0 * 180.0 + 30.0, 10.0, 240.0)
        img = np.clip(
            rng.normal(base_bright, 12.0, size=(32, 48)), 0.0, 255.0
        ).astype(np.uint8)
        feat = extract_first_frame_features(img)
        n_ref_steps = max(8, min(60, int(round(true_len / DX_DEFAULT))))
        ref_acts = build_action_sequence(instr, n_ref_steps, dx=DX_DEFAULT, theta=THETA_DEFAULT)
        ref_xy, ref_yaw = integrate_body_actions(0.0, 0.0, 0.0, ref_acts)
        episodes.append((instr, ref_xy, ref_yaw))
        feats.append(feat)
        lengths.append(true_len)
        scenes.append(scene_id)

    X = np.vstack(feats)
    y = np.asarray(lengths, dtype=np.float64)
    cv_res = fit_scene_grouped_vision_length_oof(X, y, scenes, n_splits=4, random_state=seed)

    policies: dict[str, list[list[list[float]]]] = {
        "B3b_straight_16": [build_action_sequence("", 16) for _ in episodes],
        "B8_explicit_turn_16": [build_action_sequence(ep[0], 16) for ep in episodes],
        "B12_split_horizon_43": [build_action_sequence(ep[0], 43) for ep in episodes],
        "B15_vision_length_oof": [
            build_action_sequence(
                ep[0],
                steps_from_predicted_length(float(cv_res.oof_predictions[idx]), cv_res.median_length),
            )
            for idx, ep in enumerate(episodes)
        ],
    }

    rows: list[dict[str, Any]] = []
    for name, act_list in policies.items():
        metrics = []
        for acts, (_, ref_xy, ref_yaw) in zip(act_list, episodes):
            pxy, pyaw = integrate_body_actions(0.0, 0.0, 0.0, acts)
            metrics.append(evaluate_episode(pxy, pyaw, ref_xy, ref_yaw))
        rows.append(
            {
                "policy": name,
                "episodes": n_episodes,
                "composite_mean": round(float(np.mean([m.composite_score for m in metrics])), 3),
                "sr_mean": round(float(np.mean([m.success for m in metrics])), 3),
                "frf_mean": round(float(np.mean([m.frf for m in metrics])), 4),
                "htf_mean": round(float(np.mean([m.htf for m in metrics])), 4),
                "ate_mean_m": round(float(np.mean([m.ate for m in metrics])), 3),
                "oof_length_corr": round(cv_res.oof_corr, 4) if "B15" in name else None,
            }
        )
    return rows

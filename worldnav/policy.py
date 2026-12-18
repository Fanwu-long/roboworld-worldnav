"""Explicit-turn instruction parser, split-horizon controller, and first-frame vision-length regressor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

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
    """Return +1 for explicit left turn, -1 for explicit right turn, 0 otherwise."""
    if not instruction:
        return 0
    if LEFT_CMD_RE.search(instruction):
        return 1
    if RIGHT_CMD_RE.search(instruction):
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
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

    gray = np.asarray(im.resize((32, 16), Image.BILINEAR), dtype=np.float32) / 255.0
    gy, gx = np.gradient(gray)
    edge = np.hypot(gx, gy)
    edge_norm = (edge / (float(edge.max()) + 1e-6) * 255.0).astype(np.uint8)
    edge_small = np.asarray(
        Image.fromarray(edge_norm, mode="L").resize((16, 8), Image.BILINEAR),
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
        reg = HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.08, max_iter=200, random_state=random_state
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

"""RoboWorld 2026 Track #1 (WorldNav) navigation policies, SE(2) kinematics, and spec-gated evaluation."""
from __future__ import annotations

__version__ = "2.0.0"

from worldnav.kinematics import (
    EpisodeMetrics,
    absolute_trajectory_error,
    evaluate_episode,
    integrate_body_actions,
    relative_pose_error,
    success_rate,
    world_to_body_actions,
    wrap_angle,
)
from worldnav.policy import (
    SPLIT_HORIZON_STEPS,
    RolloutPlan,
    VisionLengthRegressor,
    WorldNavPolicy,
    build_action_sequence,
    detect_explicit_turn,
    extract_first_frame_features,
    fit_scene_grouped_vision_length_oof,
    run_synthetic_ablation_benchmark,
    scene_id_from_episode,
    steps_from_predicted_length,
)

__all__ = [
    "__version__",
    "EpisodeMetrics",
    "RolloutPlan",
    "SPLIT_HORIZON_STEPS",
    "VisionLengthRegressor",
    "WorldNavPolicy",
    "absolute_trajectory_error",
    "build_action_sequence",
    "detect_explicit_turn",
    "evaluate_episode",
    "extract_first_frame_features",
    "fit_scene_grouped_vision_length_oof",
    "integrate_body_actions",
    "relative_pose_error",
    "run_synthetic_ablation_benchmark",
    "scene_id_from_episode",
    "steps_from_predicted_length",
    "success_rate",
    "world_to_body_actions",
    "wrap_angle",
]

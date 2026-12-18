"""Offline unit and contract tests for RoboWorld WorldNav."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from worldnav.cli import main as cli_main
from worldnav.kinematics import (
    absolute_trajectory_error,
    evaluate_episode,
    integrate_body_actions,
    relative_pose_error,
    success_rate,
)
from worldnav.policy import (
    SPLIT_HORIZON_STEPS,
    build_action_sequence,
    detect_explicit_turn,
    extract_first_frame_features,
    fit_scene_grouped_vision_length_oof,
    scene_id_from_episode,
    steps_from_predicted_length,
)
from worldnav.spec_gate import check_all_specs

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestKinematics(unittest.TestCase):
    def test_straight_rollout_exact(self):
        acts = [[0.2, 0.0, 0.0]] * 10
        xy, yaws = integrate_body_actions(0.0, 0.0, 0.0, acts)
        self.assertEqual(len(xy), 11)
        self.assertAlmostEqual(xy[-1][0], 2.0, places=6)
        self.assertAlmostEqual(xy[-1][1], 0.0, places=6)
        self.assertAlmostEqual(yaws[-1], 0.0, places=6)

    def test_body_frame_rotation_rollout(self):
        # Rotate 90 deg left, then move forward 1.0m -> should move along +Y, NOT +X!
        acts = [[0.0, 0.0, math.pi / 2.0], [1.0, 0.0, 0.0]]
        xy, yaws = integrate_body_actions(0.0, 0.0, 0.0, acts)
        self.assertAlmostEqual(xy[-1][0], 0.0, places=6)
        self.assertAlmostEqual(xy[-1][1], 1.0, places=6)
        self.assertAlmostEqual(yaws[-1], math.pi / 2.0, places=6)

    def test_perfect_match_scores_100(self):
        acts = [[0.2, 0.0, 0.0]] * 12
        xy, yaws = integrate_body_actions(0.0, 0.0, 0.0, acts)
        m = evaluate_episode(xy, yaws, xy, yaws)
        self.assertEqual(m.success, 1)
        self.assertAlmostEqual(m.ate, 0.0, places=6)
        self.assertAlmostEqual(m.rpe, 0.0, places=6)
        self.assertAlmostEqual(m.composite_score, 100.0, places=4)

    def test_wrong_turn_penalizes_composite_heavily(self):
        ref_xy, ref_yaw = integrate_body_actions(0.0, 0.0, 0.0, [[0.2, 0.0, 0.0]] * 20)
        bad_xy, bad_yaw = integrate_body_actions(0.0, 0.0, 0.0, [[0.0, 0.0, 1.5], [0.2, 0.0, 0.0]] * 10)
        m_good = evaluate_episode(ref_xy, ref_yaw, ref_xy, ref_yaw)
        m_bad = evaluate_episode(bad_xy, bad_yaw, ref_xy, ref_yaw)
        self.assertLess(m_bad.composite_score, m_good.composite_score * 0.5)

    def test_success_rate_threshold(self):
        self.assertEqual(success_rate([(0.0, 0.0), (1.0, 0.0)], (2.0, 0.0), 0.2), 1)
        self.assertEqual(success_rate([(0.0, 0.0), (0.0, 0.0)], (5.0, 0.0), 0.2), 0)

    def test_ate_and_rpe_positive_on_drift(self):
        ref = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        pred = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)]
        self.assertGreater(absolute_trajectory_error(pred, ref), 0.5)
        self.assertGreater(relative_pose_error(pred, ref), 0.4)


class TestPolicyAndVision(unittest.TestCase):
    def test_explicit_turn_vs_descriptive_clause(self):
        self.assertEqual(detect_explicit_turn("Turn left and walk down the hall."), 1)
        self.assertEqual(detect_explicit_turn("Please veer right toward the stairs."), -1)
        # Descriptive phrase should NOT trigger a turn!
        self.assertEqual(detect_explicit_turn("Walk past the door on the left and stop."), 0)

    def test_action_sequence_frontloads_yaw_and_caps_64(self):
        seq = build_action_sequence("Turn left at the corner.", 12)
        self.assertEqual(len(seq), 14)
        self.assertGreater(seq[0][2], 0.0)
        self.assertGreater(seq[1][2], 0.0)
        capped = build_action_sequence("Turn right.", 80)
        self.assertEqual(len(capped), 64)

    def test_first_frame_feature_shape(self):
        img = np.linspace(0, 255, 64 * 48, dtype=np.uint8).reshape(48, 64)
        feat = extract_first_frame_features(img)
        self.assertEqual(feat.shape, (32 * 16 + 16 * 8 + 3,))
        self.assertTrue(np.isfinite(feat).all())

    def test_scene_grouped_oof_cv_runs_cleanly(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(60, 12))
        y = 8.0 + 1.5 * X[:, 0] + rng.normal(scale=0.3, size=60)
        groups = [f"scene_{i % 6}" for i in range(60)]
        res = fit_scene_grouped_vision_length_oof(X, y, groups, n_splits=3)
        self.assertEqual(res.oof_predictions.shape, (60,))
        self.assertGreater(res.oof_corr, 0.6)

    def test_steps_from_predicted_length_clipping(self):
        self.assertEqual(steps_from_predicted_length(8.6, 8.6, scale=1.0), 43)
        self.assertEqual(steps_from_predicted_length(0.1, 8.6, scale=1.0), 8)
        self.assertEqual(steps_from_predicted_length(50.0, 8.6, scale=1.0), 64)
        self.assertEqual(scene_id_from_episode("Dec-06-2022_0001_0_16_0_2"), "Dec-06-2022_0001_0_16_0")
        self.assertEqual(SPLIT_HORIZON_STEPS["val_seen"], 12)
        self.assertEqual(SPLIT_HORIZON_STEPS["val_unseen"], 43)


class TestSpecGateAndCLI(unittest.TestCase):
    def test_all_specs_pass(self):
        passed, total, errs = check_all_specs(REPO_ROOT / "experiments", REPO_ROOT)
        self.assertEqual(errs, [])
        self.assertEqual(passed, total)
        self.assertGreaterEqual(total, 5)

    def test_cli_demo_and_check_specs(self):
        self.assertEqual(cli_main(["check-specs"]), 0)
        self.assertEqual(cli_main(["demo"]), 0)


if __name__ == "__main__":
    unittest.main()

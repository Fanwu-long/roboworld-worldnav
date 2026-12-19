"""Command-line interface for RoboWorld WorldNav v2.0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from worldnav import __version__
from worldnav.kinematics import evaluate_episode, integrate_body_actions
from worldnav.policy import (
    SPLIT_HORIZON_STEPS,
    VisionLengthRegressor,
    WorldNavPolicy,
    build_action_sequence,
    run_synthetic_ablation_benchmark,
)
from worldnav.spec_gate import check_all_specs

REPO_ROOT = Path(__file__).resolve().parents[1]


def cmd_check_specs(args: argparse.Namespace) -> int:
    exp_dir = Path(args.dir) if args.dir else REPO_ROOT / "experiments"
    passed, total, errors = check_all_specs(exp_dir, REPO_ROOT)
    for sp in sorted(exp_dir.glob("*.json")):
        print(f"  [CHECK] {sp.stem}")
    if errors:
        for e in errors:
            print(f"  [FAIL] {e}", file=sys.stderr)
        return 1
    print(f"WorldNav Spec Gate: {passed}/{total} specs passed.")
    return 0


def cmd_demo(_args: argparse.Namespace) -> int:
    instr = "Turn left at the intersection and walk straight down the corridor."
    acts = build_action_sequence(instr, SPLIT_HORIZON_STEPS["val_unseen"])
    xy, yaw = integrate_body_actions(0.0, 0.0, 0.0, acts)
    metrics = evaluate_episode(xy, yaw, xy, yaw)
    print(f"Instruction : {instr}")
    print(f"Actions     : {len(acts)} body-frame steps (total {metrics.pred_length_m:.2f} m)")
    print(f"Self-check  : composite={metrics.composite_score:.2f} SR={metrics.success} ATE={metrics.ate:.4f}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    reg = VisionLengthRegressor.load(Path(args.model)) if args.model else None
    policy = WorldNavPolicy(vision_regressor=reg)
    frame = Path(args.image) if args.image else None
    plan = policy.plan(args.instruction, split=args.split, first_frame=frame)
    payload = {
        "split": plan.split,
        "turn_signal": plan.turn_signal,
        "predicted_length_m": plan.predicted_length_m,
        "num_actions": plan.num_actions,
        "endpoint_xy": [round(plan.world_xy[-1][0], 4), round(plan.world_xy[-1][1], 4)],
        "final_yaw_rad": round(plan.world_yaws[-1], 4),
        "first_3_actions": plan.actions[:3],
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    rows = run_synthetic_ablation_benchmark(n_episodes=args.episodes, seed=args.seed)
    if args.json:
        print(json.dumps({"benchmark": rows}, indent=2))
        return 0
    print(f"{'Policy':<26} {'Composite':>10} {'SR':>7} {'FRF':>7} {'HTF':>7} {'ATE(m)':>8}")
    print("-" * 70)
    for r in rows:
        print(
            f"{r['policy']:<26} {r['composite_mean']:>10.3f} {r['sr_mean']:>7.3f} "
            f"{r['frf_mean']:>7.4f} {r['htf_mean']:>7.4f} {r['ate_mean_m']:>8.3f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="worldnav", description="RoboWorld 2026 WorldNav CLI")
    parser.add_argument("--version", action="version", version=f"worldnav {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-specs", help="Validate all experiment Spec Gate ledgers")
    p_chk.add_argument("--dir", default=None)
    p_chk.set_defaults(func=cmd_check_specs)

    p_demo = sub.add_parser("demo", help="Run a quick SE(2) rollout and metric sanity check")
    p_demo.set_defaults(func=cmd_demo)

    p_pred = sub.add_parser("predict", help="Predict body-frame SE(2) action plan for an instruction")
    p_pred.add_argument("--instruction", required=True, help="Natural-language navigation instruction")
    p_pred.add_argument("--split", choices=("val_seen", "val_unseen"), default="val_unseen")
    p_pred.add_argument("--image", default=None, help="Optional first-frame RGB/grayscale image path")
    p_pred.add_argument("--model", default=None, help="Optional saved VisionLengthRegressor pickle path")
    p_pred.set_defaults(func=cmd_predict)

    p_bench = sub.add_parser("benchmark", help="Run offline B3b -> B8 -> B12 -> B15 policy ablation benchmark")
    p_bench.add_argument("--episodes", type=int, default=48, help="Number of synthetic evaluation episodes")
    p_bench.add_argument("--seed", type=int, default=42, help="Random seed")
    p_bench.add_argument("--json", action="store_true", help="Print JSON output")
    p_bench.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for RoboWorld WorldNav."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from worldnav.kinematics import evaluate_episode, integrate_body_actions
from worldnav.policy import SPLIT_HORIZON_STEPS, build_action_sequence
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="worldnav", description="RoboWorld 2026 WorldNav CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p_chk = sub.add_parser("check-specs", help="Validate all experiment Spec Gate ledgers")
    p_chk.add_argument("--dir", default=None)
    p_chk.set_defaults(func=cmd_check_specs)

    p_demo = sub.add_parser("demo", help="Run a quick SE(2) rollout and metric sanity check")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

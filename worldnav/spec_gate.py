"""Spec-driven experiment ledger validator for RoboWorld WorldNav."""
from __future__ import annotations

import json
from pathlib import Path

REQUIRED_KEYS = (
    "id",
    "date",
    "status",
    "decision",
    "hypothesis",
    "single_change",
    "invariants",
    "acceptance_gate",
    "metrics",
    "artifacts",
)


def validate_spec(path: Path, repo_root: Path) -> list[str]:
    errors: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{path.name}: invalid JSON ({exc})"]

    for k in REQUIRED_KEYS:
        if k not in data:
            errors.append(f"{path.name}: missing required key '{k}'")
    if data.get("status") not in ("planned", "running", "completed"):
        errors.append(f"{path.name}: invalid status {data.get('status')!r}")
    if data.get("decision") not in ("pending", "accepted", "rejected"):
        errors.append(f"{path.name}: invalid decision {data.get('decision')!r}")
    for art in data.get("artifacts", []):
        if not (repo_root / art).exists():
            errors.append(f"{path.name}: missing artifact '{art}'")
    return errors


def check_all_specs(experiments_dir: Path, repo_root: Path) -> tuple[int, int, list[str]]:
    specs = sorted(experiments_dir.glob("*.json"))
    all_errors: list[str] = []
    passed = 0
    for sp in specs:
        errs = validate_spec(sp, repo_root)
        if errs:
            all_errors.extend(errs)
        else:
            passed += 1
    return passed, len(specs), all_errors

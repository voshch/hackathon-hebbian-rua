#!/usr/bin/env python3
"""Summarise teach demos in kb/objects/*.json: good/bad per variation, gaps."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hackathon import kb  # noqa: E402

# Must match DEMOS.md targets.
VARIATIONS: list[tuple[str, str, int]] = [
    ("grasp_pinched_tip", "Grasp: pinched tip", 5),
    ("grasp_tilted", "Grasp: tilted", 5),
    ("grasp_handle_leading", "Grasp: handle leading", 5),
    ("pot_nominal", "Pot position: nominal", 5),
    ("pot_shifted", "Pot position: shifted", 5),
]


def _blob(solution: kb.Solution) -> str:
    parts = [
        json.dumps(solution.held or {}, sort_keys=True).lower(),
        (solution.strategy or "").lower(),
        (solution.when or "").lower(),
        (solution.label or "").lower(),
    ]
    return " ".join(parts)


def classify(solution: kb.Solution) -> set[str]:
    """Map held/notes text onto variation ids. Only tags that appear; no inventions."""
    held = solution.held or {}
    text = _blob(solution)
    found: set[str] = set()

    leading = str(held.get("leading", "")).lower()
    if leading in {"tines", "tip", "pinched_tip", "head"} or "pinched" in text:
        found.add("grasp_pinched_tip")
    if leading in {"handle"} or "handle leading" in text or "leading=handle" in text:
        found.add("grasp_handle_leading")
    if "tilt" in held or "tilt=" in text or "tilted" in text:
        found.add("grasp_tilted")

    pot = str(held.get("pot", "")).lower()
    if pot == "nominal" or "pot=nominal" in text or "pot_nominal" in text:
        found.add("pot_nominal")
    if pot == "shifted" or "pot=shifted" in text or "pot_shifted" in text:
        found.add("pot_shifted")

    return found


def iter_solutions() -> list[tuple[str, str, kb.Solution]]:
    rows: list[tuple[str, str, kb.Solution]] = []
    for name in kb.objects():
        entry = kb.load_object(name)
        if entry is None:
            continue
        for solution in entry.pick:
            rows.append((name, "pick", solution))
        for slot, solutions in entry.place.items():
            for solution in solutions:
                rows.append((name, f"place:{slot}", solution))
    return rows


def main() -> int:
    rows = iter_solutions()
    by_var: dict[str, dict[str, int]] = {
        key: defaultdict(int) for key, _, _ in VARIATIONS
    }
    unlabeled = 0
    for _object, _kind, solution in rows:
        label = solution.label
        if label not in {"good", "bad"}:
            # Fall back to successes/tries when label was never set (old files).
            if solution.tries > 0 and solution.successes == solution.tries:
                label = "good"
            elif solution.tries > 0 and solution.successes == 0:
                label = "bad"
            else:
                unlabeled += 1
                label = "unlabeled"
        tags = classify(solution)
        if not tags:
            by_var.setdefault("_unclassified", defaultdict(int))
            by_var["_unclassified"][label] += 1
            continue
        for tag in tags:
            by_var.setdefault(tag, defaultdict(int))[label] += 1

    print(f"kb root: {kb.root()}")
    print(f"solutions: {len(rows)}  (unlabeled/ambiguous: {unlabeled})")
    print()
    print(f"{'variation':<28} {'good':>5} {'bad':>5} {'target':>7} {'missing':>8}")
    missing_lines: list[str] = []
    for key, title, target in VARIATIONS:
        counts = by_var.get(key, {})
        good = int(counts.get("good", 0))
        bad = int(counts.get("bad", 0))
        need = max(0, target - good)
        print(f"{title:<28} {good:>5} {bad:>5} {target:>7} {need:>8}")
        if need:
            missing_lines.append(f"  - {title}: need {need} more good")

    other = by_var.get("_unclassified")
    if other:
        print()
        print(
            "unclassified solutions: "
            + ", ".join(f"{k}={v}" for k, v in sorted(other.items()))
        )

    print()
    if missing_lines:
        print("still missing:")
        print("\n".join(missing_lines))
    else:
        print("all variation targets met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

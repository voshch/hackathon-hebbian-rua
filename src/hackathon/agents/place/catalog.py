"""Load object_catalog.toml and derive balance / pinch geometry."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent / "object_catalog.toml"


@dataclass(frozen=True)
class UtensilSpec:
    kind: str
    place: str
    skill: str
    total_length_m: float
    handle_length_m: float
    handle_width_m: float
    head_width_m: float
    head_thickness_m: float
    handle_mass_kg: float
    head_mass_kg: float
    pinch_from_tip_m: float
    settle_wait_s: float
    carry_speed: float
    # Derived
    balance_from_tip_m: float
    head_length_m: float
    pinch_ok: bool  # True when pinch is on the head side of the balance point

    @property
    def mass_kg(self) -> float:
        return self.handle_mass_kg + self.head_mass_kg

    @property
    def handle_end_from_pinch_m(self) -> float:
        """Distance from pinch point down to the handle end when hanging."""
        return self.total_length_m - self.pinch_from_tip_m


def _cm(value: float) -> float:
    return value / 100.0


def _mm(value: float) -> float:
    return value / 1000.0


def _g(value: float) -> float:
    return value / 1000.0


def balance_from_tip_m(
    total_length_m: float,
    handle_length_m: float,
    handle_mass_kg: float,
    head_mass_kg: float,
) -> float:
    """Balance point distance from the tip along the long axis."""
    head_length = total_length_m - handle_length_m
    head_com = head_length / 2.0
    handle_com = head_length + handle_length_m / 2.0
    total = handle_mass_kg + head_mass_kg
    if total <= 0:
        return total_length_m / 2.0
    return (head_mass_kg * head_com + handle_mass_kg * handle_com) / total


def load_catalog(path: Path | None = None) -> dict[str, UtensilSpec]:
    data = tomllib.loads((path or CATALOG_PATH).read_text(encoding="utf-8"))
    defaults = data.get("defaults", {})
    default_settle = float(defaults.get("settle_wait_s", 0.8))
    default_speed = float(defaults.get("carry_speed", 0.35))
    out: dict[str, UtensilSpec] = {}
    for kind, entry in data.items():
        if kind in ("defaults", "caddy") or not isinstance(entry, dict):
            continue
        if "total_length_cm" not in entry:
            continue
        total = _cm(float(entry["total_length_cm"]))
        handle_len = _cm(float(entry["handle_length_cm"]))
        handle_mass = _g(float(entry["handle_mass_g"]))
        head_mass = _g(float(entry["head_mass_g"]))
        pinch = _cm(float(entry["pinch_from_tip_cm"]))
        bal = balance_from_tip_m(total, handle_len, handle_mass, head_mass)
        pinch_ok = pinch < bal  # head/tine side of balance
        out[kind] = UtensilSpec(
            kind=kind,
            place=str(entry.get("place", "")),
            skill=str(entry.get("skill", "")),
            total_length_m=total,
            handle_length_m=handle_len,
            handle_width_m=_cm(float(entry["handle_width_cm"])),
            head_width_m=_cm(float(entry["head_width_cm"])),
            head_thickness_m=_mm(float(entry["head_thickness_mm"])),
            handle_mass_kg=handle_mass,
            head_mass_kg=head_mass,
            pinch_from_tip_m=pinch,
            settle_wait_s=float(entry.get("settle_wait_s", default_settle)),
            carry_speed=float(entry.get("carry_speed", default_speed)),
            balance_from_tip_m=bal,
            head_length_m=total - handle_len,
            pinch_ok=pinch_ok,
        )
    return out


def load_caddy(path: Path | None = None) -> dict[str, float]:
    data = tomllib.loads((path or CATALOG_PATH).read_text(encoding="utf-8"))
    caddy = data.get("caddy", {})
    return {
        "inner_length_m": _cm(float(caddy.get("inner_length_cm", 15))),
        "inner_width_m": _cm(float(caddy.get("inner_width_cm", 5))),
        "depth_m": _cm(float(caddy.get("depth_cm", 9))),
        "compartment_length_m": _cm(float(caddy.get("compartment_length_cm", 7.35))),
        "compartment_width_m": _cm(float(caddy.get("compartment_width_cm", 5))),
        "wall_clearance_m": _mm(float(caddy.get("wall_clearance_mm", 5))),
    }


def print_balance_report(catalog: dict[str, UtensilSpec] | None = None) -> None:
    specs = catalog or load_catalog()
    for kind in ("fork", "spoon", "teaspoon", "knife", "dessert_fork", "chopstick"):
        spec = specs.get(kind)
        if spec is None:
            continue
        print(
            f"{kind}: length={spec.total_length_m * 100:.1f}cm "
            f"balance_from_tip={spec.balance_from_tip_m * 100:.2f}cm "
            f"pinch_from_tip={spec.pinch_from_tip_m * 100:.2f}cm "
            f"pinch_ok={spec.pinch_ok}",
            flush=True,
        )
        if not spec.pinch_ok and kind != "chopstick":
            print(
                f"  WARNING: pinch is on the HANDLE side of the balance point "
                f"(pinch {spec.pinch_from_tip_m * 100:.2f}cm >= "
                f"balance {spec.balance_from_tip_m * 100:.2f}cm from tip)",
                flush=True,
            )


if __name__ == "__main__":
    print_balance_report()

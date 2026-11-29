"""Place skills registry and object catalog."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from hackathon.agents.place.types import PlaceResult

SkillFn = Callable[..., Awaitable[PlaceResult]]

REGISTRY: dict[str, SkillFn] = {}

# kind -> place mode label and skill name (kept in sync with object_catalog.toml)
CATALOG: dict[str, dict[str, str]] = {
    "fork": {"place": "insert_handle_first", "skill": "insert_utensil_handle_first"},
    "spoon": {"place": "insert_handle_first", "skill": "insert_utensil_handle_first"},
    "teaspoon": {
        "place": "insert_handle_first",
        "skill": "insert_utensil_handle_first",
    },
    "knife": {"place": "insert_handle_first", "skill": "insert_utensil_handle_first"},
    "dessert_fork": {
        "place": "insert_handle_first",
        "skill": "insert_utensil_handle_first",
    },
    "chopstick": {
        "place": "insert_stick_handle_first",
        "skill": "insert_stick_handle_first",
    },
}


def register(name: str) -> Callable[[SkillFn], SkillFn]:
    """Decorator: @register(\"insert_utensil_handle_first\")."""

    def decorator(fn: SkillFn) -> SkillFn:
        REGISTRY[name] = fn
        return fn

    return decorator


def get_skill(name: str) -> SkillFn:
    if name not in REGISTRY:
        raise KeyError(f"unknown place skill {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name]


def skill_for_kind(kind: str) -> str:
    entry = CATALOG.get(kind)
    if entry is None:
        raise KeyError(f"no place catalog entry for kind {kind!r}")
    return entry["skill"]

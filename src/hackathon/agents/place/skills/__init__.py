"""Place skill package: import modules so @register runs."""

from hackathon.agents.place.skills import insert_utensil as insert_utensil
from hackathon.agents.place.skills import place_fork as place_fork
from hackathon.agents.place.skills.registry import (
    CATALOG,
    REGISTRY,
    get_skill,
    register,
    skill_for_kind,
)

__all__ = [
    "CATALOG",
    "REGISTRY",
    "get_skill",
    "register",
    "skill_for_kind",
]

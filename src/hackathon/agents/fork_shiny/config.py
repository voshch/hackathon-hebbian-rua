"""fork_shiny numbers. Reach limits imported, not changed."""

from hackathon.agents.dish_shiny.config import (  # noqa: F401
    REACH_MAX_METERS,
    REACH_MIN_METERS,
)

# place_only: caddy + utensils; use fork_shiny.hold so the fork starts in the jaws
# (no pick/place trial). fork_caddy_faceup is the table-start variant.
SCENARIO = "place_only"
COMPARTMENT = 1

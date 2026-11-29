"""Scene description to an ordered list of pick and place steps. No camera, no arm."""

import argparse
import json
from pathlib import Path

from hackathon.agents.blocks_shiny.records import (
    CameraPose,
    Detection,
    Pixel,
    Scene,
    Step,
    WorldPoint,
)

ORDER = {"blue": 0, "red": 1, "green": 2}


def _tilted(color: str) -> bool:
    return color.lower() == "green"


def _params(color: str, block: Detection) -> tuple[tuple[str, float | str], ...]:
    return (
        ("color", color),
        ("tilted", 1.0 if _tilted(color) else 0.0),
        ("aim_x", block.world.x),
        ("aim_y", block.world.y),
    )


def build(scene: Scene) -> list[Step]:
    """Blue, then red, then green. A block with no pad of its color is skipped."""
    pads = {
        item.color.lower(): item for item in scene.objects if item.category == "pad"
    }
    blocks = [item for item in scene.objects if item.category == "block"]
    blocks.sort(key=lambda item: ORDER.get(item.color.lower(), 9))
    steps: list[Step] = []
    for block in blocks:
        pad = pads.get(block.color.lower())
        if pad is None:
            print(f"no {block.color} pad in the picture, skipping", flush=True)
            continue
        params = _params(block.color, block)
        steps.append(
            Step(
                action="pick",
                target=block.name,
                location=block.world,
                params=params,
            )
        )
        steps.append(
            Step(
                action="place",
                target=block.name,
                location=WorldPoint(pad.world.x, pad.world.y, pad.world.z),
                params=params,
            )
        )
    steps.append(Step(action="reset", target="", location=WorldPoint(0.0, 0.0, 0.0)))
    return steps


def _scene(data: dict) -> Scene:
    camera = data["camera"]
    objects = []
    for item in data["objects"]:
        objects.append(
            Detection(
                name=item["name"],
                category=item["category"],
                pixel=Pixel(**item["pixel"]),
                world=WorldPoint(**item["world"]),
                confidence=float(item["confidence"]),
                color=item.get("color", ""),
            )
        )
    pose = CameraPose(
        position=tuple(camera["position"]),
        rotation=tuple(camera["rotation"]),
        fovy_degrees=float(camera["fovy_degrees"]),
        width=int(camera["width"]),
        height=int(camera["height"]),
    )
    return Scene(objects=tuple(objects), camera=pose)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan a sort from a saved scene JSON.")
    parser.add_argument("--scene", required=True)
    arguments = parser.parse_args()
    scene = _scene(json.loads(Path(arguments.scene).read_text()))
    steps = build(scene)
    print(
        json.dumps(
            [
                {
                    "action": step.action,
                    "target": step.target,
                    "location": {
                        "x": step.location.x,
                        "y": step.location.y,
                        "z": step.location.z,
                    },
                    "params": step.params,
                }
                for step in steps
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

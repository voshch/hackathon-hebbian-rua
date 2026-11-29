from pathlib import Path

import pytest

from hackathon import observe


def test_saving_a_pose_replaces_its_name_and_keeps_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poses = tmp_path / "poses.toml"
    poses.write_text(observe.POSES.read_text())
    monkeypatch.setattr(observe, "POSES", poses)
    before = observe.load_poses()
    observe.save_pose("front", [0.1, -1.0, 0.2, 1.5, -1.5])
    observe.save_pose("extra", [0.0, 0.0, 0.0, 0.0, 0.0], "new one")
    after = dict(observe.load_poses())
    assert [name for name, _ in observe.load_poses()] == [
        *[name for name, _ in before],
        "extra",
    ]
    assert after["front"] == [0.1, -1.0, 0.2, 1.5, -1.5]
    assert poses.read_text().startswith("# Camera poses")

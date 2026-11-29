import re
from pathlib import Path

import mujoco
import pytest

from hackathon import scenario
from hackathon.sim.scene import build_spec

PROP = """\
<mujoco>
  <worldbody>
    <body name="ramp" pos="0.3 0 0.02">
      <geom name="ramp" type="box" size="0.05 0.03 0.02" rgba="0.5 0.5 0.5 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_every_shipped_scenario_compiles() -> None:
    names = scenario.available()
    assert "blocks" in names
    for name in names:
        loaded = scenario.load(name)
        model = build_spec(loaded).compile()
        for item in loaded.objects:
            assert model.body(item.name).id >= 0


def test_free_form_keys_pass_through(tmp_path: Path) -> None:
    (tmp_path / "scenario.toml").write_text(
        'instructions = "stack them"\n'
        "[judge]\n"
        'note = "anything goes"\n'
        "[[objects]]\n"
        'name = "ball"\n'
        'shape = "sphere"\n'
        "size = [0.04]\n"
    )
    loaded = scenario.load(tmp_path)
    assert loaded.meta == {
        "instructions": "stack them",
        "judge": {"note": "anything goes"},
    }
    assert loaded.objects[0].shape == "sphere"
    assert "stack them" in loaded.text


def test_objects_rest_on_the_table(tmp_path: Path) -> None:
    (tmp_path / "scenario.toml").write_text(
        '[[objects]]\nname = "can"\nshape = "cylinder"\nsize = [0.05, 0.1]\npos = [0.2, 0.0]\n'
    )
    model = build_spec(scenario.load(tmp_path)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.body("can").xpos[2] == pytest.approx(0.05)


def test_mjcf_file_is_attached(tmp_path: Path) -> None:
    (tmp_path / "props.xml").write_text(PROP)
    (tmp_path / "scenario.toml").write_text('mjcf = "props.xml"\n')
    loaded = scenario.load(tmp_path / "scenario.toml")
    model = build_spec(loaded).compile()
    assert model.geom(f"{loaded.name}/ramp").id >= 0


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        (
            '[[objects]]\nname = "x"\nshape = "cone"\nsize = [0.1]\n',
            "shape 'cone' unknown",
        ),
        ('[[objects]]\nname = "x"\nsize = [0.1]\n', "needs 3 size values"),
        (
            '[[objects]]\nname = "x"\nsize = [0.1, 0.1, 0.1]\ncolour = 1\n',
            "keys ['colour'] unknown",
        ),
        (
            '[[objects]]\nname = "x"\nsize = [0.1, 0.1, 0.1]\n'
            '[[objects]]\nname = "x"\nsize = [0.1, 0.1, 0.1]\n',
            "must be unique",
        ),
    ],
)
def test_bad_scenarios_name_the_problem(
    tmp_path: Path, toml: str, message: str
) -> None:
    (tmp_path / "scenario.toml").write_text(toml)
    with pytest.raises(ValueError, match=re.escape(message)):
        scenario.load(tmp_path)


def test_unknown_name_lists_what_exists() -> None:
    with pytest.raises(ValueError, match=r"available: .*blocks"):
        scenario.load("does_not_exist")

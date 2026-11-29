from pathlib import Path

import pytest

from hackathon.settings import ENVIRONMENT, Settings, load_settings, settings_path


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ENVIRONMENT.values():
        monkeypatch.delenv(variable, raising=False)


def test_shipped_file_matches_the_defaults() -> None:
    assert load_settings(settings_path()) == Settings()


def test_file_values_apply(tmp_path: Path) -> None:
    path = tmp_path / "hackathon.toml"
    path.write_text('scenario = "sort_pads"\nrecord = true\n[ports]\nweb = 9191\n')
    settings = load_settings(path)
    assert (settings.scenario, settings.record, settings.web_port) == (
        "sort_pads",
        True,
        9191,
    )
    assert settings.grpc_port == Settings().grpc_port


def test_environment_beats_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "hackathon.toml"
    path.write_text("record = true\n")
    monkeypatch.setenv("HACKATHON_RECORD", "0")
    monkeypatch.setenv("HACKATHON_GRPC_PORT", "9999")
    settings = load_settings(path)
    assert (settings.record, settings.grpc_port) == (False, 9999)


def test_missing_file_gives_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("HACKATHON_SCENARIO", "HACKATHON_RECORD", "HACKATHON_RERUN"):
        monkeypatch.delenv(variable, raising=False)
    assert load_settings(tmp_path / "absent.toml") == Settings()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("recording = true\n", "unknown setting .recording."),
        ("[real]\nport = 1\n", "unknown setting .real_port."),
        ('record = "maybe"\n', "record must be true or false"),
        ('[ports]\nweb = "high"\n', "web_port must be int"),
    ],
)
def test_bad_settings_name_the_problem(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "hackathon.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_settings(path)


def test_real_table_and_camera_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "hackathon.toml"
    path.write_text(
        '[real]\nprofile = "~/.config/rua/so101.toml"\ncameras = ["top=/dev/video0"]\n'
    )
    settings = load_settings(path)
    assert settings.real_profile == "~/.config/rua/so101.toml"
    assert settings.real_cameras == ("top=/dev/video0",)
    monkeypatch.setenv("HACKATHON_REAL_CAMERAS", "top=0, wrist=2")
    assert load_settings(path).real_cameras == ("top=0", "wrist=2")

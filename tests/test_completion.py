import os
import subprocess
import sys
from pathlib import Path

import pytest


def generate(cache: Path | None = None) -> str:
    environment = dict(os.environ)
    if cache is not None:
        environment["XDG_CACHE_HOME"] = str(cache)
    return subprocess.run(
        [sys.executable, "-m", "hackathon", "completion"],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    ).stdout


@pytest.fixture(scope="module")
def script() -> str:
    return generate()


def complete(script: str, *words: str) -> list[str]:
    array = " ".join(f"'{word}'" for word in words)
    result = subprocess.run(
        [
            "bash",
            "-c",
            f"{script}\nCOMP_WORDS=({array}); COMP_CWORD={len(words) - 1}; _hk; "
            'printf "%s\\n" "${COMPREPLY[@]}"',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()


def test_verbs_without_short_help_or_hidden_verbs(script: str) -> None:
    verbs = complete(script, "hk", "")
    assert {"up", "down", "scenario", "hello"} <= set(verbs)
    assert "completion" not in verbs
    assert complete(script, "hk", "-") == ["--help"]


def test_scenario_names_for_the_verb_and_the_flag(script: str) -> None:
    assert {"blocks", "sort_pads"} <= set(complete(script, "hk", "scenario", ""))
    assert complete(script, "hk", "up", "--scenario", "so") == ["sort_pads"]


def test_flags_offer_long_spellings_only(script: str) -> None:
    flags = complete(script, "hk", "logs", "-")
    assert flags == ["--help", "--follow"]


def test_flags_that_take_values_fall_back_to_files(script: str) -> None:
    assert complete(script, "hk", "up", "--profile", "") == []


def test_model_flag_completes_from_the_cached_list(tmp_path: Path) -> None:
    (tmp_path / "hackathon").mkdir()
    (tmp_path / "hackathon" / "gemini-models").write_text("gemini-9-xenon\n")
    script = generate(tmp_path)
    assert complete(script, "hk", "solve", "--model", "") == ["gemini-9-xenon"]

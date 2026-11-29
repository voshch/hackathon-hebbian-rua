"""MuJoCo Menagerie SO-101 model, fetched once at a pinned commit."""

import os
import shutil
import subprocess
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"
MODEL_DIRECTORY = "robotstudio_so101"


def cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "hackathon" / "menagerie"


def so101_directory() -> Path:
    """Directory holding so101.xml, cloning Menagerie sparsely on first use."""
    override = os.environ.get("HACKATHON_MENAGERIE")
    if override:
        return Path(override) / MODEL_DIRECTORY
    checkout = cache_root() / MENAGERIE_COMMIT
    model = checkout / MODEL_DIRECTORY
    if (model / "so101.xml").is_file():
        return model
    partial = checkout.with_name(checkout.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.parent.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(partial)]
    subprocess.run(["git", "init", "-q", str(partial)], check=True)
    subprocess.run([*git, "remote", "add", "origin", MENAGERIE_URL], check=True)
    subprocess.run([*git, "sparse-checkout", "set", MODEL_DIRECTORY], check=True)
    subprocess.run(
        [
            *git,
            "fetch",
            "-q",
            "--depth",
            "1",
            "--filter=blob:none",
            "origin",
            MENAGERIE_COMMIT,
        ],
        check=True,
    )
    subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    partial.rename(checkout)
    return model

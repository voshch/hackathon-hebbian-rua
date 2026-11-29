"""Run settings from hackathon.toml, overridden by HACKATHON_* environment variables."""

import os
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Defaults for `hk up` and `hk sim`. Flags override these."""

    scenario: str = "blocks"
    profile: str = "so101-sim-only-no-real-arm"
    rerun: bool = True
    record: bool = False
    web_port: int = 9090
    grpc_port: int = 9876
    http_port: int = 8792
    media_port: int = 8781
    real_profile: str = "auto"
    real_cameras: tuple[str, ...] = ()
    real_simulate: bool = False


ENVIRONMENT = {
    "scenario": "HACKATHON_SCENARIO",
    "profile": "HACKATHON_PROFILE",
    "rerun": "HACKATHON_RERUN",
    "record": "HACKATHON_RECORD",
    "web_port": "HACKATHON_WEB_PORT",
    "grpc_port": "HACKATHON_GRPC_PORT",
    "http_port": "HACKATHON_HTTP_PORT",
    "media_port": "HACKATHON_MEDIA_PORT",
    "real_profile": "HACKATHON_REAL_PROFILE",
    "real_cameras": "HACKATHON_REAL_CAMERAS",
    "real_simulate": "HACKATHON_REAL_SIMULATE",
}
TABLES = {"ports": "{}_port", "real": "real_{}"}


REPO_ROOT = Path(__file__).resolve().parents[2]


def settings_path() -> Path:
    override = os.environ.get("HACKATHON_CONFIG")
    if override:
        return Path(override)
    return REPO_ROOT / "hackathon.toml"


def models_cache() -> Path:
    """Gemini model names, one per line, read by the bash completion."""
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "hackathon" / "gemini-models"


def data_directory() -> Path:
    """Run outputs: recordings, station traces, snapshots."""
    return Path(os.environ.get("HACKATHON_DATA") or REPO_ROOT / "data")


def _flatten(data: dict[str, object], source: Path) -> dict[str, object]:
    flat = {key: value for key, value in data.items() if key not in TABLES}
    for table, pattern in TABLES.items():
        values = data.get(table, {})
        if not isinstance(values, dict):
            raise ValueError(f"{source}: [{table}] must be a table")
        for key, value in values.items():
            flat[pattern.format(key)] = value
    return flat


def _setting_names() -> list[str]:
    names = []
    for item in fields(Settings):
        for table, pattern in TABLES.items():
            prefix, suffix = pattern.split("{}")
            if item.name.startswith(prefix) and item.name.endswith(suffix):
                inner = item.name.removeprefix(prefix).removesuffix(suffix)
                names.append(f"{table}.{inner}")
                break
        else:
            names.append(item.name)
    return sorted(names)


def _parse(name: str, value: object, source: str) -> object:
    kind = type(getattr(Settings(), name))
    if kind is tuple:
        items = value.split(",") if isinstance(value, str) else value
        if not isinstance(items, list | tuple):
            raise ValueError(f"{source}: {name} must be a list, got {value!r}")
        return tuple(str(item).strip() for item in items if str(item).strip())
    if isinstance(value, str) and kind is bool:
        if value.lower() in ("1", "true", "yes", "on"):
            return True
        if value.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{source}: {name} must be true or false, got {value!r}")
    try:
        return kind(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{source}: {name} must be {kind.__name__}, got {value!r}"
        ) from error


def load_settings(path: Path | None = None) -> Settings:
    """Read hackathon.toml if present, then apply HACKATHON_* overrides."""
    path = path or settings_path()
    values: dict[str, object] = {}
    if path.is_file():
        known = {item.name for item in fields(Settings)}
        for key, value in _flatten(tomllib.loads(path.read_text()), path).items():
            if key not in known:
                raise ValueError(
                    f"{path}: unknown setting {key!r}, use {_setting_names()}"
                )
            values[key] = _parse(key, value, str(path))
    for name, variable in ENVIRONMENT.items():
        if variable in os.environ:
            values[name] = _parse(name, os.environ[variable], variable)
    return replace(Settings(), **values)


def browse_host(bind: str) -> str:
    """Host a browser on this machine reaches a server bound to `bind` at."""
    return "127.0.0.1" if bind in ("0.0.0.0", "::", "") else bind

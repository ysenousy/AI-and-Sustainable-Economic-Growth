"""Load and validate the project configuration in config/project.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_RELATIVE_PATH = Path("config") / "project.toml"

REQUIRED_PATH_KEYS = (
    "data_raw",
    "data_processed",
    "data_metadata",
    "src",
    "results_tables",
    "results_figures",
    "config",
)


class ConfigError(ValueError):
    """Raised when the project configuration is missing or invalid."""


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    title: str
    unit_of_analysis: str
    economic_objective: str
    random_seed: int
    paths: dict[str, Path]
    countries: tuple[str, ...]
    candidate_ai_waves: tuple[int, ...]
    outcome_history: tuple[int, int]
    eurostat_api_base: str
    eurostat_timeout_seconds: float
    eurostat_pause_seconds: float
    candidate_datasets: tuple[str, ...]


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest directory at or above `start` that contains config/project.toml."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / CONFIG_RELATIVE_PATH).is_file():
            return candidate
    raise ConfigError(
        f"No {CONFIG_RELATIVE_PATH.as_posix()} found at or above {here}. "
        "Run from the project root or pass --root."
    )


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve a configured relative path, refusing absolute paths and paths outside the root."""
    if Path(relative).is_absolute():
        raise ConfigError(f"Configured path must be relative to the project root: {relative!r}")
    root = root.resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ConfigError(f"Configured path escapes the project root: {relative!r}")
    return resolved


def _section(data: dict, name: str) -> dict:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing [{name}] section in {CONFIG_RELATIVE_PATH.as_posix()}")
    return value


def _require(section: dict, section_name: str, key: str, kind: type | tuple[type, ...]):
    if key not in section:
        raise ConfigError(f"Missing key {section_name}.{key}")
    value = section[key]
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ConfigError(f"Key {section_name}.{key} has the wrong type: {value!r}")
    return value


def _validate_countries(countries: list) -> tuple[str, ...]:
    codes = tuple(countries)
    if len(set(codes)) != len(codes):
        raise ConfigError("scope.countries contains duplicates")
    for code in codes:
        if not (isinstance(code, str) and len(code) == 2 and code.isalpha() and code.isupper()):
            raise ConfigError(f"scope.countries must contain two-letter member codes, not aggregates: {code!r}")
    if "GR" in codes:
        raise ConfigError("Use the Eurostat code EL for Greece, not GR")
    return codes


def _validate_waves(waves: list) -> tuple[int, ...]:
    if not waves or not all(isinstance(w, int) and not isinstance(w, bool) for w in waves):
        raise ConfigError("scope.candidate_ai_waves must be a non-empty list of years")
    if list(waves) != sorted(set(waves)):
        raise ConfigError("scope.candidate_ai_waves must be sorted and unique")
    return tuple(waves)


def load_config(root: Path | None = None) -> ProjectConfig:
    """Load config/project.toml from `root` (or the nearest project root above the working directory)."""
    root = (root.resolve() if root is not None else find_project_root())
    config_file = root / CONFIG_RELATIVE_PATH
    if not config_file.is_file():
        raise ConfigError(f"Configuration file not found: {config_file}")
    try:
        data = tomllib.loads(config_file.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_file}: {exc}") from exc

    project = _section(data, "project")
    reproducibility = _section(data, "reproducibility")
    path_section = _section(data, "paths")
    scope = _section(data, "scope")
    eurostat = _section(data, "eurostat")

    missing = [key for key in REQUIRED_PATH_KEYS if key not in path_section]
    if missing:
        raise ConfigError(f"Missing path keys: {', '.join(missing)}")
    paths = {key: resolve_inside(root, _require(path_section, "paths", key, str)) for key in REQUIRED_PATH_KEYS}

    start = _require(scope, "scope", "outcome_history_start", int)
    end = _require(scope, "scope", "outcome_history_end", int)
    if start > end:
        raise ConfigError("scope.outcome_history_start is after outcome_history_end")

    return ProjectConfig(
        root=root,
        title=_require(project, "project", "title", str),
        unit_of_analysis=_require(project, "project", "unit_of_analysis", str),
        economic_objective=_require(project, "project", "economic_objective", str),
        random_seed=_require(reproducibility, "reproducibility", "random_seed", int),
        paths=paths,
        countries=_validate_countries(_require(scope, "scope", "countries", list)),
        candidate_ai_waves=_validate_waves(_require(scope, "scope", "candidate_ai_waves", list)),
        outcome_history=(start, end),
        eurostat_api_base=_require(eurostat, "eurostat", "api_base", str),
        eurostat_timeout_seconds=float(_require(eurostat, "eurostat", "timeout_seconds", (int, float))),
        eurostat_pause_seconds=float(_require(eurostat, "eurostat", "pause_seconds", (int, float))),
        candidate_datasets=tuple(_require(eurostat, "eurostat", "candidate_datasets", list)),
    )

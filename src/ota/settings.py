"""Reading a YAML config file of settings.

Every setting has a default in code, and a file may only use known settings, so a
typo is an error that names it instead of a setting silently ignored.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import yaml


def read(path: str | Path, error: type[Exception]) -> dict:
    """The settings in a YAML file, or ``error`` saying why they can't be read."""
    path = Path(path)
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as err:
        raise error(f"can't read the config {path}: {err.strerror}") from None
    except yaml.YAMLError as err:
        raise error(f"{path} isn't valid YAML: {err}") from None
    if not isinstance(settings, dict):
        raise error(f"{path}: a config is a set of `key: value` settings")
    return settings


def merge(defaults: dict, given: dict, fail: Callable[[str], Any], *, prefix: str = "",
          plain: tuple[str, ...] = ()) -> dict:
    """``given`` on top of ``defaults``. A dict in ``defaults`` is a group of settings,
    merged the same way, unless its name is in ``plain``, which marks a dict that is a
    single value (a table such as country codes and names)."""
    merged = copy.deepcopy(defaults)
    for key, value in given.items():
        name = f"{prefix}{key}"
        if key not in defaults:
            fail(f"unknown setting '{name}'")
        if isinstance(defaults[key], dict) and key not in plain:
            if not isinstance(value, dict):
                fail(f"{name} should be a group of settings, like {name}: {{...}}")
            merged[key] = merge(defaults[key], value, fail, prefix=f"{name}.", plain=plain)
        else:
            merged[key] = value
    return merged


def whole(value: Any, smallest: int) -> bool:
    """Whether ``value`` is a whole number (not a true/false) of at least ``smallest``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= smallest


def share(value: Any) -> bool:
    """Whether ``value`` is a number from 0 to 1."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1

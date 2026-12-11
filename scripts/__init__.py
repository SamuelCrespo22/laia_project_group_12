"""Project commands and lazy compatibility for previously serialized models."""

import importlib
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import yaml


def _legacy_module(name, target, symbols):
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, loader=None)

    def attribute(key):
        if key.startswith("__"):
            raise AttributeError(key)
        return getattr(importlib.import_module(target), symbols.get(key, key))

    module.__getattr__ = attribute
    return module


_config = Path(__file__).resolve().parents[1] / "configs/config.yaml"
_aliases = (
    yaml.safe_load(_config.read_text(encoding="utf-8"))
    .get("compatibility", {})
    .get("script_modules", {})
)
for _name, _entry in _aliases.items():
    sys.modules.setdefault(
        _name, _legacy_module(_name, _entry["module"], _entry.get("symbols", {}))
    )

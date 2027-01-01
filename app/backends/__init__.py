"""Tagger backends.

Each backend implements :class:`~app.backends.base.Tagger` and is constructed
from a :class:`~app.catalog.ModelSpec`. The factory below maps a spec's
``family`` to the concrete backend class, and supports runtime registration of
custom backend plugins via ``CUSTOM_BACKENDS_DIR``.
"""

import importlib.util
import re
import sys
from pathlib import Path
from typing import Dict, FrozenSet, List, Type

from app.catalog import ModelSpec

from .animetimm import AnimetimmTagger
from .base import Tagger
from .camie import CamieTagger
from .oppaioracle import OppaiOracleTagger
from .pixai import PixaiTagger
from .pixai_onnx import PixaiOnnxTagger
from .pixai_transformers import PixaiTransformersTagger
from .wd14 import WD14Tagger
from .wd14_st import WD14SafetensorsTagger

_FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]*$")

_FAMILY_BACKENDS: Dict[str, Type[Tagger]] = {
    "wd14": WD14Tagger,
    "pixai": PixaiTagger,
    "pixai_onnx": PixaiOnnxTagger,
    "pixai_transformers": PixaiTransformersTagger,
    "camie": CamieTagger,
    "animetimm": AnimetimmTagger,
    "wd14_st": WD14SafetensorsTagger,
    "oppaioracle": OppaiOracleTagger,
}


def registered_families() -> FrozenSet[str]:
    """Return the set of currently registered backend family names."""
    return frozenset(_FAMILY_BACKENDS.keys())


def register_backend(
    family: str, backend_cls: Type[Tagger], *, overwrite: bool = False
) -> None:
    """Register a Tagger subclass under ``family``."""
    if not isinstance(family, str) or not _FAMILY_RE.match(family):
        raise ValueError(
            f"Invalid backend family name {family!r}; expected lowercase alphanumeric/underscores matching ^[a-z][a-z0-9_]*$"
        )
    if not (isinstance(backend_cls, type) and issubclass(backend_cls, Tagger)):
        raise ValueError(
            f"Backend for family '{family}' must be a subclass of app.backends.base.Tagger"
        )
    existing = _FAMILY_BACKENDS.get(family)
    if existing is not None:
        if not overwrite:
            raise ValueError(f"Backend family '{family}' is already registered")
        if existing is not backend_cls:
            print(
                f"Overriding backend family '{family}' ({existing.__name__} -> {backend_cls.__name__})",
                flush=True,
            )
    _FAMILY_BACKENDS[family] = backend_cls


def unregister_backend(family: str) -> None:
    """Remove ``family`` from the registry if present (primarily for tests)."""
    _FAMILY_BACKENDS.pop(family, None)


def load_custom_backends(directory: Path) -> List[str]:
    """Load custom backend plugins from ``*.py`` files inside ``directory``.

    Plugins may register backends in three ways:
      1. Calling ``register_backend(family, Cls)`` at import time.
      2. Defining ``BACKENDS = {"family": Cls}`` at module scope.
      3. Defining a ``Tagger`` subclass with a string class attribute ``family``.
    """
    plugin_dir = Path(directory)
    if not plugin_dir.exists() or not plugin_dir.is_dir():
        raise ValueError(
            f"CUSTOM_BACKENDS_DIR does not exist or is not a directory: {plugin_dir}"
        )

    loaded: List[str] = []
    for py_file in sorted(plugin_dir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue

        module_name = f"localtagger_custom_backends.{py_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, py_file)
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not load custom backend module from {py_file}")

        before = dict(_FAMILY_BACKENDS)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise

        registered_in_file: List[str] = [
            family
            for family, cls in _FAMILY_BACKENDS.items()
            if before.get(family) is not cls
        ]

        backends_map = getattr(module, "BACKENDS", None)
        if backends_map is not None:
            if not isinstance(backends_map, dict):
                raise ValueError(
                    f"Custom backend file '{py_file}' defines BACKENDS, expected a dict"
                )
            for family, cls in backends_map.items():
                register_backend(family, cls, overwrite=True)
                if family not in registered_in_file:
                    registered_in_file.append(family)

        for obj in vars(module).values():
            if (
                isinstance(obj, type)
                and obj is not Tagger
                and issubclass(obj, Tagger)
                and obj.__module__ == module.__name__
            ):
                family = getattr(obj, "family", None)
                if isinstance(family, str) and family.strip():
                    register_backend(family, obj, overwrite=True)
                    if family not in registered_in_file:
                        registered_in_file.append(family)

        if not registered_in_file:
            raise ValueError(
                f"Custom backend file '{py_file}' registered no backends. "
                "Call register_backend(), define BACKENDS = {...}, or set Tagger.family."
            )
        loaded.extend(registered_in_file)

    return loaded


def build_tagger(spec: ModelSpec) -> Tagger:
    try:
        backend_cls = _FAMILY_BACKENDS[spec.family]
    except KeyError:
        raise ValueError(f"No backend for family '{spec.family}'")
    return backend_cls(spec)


__all__ = [
    "Tagger",
    "build_tagger",
    "register_backend",
    "unregister_backend",
    "registered_families",
    "load_custom_backends",
]

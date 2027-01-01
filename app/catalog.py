"""Model catalog: parses models.yaml into ModelSpec objects.

The catalog is the single source of truth for which models exist and how to run
them. It is also what the ``GET /models`` endpoint exposes to the frontend, so
new models can be surfaced without a frontend redeploy.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import yaml

ALLOWED_THRESHOLD_CATEGORIES = frozenset({"copyright", "artist", "meta", "rating"})
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def __getattr__(name: str):
    if name == "VALID_FAMILIES":
        # Lazy lookup keeps app.backends as the single source of truth without
        # creating an import cycle (app.backends imports ModelSpec from here).
        from app.backends import registered_families

        return registered_families()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    description: str
    # Display heading the frontend groups this model under (e.g. "wdtagger").
    # Falls back to ``label`` when omitted so the picker is never headingless.
    group: str
    family: str
    repo: str
    model_name: str
    gated: bool
    recommended: bool
    default: bool
    default_threshold: float
    default_character_threshold: float
    default_thresholds: Dict[str, float] = field(default_factory=dict)
    # Optional backend-specific metadata (not exposed via /models or openapi.json).
    options: Dict[str, Any] = field(default_factory=dict)


class Catalog:
    """Holds the enabled models keyed by id."""

    def __init__(self, specs: List[ModelSpec]):
        self._specs: Dict[str, ModelSpec] = {spec.id: spec for spec in specs}

    @property
    def specs(self) -> List[ModelSpec]:
        return list(self._specs.values())

    def get(self, model_id: str) -> Optional[ModelSpec]:
        return self._specs.get(model_id)

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._specs

    def default_model_id(self, family: Optional[str] = None) -> Optional[str]:
        """First enabled model, optionally restricted to a family."""
        for spec in self._specs.values():
            if family is None or spec.family == family:
                return spec.id
        return None


def _validate_threshold(value: Any, field_name: str, model_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Model '{model_id}' field '{field_name}' must be a number in [0.0, 1.0], got {value!r}"
        )
    num = float(value)
    if not math.isfinite(num) or not (0.0 <= num <= 1.0):
        raise ValueError(
            f"Model '{model_id}' field '{field_name}' must be between 0.0 and 1.0, got {num}"
        )
    return num


def _parse_spec(
    raw: dict,
    *,
    valid_families: Optional[Collection[str]] = None,
    default_enabled: bool = False,
) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"Model catalog entry must be a mapping, got {type(raw).__name__}")

    model_id = raw.get("id")
    if not isinstance(model_id, str) or not MODEL_ID_RE.match(model_id):
        raise ValueError(
            f"Invalid model id {model_id!r}; expected lowercase slug matching {MODEL_ID_RE.pattern}"
        )

    repo = raw.get("repo")
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError(f"Model '{model_id}' must define a non-empty 'repo'")

    if valid_families is None:
        from app.backends import registered_families

        valid_families = registered_families()

    family = raw.get("family")
    if not isinstance(family, str) or family not in valid_families:
        raise ValueError(
            f"Model '{model_id}' has unknown family '{family}' "
            f"(expected one of {sorted(valid_families)})"
        )

    default_threshold = _validate_threshold(
        raw.get("default_threshold", 0.35), "default_threshold", model_id
    )
    default_character_threshold = _validate_threshold(
        raw.get("default_character_threshold", 0.85),
        "default_character_threshold",
        model_id,
    )

    raw_thresholds = raw.get("default_thresholds")
    if raw_thresholds is None:
        raw_thresholds = {}
    if not isinstance(raw_thresholds, dict):
        raise ValueError(
            f"Model '{model_id}' field 'default_thresholds' must be a mapping"
        )
    default_thresholds: Dict[str, float] = {}
    for category, value in raw_thresholds.items():
        if category not in ALLOWED_THRESHOLD_CATEGORIES:
            raise ValueError(
                f"Model '{model_id}' has unknown category '{category}' in default_thresholds "
                f"(expected one of {sorted(ALLOWED_THRESHOLD_CATEGORIES)})"
            )
        default_thresholds[category] = _validate_threshold(
            value, f"default_thresholds.{category}", model_id
        )

    raw_options = raw.get("options")
    if raw_options is None:
        raw_options = {}
    if not isinstance(raw_options, dict):
        raise ValueError(f"Model '{model_id}' field 'options' must be a mapping")

    return ModelSpec(
        id=model_id,
        label=raw.get("label", model_id),
        description=raw.get("description", ""),
        group=raw.get("group") or raw.get("label", model_id),
        family=family,
        repo=repo.strip(),
        model_name=raw.get("model_name", "") or "",
        gated=bool(raw.get("gated", False)),
        recommended=bool(raw.get("recommended", False)),
        default=bool(raw.get("default", default_enabled)),
        default_threshold=default_threshold,
        default_character_threshold=default_character_threshold,
        default_thresholds=default_thresholds,
        options=dict(raw_options),
    )


def _expand_catalog_paths(paths: Sequence[Path]) -> List[Path]:
    expanded: List[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Extra catalog path does not exist: {path}")
        if path.is_dir():
            files = sorted(
                f
                for f in path.iterdir()
                if f.is_file() and f.suffix.lower() in {".yaml", ".yml"}
            )
            expanded.extend(files)
        else:
            expanded.append(path)
    return expanded


def _load_raw_models(yaml_path: Path) -> List[dict]:
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, dict):
        raise ValueError(f"Catalog file '{yaml_path}' must contain a top-level YAML mapping")
    entries = data.get("models", [])
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise ValueError(f"Catalog file '{yaml_path}' field 'models' must be a list")

    seen_ids = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Catalog file '{yaml_path}' has a non-mapping model entry")
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not MODEL_ID_RE.match(model_id):
            raise ValueError(
                f"Invalid model id {model_id!r} in '{yaml_path}'; "
                f"expected lowercase slug matching {MODEL_ID_RE.pattern}"
            )
        if model_id in seen_ids:
            raise ValueError(f"Duplicate model id '{model_id}' in '{yaml_path}'")
        seen_ids.add(model_id)
    return entries


def _merge_model_entries(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if (
            key in {"default_thresholds", "options"}
            and isinstance(merged.get(key), dict)
            and isinstance(value, dict)
        ):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def load_catalog(
    path: Path,
    enabled_ids: Optional[List[str]] = None,
    *,
    extra_paths: Optional[Sequence[Path]] = None,
    valid_families: Optional[Collection[str]] = None,
    include_disabled: bool = False,
) -> Catalog:
    """Load models.yaml (plus optional extra YAML overlays) and filter enabled models.

    If ``enabled_ids`` is empty/None, models with ``default: true`` are enabled.
    New entries introduced via ``extra_paths`` default to ``default: true`` unless
    they explicitly set ``default: false``.
    """
    if valid_families is None:
        from app.backends import registered_families

        valid_families = registered_families()

    raw_by_id: Dict[str, Tuple[dict, bool]] = {}
    for entry in _load_raw_models(Path(path)):
        raw_by_id[entry["id"]] = (dict(entry), False)

    for extra_file in _expand_catalog_paths(extra_paths or ()):
        for entry in _load_raw_models(extra_file):
            model_id = entry["id"]
            if model_id in raw_by_id:
                base_entry, base_default_enabled = raw_by_id[model_id]
                raw_by_id[model_id] = (
                    _merge_model_entries(base_entry, entry),
                    base_default_enabled,
                )
            else:
                raw_by_id[model_id] = (dict(entry), True)

    all_specs = [
        _parse_spec(raw, valid_families=valid_families, default_enabled=default_enabled)
        for raw, default_enabled in raw_by_id.values()
    ]

    if include_disabled:
        selected = all_specs
    elif enabled_ids:
        wanted = set(enabled_ids)
        unknown = wanted - {s.id for s in all_specs}
        if unknown:
            raise ValueError(f"ENABLED_MODELS references unknown model ids: {sorted(unknown)}")
        selected = [s for s in all_specs if s.id in wanted]
    else:
        selected = [s for s in all_specs if s.default]

    if not selected:
        raise ValueError("No models enabled - check models.yaml and ENABLED_MODELS")
    return Catalog(selected)

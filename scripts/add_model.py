"""Add a model to app/models.yaml and optionally scaffold a new backend family.

Existing backend example:
    python scripts/add_model.py ^
      --id wd-vit-large-v3 --group wdtagger --label "ViT Large" ^
      --description "vit v3 tagger" --family wd14 ^
      --repo SmilingWolf/wd-vit-large-tagger-v3 --model-name ViT_Large

New backend family example:
    python scripts/add_model.py ^
      --id mymodel-v1 --group mymodel --label "v1" ^
      --description "custom tagger" --family mymodel ^
      --repo owner/mymodel-v1 --new-family
"""

import argparse
import ast
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.backends import registered_families
from app.catalog import ALLOWED_THRESHOLD_CATEGORIES, MODEL_ID_RE, load_catalog

_FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _class_name_for_family(family: str) -> str:
    parts = [part.capitalize() for part in family.split("_") if part]
    base = "".join(parts)
    if not base.endswith("Tagger"):
        base += "Tagger"
    return base


def _validate_threshold(value: float, name: str) -> float:
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}")
    return float(value)


def _parse_category_thresholds(items: List[str]) -> Dict[str, float]:
    parsed: Dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --threshold-category {item!r}; expected KEY=FLOAT")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if key not in ALLOWED_THRESHOLD_CATEGORIES:
            raise ValueError(
                f"Unknown threshold category {key!r}; expected one of {sorted(ALLOWED_THRESHOLD_CATEGORIES)}"
            )
        try:
            val = float(raw_val.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid threshold float in {item!r}") from exc
        parsed[key] = _validate_threshold(val, f"default_thresholds.{key}")
    return parsed


def _yaml_scalar(value: str) -> str:
    if value == "":
        return '""'
    if re.search(r"[:#\[\]{}&*!|>'\"%@`]", value) or value.strip() != value:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def format_yaml_entry(
    *,
    model_id: str,
    group: str,
    label: str,
    description: str,
    family: str,
    repo: str,
    model_name: str = "",
    gated: bool = False,
    recommended: bool = False,
    default: bool = True,
    default_threshold: float = 0.35,
    default_character_threshold: float = 0.85,
    default_thresholds: Optional[Dict[str, float]] = None,
) -> str:
    lines = [
        f"  - id: {model_id}",
        f"    group: {_yaml_scalar(group)}",
        f"    label: {_yaml_scalar(label)}",
        f"    description: {_yaml_scalar(description)}",
        f"    family: {family}",
        f"    repo: {_yaml_scalar(repo)}",
    ]
    if model_name:
        lines.append(f"    model_name: {_yaml_scalar(model_name)}")
    lines.extend(
        [
            f"    gated: {'true' if gated else 'false'}",
            f"    recommended: {'true' if recommended else 'false'}",
            f"    default: {'true' if default else 'false'}",
            f"    default_threshold: {default_threshold}",
            f"    default_character_threshold: {default_character_threshold}",
        ]
    )
    if default_thresholds:
        lines.append("    default_thresholds:")
        for key, val in default_thresholds.items():
            lines.append(f"      {key}: {val}")
    return "\n".join(lines) + "\n"


def render_backend_module(family: str, class_name: str) -> str:
    return f'''"""Custom backend for the '{family}' model family."""

from PIL import Image

from app.config import settings

from .base import TagResult, Tagger


class {class_name}(Tagger):
    """Tagger backend for '{family}' models."""

    def __init__(self, spec):
        super().__init__(spec)
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        if self._loaded:
            return

        # TODO: Lazy-import heavy runtime dependencies (onnxruntime, torch, timm,
        # huggingface_hub) inside load() so unit tests and startup stay fast.
        # Respect settings.hf_token and settings.resolve_device().
        self._device = settings.resolve_device()
        raise NotImplementedError(
            f"Implement {class_name}.load() for repo '{{self.spec.repo}}'"
        )

    def _tag_one(
        self, image: Image.Image, general_threshold: float, character_threshold: float
    ) -> TagResult:
        # TODO: Run preprocessing and model inference here.
        # Filter general >= general_threshold and character >= character_threshold.
        # Leave copyright, artist, meta, and rating unfiltered so Tagger.tag()
        # applies default_thresholds and per-request query parameter overrides.
        raise NotImplementedError(f"Implement {class_name}._tag_one()")

    def unload(self) -> None:
        self._model = None
        self._loaded = False
'''


def render_test_module(family: str, class_name: str, model_id: str, group: str) -> str:
    return f'''"""Offline tests for the '{family}' backend: python -m unittest discover -s tests."""

import io
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image

from app.backends import build_tagger
from app.backends.base import TagResult
from app.catalog import load_catalog
from app.config import settings
from app.main import create_app

MODEL_ID = {model_id!r}


class {class_name}UnitTests(unittest.TestCase):
    def test_catalog_builds_backend(self):
        spec = load_catalog(settings.catalog_path, [MODEL_ID], include_disabled=True).specs[0]
        tagger = build_tagger(spec)
        self.assertEqual(tagger.spec.family, {family!r})
        self.assertFalse(tagger.loaded)


class {class_name}ApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = TestClient(self.app)
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        self.png = buf.getvalue()

    def test_discovery_and_mocked_interrogate(self):
        models = {{m["id"]: m for m in self.client.get("/models").json()["models"]}}
        if MODEL_ID in models:
            self.assertEqual(models[MODEL_ID]["group"], {group!r})
            self.assertEqual(models[MODEL_ID]["family"], {family!r})

        tagger = self.app.state.manager.get(MODEL_ID)
        tagger._loaded = True
        tagger._tag_one = Mock(
            return_value=TagResult(
                general={{"1girl": 0.95}},
                character={{}},
                rating={{"general": 0.99}},
            )
        )
        response = self.client.post(
            "/interrogate",
            params={{"model": MODEL_ID}},
            files={{"file": ("image.png", self.png, "image/png")}},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["tags"], {{"1girl": 0.95}})


if __name__ == "__main__":
    unittest.main()
'''


def update_backends_init_source(source: str, family: str, class_name: str) -> str:
    """Insert relative import and _FAMILY_BACKENDS entry into app/backends/__init__.py."""
    import_line = f"from .{family} import {class_name}"
    lines = source.splitlines(keepends=True)

    if import_line not in source:
        rel_indices = [
            idx for idx, line in enumerate(lines) if re.match(r"^from \.[a-z0-9_]+ import ", line)
        ]
        if not rel_indices:
            raise ValueError("Could not locate relative backend imports in app/backends/__init__.py")
        insert_idx = rel_indices[-1] + 1
        for idx in rel_indices:
            if import_line < lines[idx].strip():
                insert_idx = idx
                break
        lines.insert(insert_idx, import_line + "\n")

    updated = "".join(lines)
    entry_line = f'    "{family}": {class_name},\n'
    marker_match = re.search(r"(_FAMILY_BACKENDS\s*:\s*Dict\[.*?\]\s*=\s*\{.*?\n)(\})", updated, re.DOTALL)
    if not marker_match:
        marker_match = re.search(r"(_FAMILY_BACKENDS\s*=\s*\{.*?\n)(\})", updated, re.DOTALL)
    if not marker_match:
        raise ValueError("Could not locate _FAMILY_BACKENDS mapping in app/backends/__init__.py")

    if f'"{family}"' not in marker_match.group(1):
        updated = (
            updated[: marker_match.start(2)]
            + entry_line
            + updated[marker_match.start(2) :]
        )

    ast.parse(updated)
    return updated


def add_model(
    *,
    model_id: str,
    group: str,
    label: str,
    description: str,
    family: str,
    repo: str,
    model_name: str = "",
    default_threshold: float = 0.35,
    default_character_threshold: float = 0.85,
    default_thresholds: Optional[Dict[str, float]] = None,
    gated: bool = False,
    recommended: bool = False,
    default: bool = True,
    new_family: bool = False,
    root: Path = ROOT,
    catalog_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Path]:
    if not MODEL_ID_RE.match(model_id):
        raise ValueError(f"Invalid model id {model_id!r}; expected {MODEL_ID_RE.pattern}")
    if not _FAMILY_RE.match(family):
        raise ValueError(f"Invalid family {family!r}; expected lowercase ^[a-z][a-z0-9_]*$")
    if not repo.strip():
        raise ValueError("--repo must not be empty")

    _validate_threshold(default_threshold, "default_threshold")
    _validate_threshold(default_character_threshold, "default_character_threshold")
    for k, v in (default_thresholds or {}).items():
        if k not in ALLOWED_THRESHOLD_CATEGORIES:
            raise ValueError(f"Invalid threshold category {k!r}")
        _validate_threshold(v, f"default_thresholds.{k}")

    target_root = Path(root)
    target_catalog = Path(catalog_path) if catalog_path else (target_root / "app" / "models.yaml")
    if not target_catalog.exists():
        raise FileNotFoundError(f"Catalog file not found: {target_catalog}")

    init_path = target_root / "app" / "backends" / "__init__.py"
    init_source = init_path.read_text(encoding="utf-8")
    known_families = set(registered_families()) | set(
        re.findall(r'^\s+"([a-z][a-z0-9_]*)"\s*:', init_source, re.MULTILINE)
    )

    existing_catalog = load_catalog(
        target_catalog,
        valid_families=known_families,
        include_disabled=True,
    )
    if model_id in existing_catalog:
        raise ValueError(f"Model id '{model_id}' already exists in {target_catalog}")

    backend_path = target_root / "app" / "backends" / f"{family}.py"
    test_path = target_root / "tests" / f"test_{family}.py"
    planned: Dict[str, Path] = {"catalog": target_catalog}

    if new_family:
        if family in known_families or backend_path.exists():
            raise ValueError(f"Backend family '{family}' already exists")
        class_name = _class_name_for_family(family)
        backend_content = render_backend_module(family, class_name)
        updated_init = update_backends_init_source(init_source, family, class_name)
        test_content = render_test_module(family, class_name, model_id, group)
        ast.parse(backend_content)
        ast.parse(test_content)
        planned["backend"] = backend_path
        planned["backends_init"] = init_path
        if not test_path.exists():
            planned["test"] = test_path
    else:
        if family not in known_families:
            raise ValueError(
                f"Unknown family '{family}'. Pass --new-family to scaffold a backend, "
                f"or pick one of {sorted(known_families)}"
            )

    yaml_block = format_yaml_entry(
        model_id=model_id,
        group=group,
        label=label,
        description=description,
        family=family,
        repo=repo,
        model_name=model_name,
        gated=gated,
        recommended=recommended,
        default=default,
        default_threshold=default_threshold,
        default_character_threshold=default_character_threshold,
        default_thresholds=default_thresholds,
    )

    current_yaml = target_catalog.read_text(encoding="utf-8")
    separator = "" if current_yaml.endswith("\n\n") else ("\n" if current_yaml.endswith("\n") else "\n\n")
    new_yaml = current_yaml + separator + yaml_block

    if dry_run:
        print(f"[dry-run] Would append to {target_catalog}:\n{yaml_block}")
        if new_family:
            print(f"[dry-run] Would create {backend_path} ({_class_name_for_family(family)})")
            print(f"[dry-run] Would update {init_path}")
            if "test" in planned:
                print(f"[dry-run] Would create {test_path}")
        return planned

    target_catalog.write_text(new_yaml, encoding="utf-8")
    if new_family:
        backend_path.parent.mkdir(parents=True, exist_ok=True)
        backend_path.write_text(backend_content, encoding="utf-8")
        init_path.write_text(updated_init, encoding="utf-8")
        if "test" in planned:
            test_path.parent.mkdir(parents=True, exist_ok=True)
            test_path.write_text(test_content, encoding="utf-8")

    return planned


def main() -> int:
    parser = argparse.ArgumentParser(description="Add a model to models.yaml (and optionally scaffold a backend).")
    parser.add_argument("--id", required=True, dest="model_id", help="Stable lowercase model id")
    parser.add_argument("--group", required=True, help="Display group key (e.g. wdtagger, animetimm, camie, oppaioracle)")
    parser.add_argument("--label", required=True, help="Short architecture/model name")
    parser.add_argument("--description", required=True, help="Short one-line subtitle")
    parser.add_argument("--family", required=True, help="Backend family name (lowercase_underscores)")
    parser.add_argument("--repo", required=True, help="Hugging Face repo id (owner/name)")
    parser.add_argument("--model-name", default="", help="Optional model_name argument used by imgutils backends")
    parser.add_argument("--default-threshold", type=float, default=0.35)
    parser.add_argument("--default-character-threshold", type=float, default=0.85)
    parser.add_argument(
        "--threshold-category",
        action="append",
        default=[],
        help="Optional per-category cutoff KEY=FLOAT (copyright, artist, meta, rating)",
    )
    parser.add_argument("--gated", action="store_true", help="Mark model as gated (requires HF_TOKEN)")
    parser.add_argument("--recommended", action="store_true", help="Mark model as recommended")
    parser.add_argument("--disabled", action="store_true", help="Set default: false in models.yaml")
    parser.add_argument("--new-family", action="store_true", help="Scaffold a new backend module and test")
    parser.add_argument("--catalog", type=Path, default=None, help="Override path to models.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")
    args = parser.parse_args()

    try:
        cat_thresholds = _parse_category_thresholds(args.threshold_category)
        written = add_model(
            model_id=args.model_id,
            group=args.group,
            label=args.label,
            description=args.description,
            family=args.family,
            repo=args.repo,
            model_name=args.model_name,
            default_threshold=args.default_threshold,
            default_character_threshold=args.default_character_threshold,
            default_thresholds=cat_thresholds,
            gated=args.gated,
            recommended=args.recommended,
            default=not args.disabled,
            new_family=args.new_family,
            root=args.root,
            catalog_path=args.catalog,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not args.dry_run:
        print(f"Updated catalog: {written['catalog']}")
        if "backend" in written:
            print(f"Created backend: {written['backend']}")
        if "backends_init" in written:
            print(f"Updated registry: {written['backends_init']}")
        if "test" in written:
            print(f"Created test:    {written['test']}")
        print("\nNext steps:")
        if args.new_family:
            print(f"  1. Implement load(), _tag_one(), and unload() in {written['backend']}")
            print(f"  2. Finish offline tests in {written.get('test', 'tests/')}")
        print("  - python scripts/validate_catalog.py --check-version-sync")
        print("  - python -m unittest discover -s tests -v")
        print(f"  - python scripts/smoke_test_model.py --model {args.model_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Validate models.yaml, backend wiring, alias targets, and release version sync.

Run offline before opening a PR (also run by CI):
    python scripts/validate_catalog.py --check-version-sync

Optional Hugging Face repo check (hits the network; do not run in CI):
    python scripts/validate_catalog.py --check-hf
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.backends import build_tagger, load_custom_backends
from app.catalog import load_catalog
from app.config import settings
from app.routers.interrogate import ALIASES

DEFAULT_CATALOG = ROOT / "app" / "models.yaml"
_VERSION_RE = re.compile(r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE)
_K8S_IMAGE_RE = re.compile(r"image:\s*ghcr\.io/mchaker/localtagger:([^\s#]+)")

_EXPECTED_HF_FILES: Dict[str, Sequence[str]] = {
    "pixai_onnx": ("model.onnx", "tags.json"),
    "oppaioracle": ("model.onnx", "selected_tags.csv"),
    "animetimm": ("model.safetensors", "config.json", "preprocess.json", "selected_tags.csv"),
    "wd14_st": ("model.safetensors", "config.json", "selected_tags.csv"),
}


def check_version_sync(root: Path = ROOT) -> List[str]:
    """Verify app/__init__.py __version__ matches k8s/deployment.yaml image tag."""
    errors: List[str] = []
    init_path = Path(root) / "app" / "__init__.py"
    k8s_path = Path(root) / "k8s" / "deployment.yaml"

    init_match = _VERSION_RE.search(init_path.read_text(encoding="utf-8"))
    if not init_match:
        errors.append(f"Could not find __version__ in {init_path}")
        return errors
    app_version = init_match.group(1)

    k8s_match = _K8S_IMAGE_RE.search(k8s_path.read_text(encoding="utf-8"))
    if not k8s_match:
        errors.append(f"Could not find ghcr.io/mchaker/localtagger image tag in {k8s_path}")
        return errors
    k8s_version = k8s_match.group(1)

    if app_version != k8s_version:
        errors.append(
            f"Version mismatch: app/__init__.py has '{app_version}' but "
            f"k8s/deployment.yaml pins '{k8s_version}'. Run `python scripts/bump_version.py {app_version}`."
        )
    return errors


def validate_catalog(
    catalog_path: Path = DEFAULT_CATALOG,
    *,
    extra_paths: Sequence[Path] = (),
    custom_backends_dir: Optional[Path] = None,
    check_aliases: bool = True,
    check_hf: bool = False,
) -> List[str]:
    """Validate catalog YAML, backend construction, aliases, and optionally HF repos."""
    errors: List[str] = []

    if custom_backends_dir is not None:
        try:
            load_custom_backends(custom_backends_dir)
        except Exception as exc:
            return [f"Custom backends load error: {exc}"]

    try:
        catalog = load_catalog(
            catalog_path,
            extra_paths=extra_paths,
            include_disabled=True,
        )
    except Exception as exc:
        return [f"Catalog load error: {exc}"]

    for spec in catalog.specs:
        if not spec.label.strip():
            errors.append(f"Model '{spec.id}': label must not be empty")
        if not spec.group.strip():
            errors.append(f"Model '{spec.id}': group must not be empty")
        if not spec.description.strip():
            errors.append(f"Model '{spec.id}': description must not be empty")
        try:
            build_tagger(spec)
        except Exception as exc:
            errors.append(f"Model '{spec.id}' (family={spec.family}): build_tagger failed: {exc}")

    if check_aliases:
        for alias, target_id in ALIASES.items():
            if target_id not in catalog:
                errors.append(
                    f"Legacy route alias '/interrogate/{alias}' points to missing model '{target_id}'"
                )

    if check_hf:
        from huggingface_hub import HfApi

        api = HfApi(token=settings.hf_token)
        for spec in catalog.specs:
            try:
                info = api.model_info(spec.repo, files_metadata=False, token=settings.hf_token)
            except Exception as exc:
                errors.append(f"HF check failed for '{spec.id}' ({spec.repo}): {exc}")
                continue
            remote_gated = bool(getattr(info, "gated", False))
            if remote_gated != spec.gated:
                errors.append(
                    f"Model '{spec.id}' ({spec.repo}): catalog gated={spec.gated} "
                    f"does not match Hugging Face gated={remote_gated}"
                )
            siblings = {s.rfilename for s in (getattr(info, "siblings", None) or [])}
            expected = _EXPECTED_HF_FILES.get(spec.family, ())
            missing = [fname for fname in expected if fname not in siblings]
            if missing:
                errors.append(
                    f"Model '{spec.id}' ({spec.repo}): missing expected files for family "
                    f"'{spec.family}': {', '.join(missing)}"
                )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate localtagger model catalog and metadata.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG, help="Path to models.yaml")
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[],
        help="Extra catalog YAML file or directory (repeatable)",
    )
    parser.add_argument(
        "--custom-backends",
        type=Path,
        default=None,
        help="Directory containing custom backend *.py files",
    )
    parser.add_argument(
        "--no-alias-check",
        action="store_true",
        help="Skip verifying app.routers.interrogate.ALIASES targets exist in catalog",
    )
    parser.add_argument(
        "--check-version-sync",
        action="store_true",
        help="Verify app/__init__.py __version__ matches k8s/deployment.yaml",
    )
    parser.add_argument(
        "--check-hf",
        action="store_true",
        help="Query Hugging Face Hub to verify repos, gated flags, and expected files",
    )
    args = parser.parse_args()

    errors = validate_catalog(
        args.catalog,
        extra_paths=args.extra,
        custom_backends_dir=args.custom_backends,
        check_aliases=not args.no_alias_check,
        check_hf=args.check_hf,
    )
    if args.check_version_sync:
        errors.extend(check_version_sync(ROOT))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    catalog = load_catalog(
        args.catalog,
        extra_paths=args.extra,
        include_disabled=True,
    )
    enabled_count = sum(1 for spec in catalog.specs if spec.default)
    print(
        f"Catalog OK ({len(catalog.specs)} models total, {enabled_count} enabled by default)."
    )
    if args.check_version_sync:
        print("Version sync OK (app/__init__.py matches k8s/deployment.yaml).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

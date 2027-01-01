"""Load and run a catalog model end-to-end as a quick live smoke test.

Honors CATALOG_PATH, EXTRA_MODELS_PATH, CUSTOM_BACKENDS_DIR, ENABLED_MODELS,
DEVICE, HF_HOME, HF_TOKEN, and HF_ENDPOINT.

Usage:
    python scripts/smoke_test_model.py --model wd-swinv2-v3
    python scripts/smoke_test_model.py --model oppaioracle-x1.1 --image sample.png
    python scripts/smoke_test_model.py --all --json
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.backends import load_custom_backends
from app.catalog import load_catalog
from app.config import settings
from app.formatting import format_tags
from app.manager import ModelManager


def _load_image(image_path: Optional[Path]) -> Image.Image:
    if image_path is None:
        return Image.new("RGB", (448, 448), (128, 128, 128))
    return Image.open(image_path).convert("RGB")


def smoke_test_one(
    manager: ModelManager,
    model_id: str,
    image: Image.Image,
    *,
    threshold: Optional[float] = None,
    character_threshold: Optional[float] = None,
    top_n: int = 10,
) -> Dict[str, Any]:
    tagger = manager.get(model_id)
    try:
        load_start = time.monotonic()
        tagger.ensure_loaded()
        load_seconds = time.monotonic() - load_start

        infer_start = time.monotonic()
        result = tagger.tag(
            [image],
            general_threshold=threshold,
            character_threshold=character_threshold,
        )[0]
        infer_seconds = time.monotonic() - infer_start
    finally:
        manager.unload(model_id)

    sorted_tags, tag_string = format_tags(result.merged())
    counts = {
        "general": len(result.general),
        "character": len(result.character),
        "copyright": len(result.copyright),
        "artist": len(result.artist),
        "meta": len(result.meta),
        "rating": len(result.rating),
    }
    return {
        "model": model_id,
        "family": tagger.spec.family,
        "load_seconds": round(load_seconds, 3),
        "infer_seconds": round(infer_seconds, 3),
        "counts": counts,
        "top_tags": list(sorted_tags.items())[:top_n],
        "rating": result.rating,
        "tag_string": tag_string,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test one or all localtagger models.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="Single model id to test")
    group.add_argument("--all", action="store_true", help="Test every enabled catalog model")
    parser.add_argument("--image", type=Path, default=None, help="Optional local image path")
    parser.add_argument("--threshold", type=float, default=None, help="Override general threshold")
    parser.add_argument(
        "--character-threshold", type=float, default=None, help="Override character threshold"
    )
    parser.add_argument("--top", type=int, default=10, help="Number of top tags to display")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    settings.apply_hf_env()
    if settings.custom_backends_dir is not None:
        load_custom_backends(settings.custom_backends_dir)

    catalog = load_catalog(
        settings.catalog_path,
        settings.enabled_models,
        extra_paths=settings.extra_models_paths,
        include_disabled=bool(args.model),
    )
    manager = ModelManager(catalog, preload_models=[])
    image = _load_image(args.image)
    target_ids: List[str] = [s.id for s in catalog.specs] if args.all else [args.model]

    reports: List[Dict[str, Any]] = []
    failures: List[str] = []
    for model_id in target_ids:
        try:
            report = smoke_test_one(
                manager,
                model_id,
                image,
                threshold=args.threshold,
                character_threshold=args.character_threshold,
                top_n=args.top,
            )
            reports.append(report)
            if not args.json:
                print(
                    f"[{report['model']}] family={report['family']} "
                    f"load={report['load_seconds']}s infer={report['infer_seconds']}s "
                    f"counts={report['counts']}"
                )
                top_preview = ", ".join(f"{name}:{score:.3f}" for name, score in report["top_tags"])
                print(f"  top: {top_preview or '(none)'}")
                print(f"  tag_string: {report['tag_string'][:160]}")
        except Exception as exc:
            failures.append(f"{model_id}: {exc}")
            print(f"ERROR [{model_id}]: {exc}", file=sys.stderr)

    if args.json:
        print(json.dumps({"results": reports, "failures": failures}, indent=2))

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

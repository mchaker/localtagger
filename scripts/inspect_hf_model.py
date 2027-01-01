"""Inspect a Hugging Face model repository and suggest a localtagger config.

Queries repository files, gated status, and license metadata, detects whether
an existing backend family matches the repository layout, and prints a ready-to-
use snippet for ``app/models.yaml`` or ``scripts/add_model.py``.

Usage:
    python scripts/inspect_hf_model.py SmilingWolf/wd-eva02-large-tagger-v3
    python scripts/inspect_hf_model.py owner/repo --json
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings


def _slugify_model_id(repo_id: str) -> str:
    name = repo_id.split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9.-]+", "-", name)
    slug = re.sub(r"-{2,}", "-", slug).strip(".-")
    return slug or "new-model"


def _default_label(repo_id: str) -> str:
    name = repo_id.split("/")[-1]
    return re.sub(r"[-_]+", " ", name).strip()


def detect_family(
    files: Sequence[str],
    *,
    repo_id: str = "",
    config_data: Optional[dict] = None,
) -> Tuple[Optional[str], str]:
    """Guess the matching localtagger backend family from a repo's file list."""
    file_set = set(files)
    basenames = {Path(f).name for f in files}
    has = lambda name: name in file_set or name in basenames  # noqa: E731
    repo_lower = repo_id.lower()

    if has("model.onnx") and has("tags.json"):
        return (
            "pixai_onnx",
            "Found model.onnx and tags.json (PixAI v1.0 ONNX export layout).",
        )

    if has("model.onnx") and has("selected_tags.csv"):
        if "oppaioracle" in repo_lower:
            return (
                "oppaioracle",
                "Found model.onnx and selected_tags.csv in an OppaiOracle repo.",
            )
        return (
            None,
            "Found model.onnx and selected_tags.csv. If supported by dghs-imgutils "
            "(get_wd14_tags), use family 'wd14' with model_name; otherwise check "
            "selected_tags.csv columns and ONNX inputs and scaffold a new backend "
            "with scripts/add_model.py --new-family.",
        )

    if (
        has("model.safetensors")
        and has("config.json")
        and has("preprocess.json")
        and has("selected_tags.csv")
    ):
        return (
            "animetimm",
            "Found model.safetensors, config.json, preprocess.json, and "
            "selected_tags.csv (animetimm timm layout).",
        )

    if has("model.safetensors") and has("config.json") and has("selected_tags.csv"):
        return (
            "wd14_st",
            "Found model.safetensors, config.json, and selected_tags.csv without "
            "preprocess.json (WD14 safetensors layout).",
        )

    has_auto_map = isinstance(config_data, dict) and "auto_map" in config_data
    has_modeling = any(re.match(r"^modeling_.*\.py$", Path(f).name) for f in files)
    if has_auto_map or has_modeling or has("tags_v0.2_metadata.json"):
        if "pixai" in repo_lower:
            return (
                "pixai_transformers",
                "Found custom Transformers pipeline files in a PixAI repository.",
            )
        return (
            None,
            "Found custom Transformers pipeline files (auto_map / modeling_*.py). "
            "Inspect the model card preprocessing and scaffold a new backend with "
            "scripts/add_model.py --new-family.",
        )

    return (
        None,
        "No built-in backend matches these repository files; scaffold a new "
        "backend family with scripts/add_model.py --new-family.",
    )


def _yaml_scalar(value: str) -> str:
    if value == "":
        return '""'
    if re.search(r"[:#\[\]{}&*!|>'\"%@`]", value) or value.strip() != value:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def suggest_yaml_entry(
    repo_id: str,
    *,
    family: Optional[str],
    gated: bool,
    model_id: Optional[str] = None,
    group: Optional[str] = None,
    label: Optional[str] = None,
    description: str = "",
) -> str:
    """Format a ready-to-paste models.yaml entry for the inspected repo."""
    resolved_id = model_id or _slugify_model_id(repo_id)
    resolved_label = label or _default_label(repo_id)
    resolved_group = group or (family if family in {"animetimm", "camie", "oppaioracle"} else "wdtagger")
    resolved_desc = description or "TODO - short model description"
    family_line = f"    family: {family}" if family else "    # family: <new_family>"
    gated_val = "true" if gated else "false"

    lines = [
        f"  - id: {resolved_id}",
        f"    group: {_yaml_scalar(resolved_group)}",
        f"    label: {_yaml_scalar(resolved_label)}",
        f"    description: {_yaml_scalar(resolved_desc)}",
        family_line,
        f"    repo: {_yaml_scalar(repo_id)}",
        f'    model_name: ""',
        f"    gated: {gated_val}",
        "    recommended: false",
        "    default: true",
        "    default_threshold: 0.35",
        "    default_character_threshold: 0.85",
    ]
    return "\n".join(lines)


def _format_size(size: Optional[int]) -> str:
    if size is None:
        return "?"
    if size < 1024:
        return f"{size} B"
    if size < 1024 ** 2:
        return f"{size / 1024:.1f} KiB"
    if size < 1024 ** 3:
        return f"{size / (1024 ** 2):.1f} MiB"
    return f"{size / (1024 ** 3):.2f} GiB"


def inspect_repo(
    repo_id: str,
    *,
    model_id: Optional[str] = None,
    group: Optional[str] = None,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    settings.apply_hf_env()
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=settings.hf_token)
    info = api.model_info(repo_id, files_metadata=True, token=settings.hf_token)
    siblings = getattr(info, "siblings", None) or []
    files = [{"path": s.rfilename, "size": getattr(s, "size", None)} for s in siblings]
    file_names = [f["path"] for f in files]

    config_data = None
    if "config.json" in file_names:
        try:
            cfg_path = hf_hub_download(
                repo_id=repo_id, filename="config.json", token=settings.hf_token
            )
            config_data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception:
            config_data = None

    gated = bool(getattr(info, "gated", False))
    card_data = getattr(info, "card_data", None)
    license_name = getattr(card_data, "license", None) if card_data else None
    family, reason = detect_family(file_names, repo_id=repo_id, config_data=config_data)
    yaml_snippet = suggest_yaml_entry(
        repo_id,
        family=family,
        gated=gated,
        model_id=model_id,
        group=group,
        label=label,
    )
    resolved_id = model_id or _slugify_model_id(repo_id)
    resolved_label = label or _default_label(repo_id)
    resolved_group = group or (family if family in {"animetimm", "camie", "oppaioracle"} else "wdtagger")

    next_flags = [
        f"--id {resolved_id}",
        f"--group {resolved_group}",
        f'--label "{resolved_label}"',
        '--description "TODO"',
        f"--family {family or '<new_family>'}",
        f"--repo {repo_id}",
    ]
    if gated:
        next_flags.append("--gated")
    if family is None:
        next_flags.append("--new-family")
    next_command = "python scripts/add_model.py " + " ".join(next_flags)

    return {
        "repo": repo_id,
        "gated": gated,
        "license": license_name,
        "files": files,
        "detected_family": family,
        "detection_reason": reason,
        "yaml_snippet": yaml_snippet,
        "next_command": next_command,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a Hugging Face tagger repository.")
    parser.add_argument("repo_id", help="Hugging Face repo id (e.g. SmilingWolf/wd-eva02-large-tagger-v3)")
    parser.add_argument("--id", dest="model_id", default=None, help="Suggested catalog model id")
    parser.add_argument("--group", default=None, help="Suggested catalog group key")
    parser.add_argument("--label", default=None, help="Suggested catalog label")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    try:
        report = inspect_repo(
            args.repo_id,
            model_id=args.model_id,
            group=args.group,
            label=args.label,
        )
    except Exception as exc:
        print(f"ERROR: Could not inspect '{args.repo_id}': {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Repository: {report['repo']}")
    print(f"Gated:      {report['gated']}")
    print(f"License:    {report['license'] or 'unspecified (check repo LICENSE / README)'}")
    print(f"Family:     {report['detected_family'] or 'none (new backend needed)'}")
    print(f"Reason:     {report['detection_reason']}")
    print("\nFiles:")
    for item in report["files"]:
        print(f"  - {item['path']} ({_format_size(item['size'])})")
    print("\nSuggested app/models.yaml entry:")
    print(report["yaml_snippet"])
    print("\nNext step:")
    print(f"  {report['next_command']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

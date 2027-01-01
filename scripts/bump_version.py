"""Bump localtagger release version across app/__init__.py, k8s/deployment.yaml, and openapi.json.

Merging a PR with an updated __version__ to main automatically triggers
.github/workflows/docker-publish.yml to build, sign, publish the image, and
push the matching vX.Y.Z git tag.

Usage:
    python scripts/bump_version.py 2.3.3
    python scripts/bump_version.py --bump patch
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_INIT_VERSION_RE = re.compile(r'^(__version__\s*=\s*")([^"]+)(")', re.MULTILINE)
_K8S_IMAGE_RE = re.compile(r"(image:\s*ghcr\.io/mchaker/localtagger:)([^\s#]+)")


def read_current_version(root: Path = ROOT) -> str:
    init_path = Path(root) / "app" / "__init__.py"
    match = _INIT_VERSION_RE.search(init_path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"Could not find __version__ in {init_path}")
    return match.group(2)


def compute_next_version(current: str, *, explicit: Optional[str] = None, bump: Optional[str] = None) -> str:
    if explicit is not None:
        if not _SEMVER_RE.match(explicit):
            raise ValueError(f"Invalid version {explicit!r}; expected X.Y.Z")
        if explicit == current:
            raise ValueError(f"Target version '{explicit}' matches current version '{current}'")
        return explicit

    match = _SEMVER_RE.match(current)
    if not match:
        raise ValueError(f"Current version {current!r} is not X.Y.Z")
    major, minor, patch = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "major":
        return f"{major + 1}.0.0"
    raise ValueError("Provide an explicit X.Y.Z version or --bump patch|minor|major")


def bump_version(
    *,
    explicit: Optional[str] = None,
    bump: Optional[str] = None,
    root: Path = ROOT,
    skip_openapi: bool = False,
    dry_run: bool = False,
) -> str:
    target_root = Path(root)
    init_path = target_root / "app" / "__init__.py"
    k8s_path = target_root / "k8s" / "deployment.yaml"

    current = read_current_version(target_root)
    target = compute_next_version(current, explicit=explicit, bump=bump)

    init_text = init_path.read_text(encoding="utf-8")
    new_init_text, init_count = _INIT_VERSION_RE.subn(rf"\g<1>{target}\g<3>", init_text, count=1)
    if init_count != 1:
        raise ValueError(f"Failed to update __version__ in {init_path}")

    k8s_text = k8s_path.read_text(encoding="utf-8")
    new_k8s_text, k8s_count = _K8S_IMAGE_RE.subn(rf"\g<1>{target}", k8s_text, count=1)
    if k8s_count != 1:
        raise ValueError(f"Failed to find ghcr.io/mchaker/localtagger image tag in {k8s_path}")

    if dry_run:
        print(f"[dry-run] Would bump version: {current} -> {target}")
        print(f"[dry-run] Would update {init_path}")
        print(f"[dry-run] Would update {k8s_path}")
        if not skip_openapi:
            print("[dry-run] Would run scripts/export_openapi.py")
        return target

    init_path.write_text(new_init_text, encoding="utf-8")
    k8s_path.write_text(new_k8s_text, encoding="utf-8")

    if not skip_openapi:
        export_script = target_root / "scripts" / "export_openapi.py"
        subprocess.run([sys.executable, str(export_script)], cwd=str(target_root), check=True)

    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump release version in lockstep across the repo.")
    parser.add_argument("version", nargs="?", default=None, help="Explicit target version X.Y.Z")
    parser.add_argument(
        "--bump",
        choices=("patch", "minor", "major"),
        default=None,
        help="Increment semver component instead of specifying an explicit version",
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory")
    parser.add_argument("--skip-openapi", action="store_true", help="Skip regenerating openapi.json")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    args = parser.parse_args()

    if (args.version is None) == (args.bump is None):
        parser.error("Specify either an explicit VERSION or --bump patch|minor|major")

    try:
        current = read_current_version(args.root)
        target = bump_version(
            explicit=args.version,
            bump=args.bump,
            root=args.root,
            skip_openapi=args.skip_openapi,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not args.dry_run:
        print(f"Bumped version: {current} -> {target}")
        print("\nNext steps to release:")
        print(f"  1. git checkout -b release-{target}")
        print("  2. git add app/__init__.py k8s/deployment.yaml openapi.json")
        print(f'  3. git commit -m "Release {target}"')
        print("  4. Open a PR and merge to main (CI will publish the Docker image and tag v" + target + ").")
    return 0


if __name__ == "__main__":
    sys.exit(main())

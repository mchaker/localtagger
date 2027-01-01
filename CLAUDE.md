@AGENTS.md

Read and follow `AGENTS.md` for architecture invariants, adding models or backends, release steps, and verification commands.

Quick checks before committing:
- `python -m unittest discover -s tests -v`
- `python scripts/validate_catalog.py --check-version-sync`
- `python scripts/export_openapi.py --check`

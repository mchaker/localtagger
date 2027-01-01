# Contributing and Maintainer Handover

`localtagger` is handed over to the community. The original creator is no longer actively maintaining this repository; forks, pull requests, and new maintainers are welcome.

## Ownership and External Assets

- **This repository (`localtagger`)**: Apache/open-source codebase, `app/models.yaml`, CI workflows, Docker build, and Kubernetes manifests.
- **Third-party hosted weights and Spaces**:
  - The default `animetimm` entries in `app/models.yaml` currently point to public GPL-3.0 mirrors under `Mooshie/*` on Hugging Face. Those Hugging Face repositories and any external Space (`Mooshie/localtagger`) belong to a personal account outside this Git repository.
  - Future maintainers can mirror the upstream gated `animetimm/*` GPL-3.0 models into their own Hugging Face namespace at any time with `scripts/mirror_gated_models.py --target <your-namespace> --rewrite-catalog`, and can run their own Docker/Kubernetes/Hugging Face Space instance from this repo.
- **Frontend (`farterrogator`)**: Lives in its own repository and integrates strictly over HTTP via `openapi.json` and `GET /models`. Adding models here automatically surfaces in the frontend without redeploying the frontend.

## Local Development Setup

Python 3.10 matches the Docker image and GitHub Actions CI:

```bash
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

Start the server locally on port 8000:

```bash
python -m app.main
```

Run offline verification:

```bash
python -m unittest discover -s tests -v
python scripts/validate_catalog.py --check-version-sync
python scripts/export_openapi.py --check
```

## Adding a New Model

See [docs/adding-models.md](docs/adding-models.md) for the complete schema and custom backend guide. The short path:

1. Inspect the Hugging Face repository:
   ```bash
   python scripts/inspect_hf_model.py <owner/repo>
   ```
2. Check the repository's license and recommended thresholds.
3. Add the model using `scripts/add_model.py` (pass `--new-family` if a new inference backend is needed):
   ```bash
   python scripts/add_model.py \
     --id <id> --group <group> --label "<Label>" \
     --description "<short description>" --family <family> --repo <owner/repo>
   ```
4. Validate offline and smoke-test live inference:
   ```bash
   python scripts/validate_catalog.py --check-version-sync
   python -m unittest discover -s tests -v
   python scripts/smoke_test_model.py --model <id> --image test_image.png
   ```

## Self-Hosting Custom Models Without Forking

You do not need to fork or rebuild the Docker image just to add or disable models:

- **`EXTRA_MODELS_PATH`**: Comma-separated list of YAML files or directories. New model IDs are appended (enabled by default unless `default: false`). Existing model IDs merge fields onto the built-in entry (for example, `default: false` disables a built-in model, or you can override `default_threshold` or `repo`).
- **`CUSTOM_BACKENDS_DIR`**: Directory containing `*.py` files that define custom `Tagger` subclasses.

See [docs/adding-models.md](docs/adding-models.md) for concrete Docker and Kubernetes mount examples.

## API Contract (`openapi.json`)

Whenever a FastAPI route, parameter, or Pydantic schema changes:

```bash
python scripts/export_openapi.py
```

CI runs `scripts/export_openapi.py --check` and `scripts/openapi_breaking.py` on every PR. Removing routes, removing/retyping response fields, or adding newly required parameters will fail CI unless the PR carries the `breaking-api` label.

## Releasing a New Version

Releases are automated by `.github/workflows/docker-publish.yml`:

1. Bump the version in lockstep across `app/__init__.py`, `k8s/deployment.yaml`, and `openapi.json`:
   ```bash
   python scripts/bump_version.py X.Y.Z
   # or: python scripts/bump_version.py --bump patch
   ```
2. Open a PR with those changes and merge it to `main`.
3. On merge to `main`, CI builds, pushes, signs `ghcr.io/<owner>/<repo>:X.Y.Z` and `:X.Y`, and creates the git tag `vX.Y.Z`.

## Production Hosting Notes

- **Hugging Face Xet / slow downloads**: In some container environments, `HF_HUB_DISABLE_XET=1` prevents download stalls on `huggingface_hub`.
- **Warm critical models on boot**: Set `PRELOAD_MODELS=wd-eva02-canary-2026` (comma-separated IDs) to preload models in the background on startup without blocking `/health` or `/models`.
- **Concurrency & load timeouts**: Tune `LOAD_WORKERS` (default `2`), `INFERENCE_WORKERS` (default `4`), and `MODEL_LOAD_TIMEOUT` (default `180` seconds) based on VRAM, RAM, and network speed.
- **Offline containers**: Pre-warm a persistent `HF_HOME` volume with `python scripts/prefetch_models.py` and run with `HF_HUB_OFFLINE=1`.

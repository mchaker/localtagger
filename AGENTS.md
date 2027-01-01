# AGENTS.md - Guide for AI Agents Working in localtagger

`localtagger` is a FastAPI Danbooru image tagging and artist-similarity microservice (the backend for `farterrogator`). The original maintainer has handed the project over to community maintainers and self-hosters; changes should be self-contained, well-tested offline, and safe to merge via standard PRs.

## How this repo connects to `farterrogator`

- `localtagger` and `farterrogator` share ONLY the HTTP API defined by `openapi.json`.
- `farterrogator` discovers tagger models dynamically at runtime from `GET /models` using `id`, `group`, `label`, `description`, `family`, `recommended`, `gated`, `loaded`, `default_threshold`, `default_character_threshold`, and `default_thresholds`.
- Unknown `group` or `id` values fall back gracefully in the UI (`group` string as heading, `description` as subtitle). Adding a new model in `app/models.yaml` works in the frontend immediately with zero frontend changes.
- Optional i18n polish: if you introduce a brand-new `group` key in `localtagger`, contributors can later add `settings.backend.families.<group>` to the 12 locale files in `farterrogator`.
- CI runs `python scripts/export_openapi.py --check` and `python scripts/openapi_breaking.py` on every PR. Never break `openapi.json` without a `breaking-api` PR label and explicit reason.

## Repository layout

```
app/
  __init__.py                # __version__ (keep in sync with k8s/deployment.yaml)
  main.py                    # FastAPI app factory, custom backend loading, /health
  config.py                  # Env-driven Settings (HF_*, DEVICE, EXTRA_MODELS_PATH, CUSTOM_BACKENDS_DIR, pools)
  catalog.py                 # Parses models.yaml + EXTRA_MODELS_PATH overlays into ModelSpec
  deps.py                    # Async FastAPI state dependencies (must stay async def)
  manager.py                 # Dedicated load/inference ThreadPoolExecutors, load deduplication, preload
  formatting.py              # Tag formatting and hallucination confidence filtering
  image_utils.py             # Image decoding and URL downloading
  schemas.py                 # Pydantic response schemas (drives openapi.json)
  models.yaml                # Default built-in model catalog
  backends/
    __init__.py              # Single source of truth for _FAMILY_BACKENDS + plugin loader
    base.py                  # Tagger ABC, TagResult, shared secondary-category filtering
    wd14.py                  # ONNX WD14 via dghs-imgutils
    wd14_st.py               # Safetensors WD14 via timm
    pixai.py                 # ONNX PixAI v0.9 via dghs-imgutils
    pixai_onnx.py            # ONNX Runtime PixAI v1.0
    pixai_transformers.py    # Transformers pipeline fallback for PixAI
    camie.py                 # ONNX Camie v2 via dghs-imgutils
    animetimm.py             # Safetensors animetimm dbv4 via timm + preprocess.json
    oppaioracle.py           # ONNX Runtime OppaiOracle
    kaloscope.py             # Kaloscope 3.0 Preview artist-style classifier (DINOv3 ViT-B/16)
    dinov3/                  # Vendored DINOv3 backbone code for Kaloscope
  routers/
    catalog.py               # GET /models
    interrogate.py           # POST/GET /interrogate and legacy /interrogate/{alias}
    kaloscope.py             # POST /kaloscope/infer
scripts/
  inspect_hf_model.py        # Inspect a Hugging Face repo and suggest backend family + YAML
  add_model.py               # Append a model to models.yaml (and optionally --new-family scaffold)
  validate_catalog.py        # Validate YAML, backend wiring, aliases, and version sync
  smoke_test_model.py        # Live end-to-end load + inference smoke test
  bump_version.py            # Update app/__init__.py, k8s/deployment.yaml, and openapi.json together
  export_openapi.py          # Regenerate or --check openapi.json
  openapi_breaking.py        # Detect breaking API changes vs base openapi.json
  mirror_gated_models.py     # Mirror gated HF repos into your own ungated HF namespace
  prefetch_models.py         # Pre-warm HF_HOME cache for HF_HUB_OFFLINE=1 deployments
tests/                       # Offline unit tests (mocked weights/downloads; no network access)
k8s/                         # Kubernetes Deployment and Service manifests
docs/adding-models.md        # Detailed schema, preprocessing, and custom plugin reference
CONTRIBUTING.md              # Human contributor and maintainer handover guide
```

## Setup and verification commands

Match `.github/workflows/ci.yml` (Python 3.10 + CPU torch for local/CI tests):

```bash
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

Run these checks before finishing any PR:

```bash
python -m unittest discover -s tests -v
python scripts/validate_catalog.py --check-version-sync
python scripts/export_openapi.py --check
```

If you added or modified a model or backend, also run a live smoke test locally where Hugging Face access is available:

```bash
python scripts/smoke_test_model.py --model <model-id> --image test_image.png
```

## Built-in model families

| Family | Backend class | Runtime | HF files read | Categories returned |
| :--- | :--- | :--- | :--- | :--- |
| `wd14` | `WD14Tagger` | `dghs-imgutils` ONNX | Auto via `model_name` | `general`, `character`, `rating` |
| `wd14_st` | `WD14SafetensorsTagger` | PyTorch + `timm` | `config.json`, `model.safetensors`, `selected_tags.csv` | `general`, `character`, `rating` |
| `pixai` | `PixaiTagger` | `dghs-imgutils` ONNX | Auto via `model_name` | `general`, `character` |
| `pixai_onnx` | `PixaiOnnxTagger` | `onnxruntime` | `model.onnx`, `model.onnx.data`, `tags.json` | All 6 (`style` -> `artist`) |
| `pixai_transformers` | `PixaiTransformersTagger` | PyTorch + `transformers` | Transformers checkpoint (`trust_remote_code`) | All 6 (`style` -> `artist`) |
| `camie` | `CamieTagger` | `dghs-imgutils` ONNX | Auto via `model_name` | `general`, `character`, `rating` |
| `animetimm` | `AnimetimmTagger` | PyTorch + `timm` | `config.json`, `model.safetensors`, `preprocess.json`, `selected_tags.csv` | `general`, `character`, `rating` |
| `oppaioracle` | `OppaiOracleTagger` | `onnxruntime` | `model.onnx`, `selected_tags.csv` | All 6 (`gen:`, `char:`, etc.) |

Note on `default_thresholds`: `Tagger.tag()` applies `spec.default_thresholds` and per-request overrides for `copyright`, `artist`, `meta`, and `rating`.

## Agent playbooks

### Playbook 1: Add a model using an existing family

1. Inspect the Hugging Face repo (checks files, license, gated status, and suggests `family` + flags):
   ```bash
   python scripts/inspect_hf_model.py <owner/repo>
   ```
2. Check the model's license and upstream recommended thresholds in its repo README / model card.
3. Add the entry to `app/models.yaml` (never strip comments):
   ```bash
   python scripts/add_model.py \
     --id <slug> --group <group> --label "<Name>" \
     --description "<short description>" --family <family> --repo <owner/repo>
   ```
   Pass `--model-name`, `--default-threshold`, `--default-character-threshold`, `--threshold-category KEY=VAL`, `--gated`, or `--recommended` as needed.
4. Validate offline, run unit tests, and smoke-test live weights:
   ```bash
   python scripts/validate_catalog.py --check-version-sync
   python -m unittest discover -s tests -v
   python scripts/smoke_test_model.py --model <slug>
   ```

### Playbook 2: Add a new backend family

1. Scaffold the backend, registry entry, catalog entry, and test file:
   ```bash
   python scripts/add_model.py \
     --id <slug> --group <group> --label "<Name>" \
     --description "<short description>" --family <new_family> \
     --repo <owner/repo> --new-family
   ```
2. Implement `load()`, `_tag_one()`, and `unload()` in `app/backends/<new_family>.py` (see `docs/adding-models.md` for preprocessing and threshold rules).
3. Complete offline tests in `tests/test_<new_family>.py` by mocking `onnxruntime` / `huggingface_hub` / `torch` (see `tests/test_oppaioracle.py` and `tests/test_pixai.py`).
4. If the new backend needs a new Python package, add it to `requirements.txt`, check CUDA 12 compatibility in `Dockerfile`, and document any constraints.
5. Run `python -m unittest discover -s tests -v`, `python scripts/validate_catalog.py --check-version-sync`, `python scripts/export_openapi.py --check`, and `python scripts/smoke_test_model.py --model <slug>`.

### Playbook 3: Add custom models or backends without forking

Self-hosters can mount extra files and pass:
- `EXTRA_MODELS_PATH=/path/to/extra.yaml` (comma-separated files or directories; appends new models or merges overrides onto existing model IDs, e.g. `default: false` to disable a built-in model).
- `CUSTOM_BACKENDS_DIR=/path/to/backends` (directory of `*.py` files registering `Tagger` subclasses).

### Playbook 4: Cut a release

Do not bump versions inside normal feature/model PRs unless preparing a release PR:
1. Run `python scripts/bump_version.py X.Y.Z` (or `--bump patch|minor|major`), which updates `app/__init__.py`, `k8s/deployment.yaml`, and regenerates `openapi.json`.
2. Verify with `python scripts/validate_catalog.py --check-version-sync` and `python scripts/export_openapi.py --check`.
3. Open a PR and merge to `main`. `.github/workflows/docker-publish.yml` automatically builds, pushes, signs `ghcr.io/mchaker/localtagger:X.Y.Z` + `:X.Y`, and creates git tag `vX.Y.Z`.

## Architecture invariants and pitfalls

- **Single-source backend registry**: `app/backends/__init__.py` (`_FAMILY_BACKENDS`) is the only place built-in families are listed. `app/catalog.py` exposes `VALID_FAMILIES` lazily via module `__getattr__` to avoid import cycles.
- **Event loop isolation**: Keep `app/deps.py` dependencies `async def`. Never block the FastAPI/AnyIO thread pool during model loading or inference: always load through `await manager.ensure_loaded(model_id)` and run blocking inference or image downloads through `await manager.run_inference(...)`.
- **Secondary category thresholds**: In `_tag_one()`, filter `general` by `general_threshold` and `character` by `character_threshold`, but return `copyright`, `artist`, `meta`, and `rating` unfiltered. `Tagger.tag()` applies `default_thresholds` and request query overrides automatically so callers can lower cutoffs below defaults.
- **API contract stability**: `fastapi==0.142.2` and `pydantic==2.13.5` are pinned so `openapi.json` output stays deterministic. Do not expose internal fields (like `ModelSpec.options`) in `app/schemas.py` `ModelInfo` unless updating the contract intentionally. Use `typing.Literal[...]` for enum query parameters (`Query(..., enum=...)` was removed in newer FastAPI).
- **Docker CUDA 12 pins**: Keep `torch==2.2.2`, `torchvision==0.17.2`, `numpy<2.0`, and `onnxruntime-gpu==1.18.0` (CUDA 12 wheel reinstalled in `Dockerfile`) compatible.
- **Offline unit tests**: Unit tests in `tests/` must never download model weights or call the network. Mock `hf_hub_download`, `onnxruntime`, or model forward passes.
- **License awareness**: Always inspect the source repo license (e.g. GPL-3.0 vs non-commercial/educational-only like OppaiOracle) and note any restrictions in `app/models.yaml` and `README.md`.
- **Plain ASCII**: Keep repo docs, code comments, commits, and PR descriptions in plain ASCII without em dashes or AI attribution footers.

# LAN Image Interrogator

> **Maintenance & Handover Notice:** The original creator is no longer actively maintaining this repository. Community forks, pull requests, and new maintainers are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the maintainer handover guide, [AGENTS.md](AGENTS.md) for AI coding agent instructions, and [docs/adding-models.md](docs/adding-models.md) for adding models or custom backends.

A FastAPI microservice for tagging anime/illustration images with **Danbooru
tags** across multiple model families, designed for Kubernetes deployment with
GPU support. It is the backend for *Farterrogator*.

Inference is powered by [`dghs-imgutils`](https://dghs-imgutils.deepghs.org/)
(WD14 v3, Pixai v0.9 and Camie v2, ONNX) and
[`timm`](https://github.com/huggingface/pytorch-image-models)
(animetimm dbv4 and safetensors-only WD-family taggers, PyTorch/safetensors),
[PixAI v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) via an
[ONNX export](https://huggingface.co/noaione/pixai-tagger-v1.0-onnx) and
[OppaiOracle experimental-X1.1](https://huggingface.co/Grio43/OppaiOracle-experimental-X1.1)
(ONNX Runtime), plus the **Kaloscope 3.0 Preview** artist-style classifier (DINOv3 ViT-B/16, 44,129 artists).

## Features
-   **Multi-Model Tagging** — pick a model per request via `?model=<id>`. Models
    are grouped for the picker (`group` → `label`):
    -   **WD Tagger v3**: `wd-eva02-large-v3` (EVA02), `wd-swinv2-v3` (SwinV2),
        `wd-eva02-canary-2026` (EVA02 Canary), `pixai-v0.9` (Pixai v0.9),
        `pixai-v1.0` (PixAI v1.0).
    -   **Animetimm dbv4**: `animetimm-mobilenetv4` (MobileNetV4),
        `animetimm-swinv2-base` (SwinV2), `animetimm-caformer-b36` (CAFormer),
        `animetimm-eva02-large` (EVA02), `animetimm-convnextv2-huge` (ConvNeXt).
    -   **Camie v2**: `camie-v2` (Camie).
    -   **OppaiOracle**: `oppaioracle-x1.1` (X1.1).
-   **Config-driven model catalog** — add models by editing
    [`app/models.yaml`](app/models.yaml); no code changes needed.
-   **Model discovery** — `GET /models` lets the frontend list models without a
    backend redeploy.
-   **On-Demand Loading** — models load lazily on first use.
-   **Kaloscope artist classifier** — `POST /kaloscope/infer`.
-   **Kubernetes Ready** — health checks and GPU manifests included.

## Architecture

```
app/
  main.py            # FastAPI factory + entrypoint
  config.py          # env-driven Settings (HF cache/endpoint/token, device, enabled models)
  catalog.py         # parses models.yaml into the model registry
  models.yaml        # editable model catalog
  manager.py         # lazy model construction/loading
  formatting.py      # tag-string formatting + hallucination filter
  image_utils.py     # image loading helpers
  schemas.py         # pydantic response models
  backends/          # wd14, pixai, camie, animetimm, oppaioracle, kaloscope inference
  routers/           # interrogate, catalog (/models), kaloscope
```

## Configuration

All configuration is via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENABLED_MODELS` | models marked `default` in `models.yaml` | Comma-separated model ids to enable. |
| `PRELOAD_MODELS` | - | Comma-separated model ids to preload in the background on startup. |
| `EXTRA_MODELS_PATH` | - | Comma-separated extra YAML files or directories merged onto `models.yaml` (add/disable/override models without forking). |
| `CUSTOM_BACKENDS_DIR` | - | Directory of `*.py` custom `Tagger` backend plugins loaded at startup. |
| `HF_HOME` | `~/.cache/huggingface` | Where models are downloaded/cached. |
| `HF_ENDPOINT` | - | Point at a HuggingFace mirror for model hosting. |
| `HF_TOKEN` | - | Optional. Not required for any default model (default animetimm entries use public GPL-3.0 mirrors). Needed only if you add gated models to `models.yaml`. |
| `HF_HUB_OFFLINE` | - | Set to `1` to serve entirely from the cache and never contact HuggingFace (and never need a token). Requires all enabled models to be prefetched first. |
| `HF_HUB_DISABLE_XET` | - | Set to `1` in containers where Hugging Face Xet downloads stall. |
| `DEVICE` | `auto` | `cuda`, `cpu`, or `auto` (used by the PyTorch and ONNX backends). |
| `CATALOG_PATH` | `app/models.yaml` | Path to the model catalog file. |
| `LOAD_WORKERS` | `2` | Dedicated worker threads for model downloading and weight loading. |
| `INFERENCE_WORKERS` | `4` | Dedicated worker threads for blocking inference and URL fetching. |
| `MODEL_LOAD_TIMEOUT` | `180` | Seconds before an in-flight model load request returns HTTP 504 (the load continues in the background). |

> **Default animetimm mirrors:** Default `animetimm` entries in `app/models.yaml`
> point to public GPL-3.0 mirrors so no `HF_TOKEN` is required out of the box.
> If you add upstream gated repos (`gated: true`), accept their terms on
> Hugging Face and set `HF_TOKEN`, or mirror them with
> `scripts/mirror_gated_models.py`.

## Adding Models & Custom Backends

To add a model or backend to the repository, inspect the Hugging Face repo, add it, validate offline, and smoke-test it:

```bash
python scripts/inspect_hf_model.py <owner/repo>
python scripts/add_model.py --id <id> --group <group> --label "<Label>" --description "<desc>" --family <family> --repo <owner/repo>
python scripts/validate_catalog.py --check-version-sync
python scripts/smoke_test_model.py --model <id>
```

Pass `--new-family` to `scripts/add_model.py` when a new inference backend is needed, or use `EXTRA_MODELS_PATH` and `CUSTOM_BACKENDS_DIR` to load models and plugins at runtime without forking. See [docs/adding-models.md](docs/adding-models.md) for the full guide.

### Prefetch weights with a throwaway token

To run the service without a standing HuggingFace token, download every enabled
model once into a persistent `HF_HOME`, then serve in offline mode:

```bash
# 1. one-time, with a token whose account has accepted the animetimm terms:
HF_TOKEN=hf_xxx HF_HOME=/data/hf python scripts/prefetch_models.py

# 2. revoke the token, then run offline (no token, no network needed):
HF_HUB_OFFLINE=1 HF_HOME=/data/hf python -m app.main
```

Point `HF_HOME` at the same volume the service mounts so the warmed cache is the
cache it reads. `HF_HUB_OFFLINE=1` is what lets you drop the token: without it,
`huggingface_hub` re-validates the gated repos with an authenticated request on
every load even when the weights are already cached.

## PixAI v1.0

`pixai-v1.0` runs [noaione/pixai-tagger-v1.0-onnx](https://huggingface.co/noaione/pixai-tagger-v1.0-onnx),
an FP32 ONNX export of the official checkpoint, with ONNX Runtime (CUDA when
`DEVICE` resolves to `cuda`, otherwise CPU). The export is ONNX IR 10, opset 20
(ONNX Runtime 1.18+). Preprocessing mirrors the upstream 1008 × 1008 resize/pad.
Its `style` labels are exposed as `artist` in the API and Farterrogator.

To run the official checkpoint through its Transformers pipeline instead
(`trust_remote_code=True`, PyTorch), set the model's `family` to
`pixai_transformers` and `repo` to `pixai-labs/pixai-tagger-v1.0` in
`app/models.yaml`.

The recommended cutoffs are general **0.17**, character **0.27**, copyright
**0.24**, artist/style **0.15**, meta **0.17**, and rating **0.41**. `/models`
exposes the latter four in `default_thresholds`, alongside the existing
`default_threshold` and `default_character_threshold` fields. Explicit request
parameters override them, including when downloading ZIP datasets.

Deploy the backend changes before selecting this model in Farterrogator;
the frontend discovers only models advertised by the selected server.

## OppaiOracle experimental-X1.1

`oppaioracle-x1.1` runs [Grio43/OppaiOracle-experimental-X1.1](https://huggingface.co/Grio43/OppaiOracle-experimental-X1.1),
a 448px ViT tagger trained from scratch on Danbooru (14,994 tags across general,
character, copyright, artist, meta and rating), with ONNX Runtime (CUDA when
`DEVICE` resolves to `cuda`, otherwise CPU). The FP32 `model.onnx` is about
590 MB and takes the image plus a padding mask; preprocessing follows the
release's `infer.py` (grey 114 letterbox, downscale only, LANCZOS), and scores
match it exactly.

The default cutoff for every category except rating is **0.71**, the
upstream best micro-F1 threshold (not per-tag calibration). All four rating
scores are returned, as with WD14.

The model is released by Grio43 under an
[Educational Use Only License](https://huggingface.co/Grio43/OppaiOracle-experimental-X1.1/blob/main/LICENSE):
non-commercial use only, with attribution and a link to the original repository.
Remove it from `app/models.yaml` (or leave it out of `ENABLED_MODELS`) for any
deployment that can't meet those terms.

## Kubernetes Deployment

### 1. Release an image
Releases are automatic. Run `python scripts/bump_version.py X.Y.Z` (or
`--bump patch|minor|major`) to update `app/__init__.py`, `k8s/deployment.yaml`,
and `openapi.json`, then open a PR and merge it: the push to `main` publishes
`ghcr.io/mchaker/localtagger:X.Y.Z` (never rebuilt) and `X.Y` (moves to the
newest patch), then creates the `vX.Y.Z` git tag. Pushes that don't change the
version only move `main`.

Pushing a `vX.Y.Z` tag by hand also publishes, as long as it matches
`__version__`. `k8s/deployment.yaml` pins a release tag; bump it in the same PR
as the version.

### 2. Deploy
```bash
# (optional) token for gated animetimm models
kubectl create secret generic hf-token --from-literal=token=hf_xxx
kubectl apply -f k8s/
```

### Deployment Notes
-   **GPU**: the deployment requests `nvidia.com/gpu: 1` — ensure the NVIDIA
    Container Toolkit is installed on your nodes.
-   **Model Caching**: models download to `HF_HOME` on first use (several GB).
    Mount a PVC there to persist across restarts — see the commented
    `volumeMounts`/`volumes`/`HF_TOKEN` blocks in `k8s/deployment.yaml`.
-   **Health Check**: `GET /health` for liveness/readiness probes. It returns
    `{"status": "ok", "version": "2.2.0", "git_sha": "<commit>"}` so you can
    tell which build is running.

---

## API contract

[`openapi.json`](openapi.json) is the API contract, generated from the FastAPI
app. Farterrogator generates its client types from a copy of it, so any change
to a route, parameter or response model must come with a regenerated file:

```bash
python scripts/export_openapi.py          # rewrite openapi.json
python scripts/export_openapi.py --check  # what CI runs
```

CI also compares a PR's `openapi.json` with `main` and fails on changes that
would break Farterrogator: a removed route, a removed, retyped or newly required
parameter, or a response field removed or retyped at any depth. Label the PR
`breaking-api` when that is intended, then update Farterrogator after the
backend release ships.

## API Usage

### `GET /models` — list available models

```json
{
  "models": [
    {
      "id": "wd-swinv2-v3",
      "label": "SwinV2",
      "description": "fast and balanced wd",
      "group": "WD Tagger v3",
      "family": "wd14",
      "recommended": true,
      "gated": false,
      "loaded": false,
      "default_threshold": 0.35,
      "default_character_threshold": 0.85
    }
  ]
}
```

Build a two-level picker from each model's `group` (heading) and `label` (item),
with `description` as the subtitle. The frontend should drive its picker from
this endpoint. Strings are
stable English keys/labels; **i18n is owned by the frontend** (translate by `id`).

### `POST /interrogate` — tag uploaded images

Supports single image and batch processing.

#### Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `file` | File(s) | Required | Image file(s). Send multiple (same field name) for batching. |
| `model` | string | first enabled model | Model id from `/models`. |
| `threshold` | float | model default | General-tag confidence threshold. |
| `character_threshold` | float | model default | Character-tag confidence threshold. |
| `copyright_threshold`, `artist_threshold`, `meta_threshold`, `rating_threshold` | float | model default | Category cutoffs for models with these output maps, including PixAI v1.0. |
| `output_format` | string | `"json"` | `"zip"` for a dataset download, `"json"` for an API response. |
| `trigger_word` | string | `""` | Optional word to prepend to tags (e.g. `sks_person`). |
| `random_order` | boolean | `false` | Shuffle tags (useful for LoRA training). |
| `use_spaces` | boolean | `false` | Use spaces instead of underscores in tags. |
| `use_escape` | boolean | `true` | Escape special characters (parentheses). |
| `include_ranks` | boolean | `false` | Append `(tag:score)` ranks to the tag string. |

The legacy routes `/interrogate/{eva,pixai,camie,taggerine}` still work and map
to concrete models for backward compatibility.

### `GET /interrogate` — tag images by URL

`?url=<img1>&url=<img2>&model=<id>&threshold=0.35`

### `POST /kaloscope/infer` — artist-style classification

`file` (image) + `top_k` (default 10) → `{ "artists": [{"name", "score"}], "model": "kaloscope-3.0-preview" }`

---

## Frontend Integration Guide

### Response Structure (JSON)

`POST/GET /interrogate` with `output_format="json"` returns an **array of objects**:

```json
[
  {
    "tags": { "1girl": 0.99, "solo": 0.97, "smile": 0.82 },
    "tag_string": "1girl, solo, smile",
    "rating": { "general": 0.9 },
    "character": {},
    "model": "wd-swinv2-v3"
  }
]
```

*   **`tags`**: all non-rating categories merged, as `{name: score}` (0.0–1.0).
*   **`tag_string`**: comma-separated, ready for display or `.txt` files.
*   **`rating` / `character` / `copyright` / `artist` / `meta`**: category maps for newer clients (safe to ignore).

### Batch Processing

```javascript
const formData = new FormData();
files.forEach((file) => formData.append("file", file)); // same field name

const params = new URLSearchParams({ model: "wd-swinv2-v3", threshold: "0.35" });
await fetch(`http://localhost:8000/interrogate?${params}`, { method: "POST", body: formData });
```

### Downloading Datasets (ZIP)

```javascript
const params = new URLSearchParams({
  model: "wd-eva02-large-v3",
  output_format: "zip",
  trigger_word: "my_trigger",
  random_order: "true",
});
const response = await fetch(`http://localhost:8000/interrogate?${params}`, {
  method: "POST",
  body: formData,
});
if (response.ok) {
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "dataset.zip";
  a.click();
  window.URL.revokeObjectURL(url);
}
```

---

## Local Development

```bash
pip install -r requirements.txt
# optional: export HF_TOKEN=hf_xxx   # for gated animetimm models
python -m app.main                   # serves on :8000

# smoke tests
python test_api.py --image some.jpg --model wd-swinv2-v3
python test_batch.py --model wd-swinv2-v3 img1.jpg img2.jpg

# unit tests (no model downloads)
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Or with Docker:

```bash
./build_and_run.sh
# Or manually:
docker build -t lan-interrogator .
docker run --gpus all -d -p 8000:8000 -e HF_TOKEN=hf_xxx --name interrogator lan-interrogator
```

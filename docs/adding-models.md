# Adding Models and Custom Backends

This guide covers everything needed to add Danbooru tagger models to `localtagger`, either directly in `app/models.yaml`, via a new backend under `app/backends/`, or at runtime without forking via `EXTRA_MODELS_PATH` and `CUSTOM_BACKENDS_DIR`.

For an AI coding agent playbook, see [../AGENTS.md](../AGENTS.md).

## 1. Decision Guide: Existing Family vs New Backend

Run the inspection helper first:

```bash
python scripts/inspect_hf_model.py <owner/repo>
```

Check which layout the Hugging Face repo uses:

| Repo contents | Use `family` | Notes |
| :--- | :--- | :--- |
| Supported natively by `dghs-imgutils` `get_wd14_tags` | `wd14` | Set `model_name` to the imgutils model key |
| Supported natively by `dghs-imgutils` `get_pixai_tags` | `pixai` | Set `model_name` (e.g. `v0.9`) |
| Supported natively by `dghs-imgutils` `get_camie_tags` | `camie` | Set `model_name` (e.g. `initial`) |
| `model.onnx`, `model.onnx.data`, `tags.json` | `pixai_onnx` | PixAI v1.0 ONNX export layout |
| `config.json` with custom PixAI pipeline (`auto_map`) | `pixai_transformers` | PyTorch `trust_remote_code=True` fallback |
| `model.safetensors`, `config.json`, `preprocess.json`, `selected_tags.csv` | `animetimm` | `timm` + `imgutils` transforms |
| `model.safetensors`, `config.json`, `selected_tags.csv` (no `preprocess.json`) | `wd14_st` | WD14 safetensors + BGR `[-1, 1]` |
| `model.onnx`, `selected_tags.csv` (`gen:`/`char:`/`copyright:` prefixes) | `oppaioracle` | Letterbox grey-114 + `padding_mask` |
| Anything else (new ONNX input schema, different normalization, etc.) | `--new-family` | Write a new `Tagger` subclass |

## 2. `app/models.yaml` Schema Reference

Every entry under `models:` supports these fields:

| Field | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `id` | Yes | - | Stable lowercase slug (`^[a-z0-9][a-z0-9._-]*$`). Exposed as `?model=<id>` and used by `farterrogator` i18n keys. |
| `group` | No | `label` | Stable grouping key for the UI picker (e.g. `wdtagger`, `animetimm`, `camie`, `oppaioracle`). |
| `label` | No | `id` | Short model/architecture name displayed inside the group. |
| `description` | Recommended | `""` | Short one-line subtitle shown next to `label`. |
| `family` | Yes | - | Registered backend family name in `app/backends/__init__.py`. |
| `repo` | Yes | - | Hugging Face repo ID (`owner/name`). |
| `model_name` | No | `""` | Sub-model selector passed to `dghs-imgutils` backends (`wd14`, `pixai`, `camie`). |
| `gated` | No | `false` | Set `true` if downloading requires an `HF_TOKEN` and accepted terms. |
| `recommended` | No | `false` | Highlights the model with a star in compatible frontends. |
| `default` | No | `false` (`true` in `EXTRA_MODELS_PATH`) | Whether enabled when `ENABLED_MODELS` is unset. |
| `default_threshold` | No | `0.35` | Default general-tag cutoff in `[0.0, 1.0]`. |
| `default_character_threshold` | No | `0.85` | Default character-tag cutoff in `[0.0, 1.0]`. |
| `default_thresholds` | No | `{}` | Optional cutoffs in `[0.0, 1.0]` for `copyright`, `artist`, `meta`, `rating`. |
| `options` | No | `{}` | Optional dict of backend-specific settings. Not exposed in `GET /models` or `openapi.json`. |

### Adding via CLI

```bash
python scripts/add_model.py \
  --id my-wd-model \
  --group wdtagger \
  --label "My Model" \
  --description "short one-line summary" \
  --family wd14_st \
  --repo owner/my-wd-model
```

Run `python scripts/validate_catalog.py --check-version-sync` afterward.

## 3. Writing a New Backend (`--new-family`)

Scaffold the files first:

```bash
python scripts/add_model.py \
  --id mymodel-v1 \
  --group mymodel \
  --label "v1" \
  --description "short description" \
  --family mymodel \
  --repo owner/mymodel-v1 \
  --new-family
```

This creates:
- `app/backends/mymodel.py` (`Tagger` subclass skeleton)
- Entry in `app/backends/__init__.py`
- Entry in `app/models.yaml`
- Offline test skeleton in `tests/test_mymodel.py`

### Backend Implementation Checklist

1. **Lazy imports**: Import `onnxruntime`, `torch`, `timm`, `transformers`, and `huggingface_hub` inside `load()` / `_tag_one()` so startup and offline unit tests stay fast and lightweight.
2. **Respect `app.config.settings`**:
   - Pass `token=settings.hf_token` to `hf_hub_download(...)`.
   - Select execution provider or torch device using `settings.resolve_device()`.
3. **Thread safety and idempotency**:
   - Check `if self._loaded: return` at the top of `load()`.
   - Set `self._loaded = True` only after weights and tag lists are ready.
   - Implement `unload()` to clear session/model references and set `self._loaded = False`.
4. **Match upstream preprocessing exactly**:
   - Check alpha compositing color (white `(255, 255, 255)` vs grey `(114, 114, 114)`).
   - Check channel order (`RGB` vs `BGR`), resize interpolation (`BILINEAR`, `BICUBIC`, `LANCZOS`), letterbox vs center-crop vs stretch, and normalization (`[-1, 1]` vs ImageNet mean/std).
5. **Follow the threshold contract in `_tag_one()`**:
   - Apply `general_threshold` to `TagResult.general` and `character_threshold` to `TagResult.character`.
   - Return `copyright`, `artist`, `meta`, and `rating` **unfiltered** (score > 0 or full map). The base class `Tagger.tag()` applies `spec.default_thresholds` and per-request query overrides (`copyright_threshold`, `artist_threshold`, `meta_threshold`, `rating_threshold`), allowing callers to lower cutoffs below the model default.
6. **Check `options` if needed**: If your backend supports multiple input resolutions or filenames, read `self.spec.options.get(...)` with safe defaults instead of hardcoding values or adding fields to `ModelInfo`.
7. **Write offline unit tests**: Mock `hf_hub_download` and `onnxruntime` / `torch` in `tests/test_<family>.py` (see `tests/test_oppaioracle.py` and `tests/test_pixai.py` as templates).
8. **Verify live and offline**:
   ```bash
   python -m unittest discover -s tests -v
   python scripts/validate_catalog.py --check-version-sync
   python scripts/export_openapi.py --check
   python scripts/smoke_test_model.py --model mymodel-v1 --image test_image.png
   ```

## 4. Zero-Fork Self-Hosting (`EXTRA_MODELS_PATH` and `CUSTOM_BACKENDS_DIR`)

Operators running `ghcr.io/mchaker/localtagger` can add models or custom backends at container startup without modifying repository files.

### Overlay YAML (`EXTRA_MODELS_PATH`)

`EXTRA_MODELS_PATH` accepts a comma-separated list of YAML files or directories (`*.yaml` / `*.yml` sorted alphabetically):

```yaml
# /config/extra-models.yaml
models:
  # Add a new model using an existing backend (enabled by default unless default: false)
  - id: custom-wd-finetune
    group: wdtagger
    label: Custom Finetune
    description: private finetune
    family: wd14_st
    repo: my-org/custom-wd-finetune
    default_threshold: 0.4

  # Disable or tune a built-in model by referencing its id
  - id: oppaioracle-x1.1
    default: false
```

### Custom Backend Plugin (`CUSTOM_BACKENDS_DIR`)

Place one or more `.py` files (not starting with `_`) inside a directory mounted at `CUSTOM_BACKENDS_DIR`. Each plugin can register a `Tagger` subclass in any of three ways:

```python
# /config/backends/my_plugin.py
from PIL import Image
from app.backends.base import TagResult, Tagger

class MyPluginTagger(Tagger):
    family = "my_plugin"

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True

    def _tag_one(
        self, image: Image.Image, general_threshold: float, character_threshold: float
    ) -> TagResult:
        return TagResult(general={"1girl": 0.99} if 0.99 >= general_threshold else {})
```

Alternatively, call `app.backends.register_backend("my_plugin", MyPluginTagger)` at import time or define `BACKENDS = {"my_plugin": MyPluginTagger}` at module scope. Setting `overwrite=True` with `register_backend()` (or defining `BACKENDS` / `family` with a built-in name) also lets a plugin override a built-in backend.

Run with Docker:

```bash
docker run --gpus all -p 8000:8000 \
  -v /host/config:/config:ro \
  -e EXTRA_MODELS_PATH=/config/extra-models.yaml \
  -e CUSTOM_BACKENDS_DIR=/config/backends \
  ghcr.io/mchaker/localtagger:2.3.2
```

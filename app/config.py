"""Environment-driven configuration.

All settings are sourced from environment variables so the service can be
configured per deployment (Docker/Kubernetes) without code changes. The HF_*
variables in particular let operators choose *where* models are hosted and
cached, as requested in issue #2.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _split_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return max(minimum, int(raw.strip()))


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass
class Settings:
    # Where the model catalog lives. Defaults to the bundled models.yaml.
    catalog_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "CATALOG_PATH", str(Path(__file__).parent / "models.yaml")
            )
        )
    )

    # Optional comma-separated extra YAML files or directories merged after
    # catalog_path (lets self-hosters add/override models without forking).
    extra_models_paths: List[Path] = field(
        default_factory=lambda: [
            Path(p) for p in _split_csv(os.environ.get("EXTRA_MODELS_PATH", ""))
        ]
    )

    # Optional directory of custom *.py backend plugins loaded at startup.
    custom_backends_dir: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["CUSTOM_BACKENDS_DIR"].strip())
            if os.environ.get("CUSTOM_BACKENDS_DIR", "").strip()
            else None
        )
    )

    # Subset of catalog model ids to expose/enable. Empty => all catalog models.
    enabled_models: List[str] = field(
        default_factory=lambda: _split_csv(os.environ.get("ENABLED_MODELS", ""))
    )

    # Model ids to preload in the background at startup. Empty => lazy load only.
    preload_models: List[str] = field(
        default_factory=lambda: _split_csv(os.environ.get("PRELOAD_MODELS", ""))
    )

    # Dedicated thread-pool limits and load timeout so slow/stalled loads or
    # heavy inference cannot exhaust FastAPI/AnyIO's default worker pool.
    inference_workers: int = field(
        default_factory=lambda: _env_int("INFERENCE_WORKERS", 4, minimum=1)
    )
    load_workers: int = field(
        default_factory=lambda: _env_int("LOAD_WORKERS", 2, minimum=1)
    )
    model_load_timeout: float = field(
        default_factory=lambda: _env_float("MODEL_LOAD_TIMEOUT", 180.0)
    )

    # Torch device for the animetimm (pytorch) backend: "cuda", "cpu" or "auto".
    device: str = field(default_factory=lambda: os.environ.get("DEVICE", "auto"))

    # HuggingFace hosting / caching knobs (also exported to the process env so
    # imgutils, timm and huggingface_hub all honor them).
    hf_home: Optional[str] = field(
        default_factory=lambda: os.environ.get("HF_HOME")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
    )
    hf_endpoint: Optional[str] = field(
        default_factory=lambda: os.environ.get("HF_ENDPOINT")
    )
    hf_token: Optional[str] = field(
        default_factory=lambda: os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )

    def apply_hf_env(self) -> None:
        """Propagate HF settings into the environment before any HF import use."""
        if self.hf_home:
            os.environ.setdefault("HF_HOME", self.hf_home)
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", self.hf_home)
        if self.hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", self.hf_endpoint)
        if self.hf_token:
            os.environ.setdefault("HF_TOKEN", self.hf_token)
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", self.hf_token)

    def resolve_device(self) -> str:
        """Resolve "auto" to "cuda" when available, else "cpu"."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


settings = Settings()

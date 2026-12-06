"""Common tagger interface.

A :class:`Tagger` wraps one model. ``tag()`` returns one ``TagResult`` per input
image, each holding per-category tag dicts. Routers merge non-rating categories
into the flat ``tags`` map and run :func:`app.formatting.format_tags`.
"""

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from PIL import Image

from app.catalog import ModelSpec


@dataclass
class TagResult:
    general: Dict[str, float] = field(default_factory=dict)
    character: Dict[str, float] = field(default_factory=dict)
    rating: Dict[str, float] = field(default_factory=dict)
    copyright: Dict[str, float] = field(default_factory=dict)
    artist: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, float] = field(default_factory=dict)

    def merged(self) -> Dict[str, float]:
        """All non-rating tags as a single map (backward-compatible shape)."""
        merged = dict(self.general)
        merged.update(self.character)
        merged.update(self.copyright)
        merged.update(self.artist)
        merged.update(self.meta)
        return merged


class Tagger(ABC):
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._loaded = False
        # Routers tag in worker threads; only one of them may load the weights.
        self._load_lock = threading.Lock()

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Download weights / initialize the model. Idempotent."""

    @abstractmethod
    def _tag_one(
        self, image: Image.Image, general_threshold: float, character_threshold: float
    ) -> TagResult:
        ...

    def ensure_loaded(self) -> None:
        """Load weights once in a thread-safe way."""
        if not self._loaded:
            with self._load_lock:
                if not self._loaded:
                    self.load()

    def tag(
        self,
        images: List[Image.Image],
        general_threshold: Optional[float] = None,
        character_threshold: Optional[float] = None,
        category_thresholds: Optional[Dict[str, float]] = None,
    ) -> List[TagResult]:
        self.ensure_loaded()
        gt = self.spec.default_threshold if general_threshold is None else general_threshold
        ct = (
            self.spec.default_character_threshold
            if character_threshold is None
            else character_threshold
        )
        thresholds = {**self.spec.default_thresholds, **(category_thresholds or {})}
        results = [self._tag_one(img, gt, ct) for img in images]
        for result in results:
            for category in ("copyright", "artist", "meta", "rating"):
                if category in thresholds:
                    tags = getattr(result, category)
                    setattr(result, category, {
                        name: score for name, score in tags.items()
                        if score >= thresholds[category]
                    })
        return results

    def unload(self) -> None:
        """Release model resources. Override where it matters (e.g. torch/VRAM)."""
        self._loaded = False

"""ModelManager: lazy construction/loading of taggers keyed by model id.

Mirrors the original on-demand loading approach: a tagger is built and its
weights loaded on first use, then cached. Unknown/disabled ids raise an HTTP 404
so routers get a clean error.

Model loading and inference run on dedicated executors rather than FastAPI/AnyIO's
default worker pool, and concurrent/retried loads for the same model share a
single Future with a configurable timeout so stalled downloads cannot exhaust
the server's thread pool or freeze static/discovery routes.
"""

import asyncio
import functools
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from fastapi import HTTPException

from app.backends import Tagger, build_tagger
from app.backends.kaloscope import KaloscopeClassifier
from app.catalog import Catalog
from app.config import settings


def _resolved_future(value: Any) -> Future:
    fut: Future = Future()
    fut.set_result(value)
    return fut


def _consume_future_exception(fut: Future) -> None:
    if not fut.cancelled():
        fut.exception()


class ModelManager:
    def __init__(
        self,
        catalog: Catalog,
        *,
        inference_workers: Optional[int] = None,
        load_workers: Optional[int] = None,
        load_timeout: Optional[float] = None,
        preload_models: Optional[List[str]] = None,
    ):
        self.catalog = catalog
        self._taggers: Dict[str, Tagger] = {}
        self._lock = threading.Lock()
        self._loading: Dict[str, Future] = {}
        self._kaloscope_loading: Optional[Future] = None
        self.kaloscope = KaloscopeClassifier()

        infer_n = max(
            1,
            inference_workers
            if inference_workers is not None
            else settings.inference_workers,
        )
        load_n = max(
            1,
            load_workers if load_workers is not None else settings.load_workers,
        )
        self._load_timeout = (
            settings.model_load_timeout if load_timeout is None else load_timeout
        )
        self._infer_executor = ThreadPoolExecutor(
            max_workers=infer_n, thread_name_prefix="localtagger-infer"
        )
        self._load_executor = ThreadPoolExecutor(
            max_workers=load_n, thread_name_prefix="localtagger-load"
        )

        models_to_preload = (
            settings.preload_models if preload_models is None else preload_models
        )
        if models_to_preload:
            self.start_preload(models_to_preload)

    def resolve(self, model_id: str) -> str:
        """Validate a model id against the enabled catalog."""
        if model_id not in self.catalog:
            available = ", ".join(s.id for s in self.catalog.specs)
            raise HTTPException(
                status_code=404,
                detail=f"Unknown or disabled model '{model_id}'. Available: {available}",
            )
        return model_id

    def get(self, model_id: str) -> Tagger:
        self.resolve(model_id)
        # Called from worker threads or event loop: build each tagger once so
        # concurrent first requests share one instance (and one copy of its weights).
        with self._lock:
            tagger = self._taggers.get(model_id)
            if tagger is None:
                spec = self.catalog.get(model_id)
                tagger = build_tagger(spec)
                self._taggers[model_id] = tagger
        return tagger

    def _run_logged_load(self, label: str, load_fn: Callable[[], Any]) -> Any:
        print(f"Loading {label}...", flush=True)
        started = time.monotonic()
        try:
            result = load_fn()
        except Exception as exc:
            elapsed = time.monotonic() - started
            print(
                f"Failed loading {label} after {elapsed:.2f}s: {exc!r}",
                flush=True,
            )
            raise
        elapsed = time.monotonic() - started
        print(f"Loaded {label} in {elapsed:.2f}s", flush=True)
        return result

    def _load_tagger(self, model_id: str, tagger: Tagger) -> Tagger:
        def _load() -> Tagger:
            tagger.ensure_loaded()
            return tagger

        return self._run_logged_load(
            f"model '{model_id}' ({tagger.spec.family})", _load
        )

    def _load_kaloscope(self) -> KaloscopeClassifier:
        def _load() -> KaloscopeClassifier:
            self.kaloscope.load()
            return self.kaloscope

        return self._run_logged_load("Kaloscope 3.0 Preview", _load)

    def start_load(self, model_id: str) -> Future:
        """Start loading ``model_id`` once and return its shared Future."""
        tagger = self.get(model_id)
        if tagger.loaded:
            return _resolved_future(tagger)

        created = False
        with self._lock:
            if tagger.loaded:
                return _resolved_future(tagger)
            existing = self._loading.get(model_id)
            if existing is not None and not existing.done():
                fut = existing
            else:
                fut = self._load_executor.submit(self._load_tagger, model_id, tagger)
                self._loading[model_id] = fut
                created = True

        # Register outside self._lock so an already-finished Future never
        # re-enters self._lock synchronously inside add_done_callback.
        if created:
            def _cleanup(f: Future, mid: str = model_id) -> None:
                with self._lock:
                    if self._loading.get(mid) is f:
                        del self._loading[mid]

            fut.add_done_callback(_cleanup)
        return fut

    def start_kaloscope_load(self) -> Future:
        """Start loading Kaloscope once and return its shared Future."""
        if self.kaloscope.loaded:
            return _resolved_future(self.kaloscope)

        created = False
        with self._lock:
            if self.kaloscope.loaded:
                return _resolved_future(self.kaloscope)
            existing = self._kaloscope_loading
            if existing is not None and not existing.done():
                fut = existing
            else:
                fut = self._load_executor.submit(self._load_kaloscope)
                self._kaloscope_loading = fut
                created = True

        if created:
            def _cleanup(f: Future) -> None:
                with self._lock:
                    if self._kaloscope_loading is f:
                        self._kaloscope_loading = None

            fut.add_done_callback(_cleanup)
        return fut

    async def _await_load_future(self, fut: Future, label: str) -> Any:
        loop = asyncio.get_running_loop()
        wrapped = asyncio.wrap_future(fut, loop=loop)
        # Consume unhandled Future exceptions if callers time out or cancel.
        wrapped.add_done_callback(_consume_future_exception)
        timeout = self._load_timeout if self._load_timeout > 0 else None
        try:
            return await asyncio.wait_for(asyncio.shield(wrapped), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Timed out waiting for {label} to load",
            ) from exc

    async def ensure_loaded(self, model_id: str) -> Tagger:
        """Await model loading on the dedicated load pool with deduplication."""
        tagger = self.get(model_id)
        if tagger.loaded:
            return tagger
        fut = self.start_load(model_id)
        return await self._await_load_future(fut, f"model '{model_id}'")

    async def ensure_kaloscope_loaded(self) -> None:
        """Await Kaloscope loading on the dedicated load pool with deduplication."""
        if self.kaloscope.loaded:
            return
        fut = self.start_kaloscope_load()
        await self._await_load_future(fut, "Kaloscope model")

    async def run_inference(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        """Run blocking inference on the dedicated inference executor."""
        loop = asyncio.get_running_loop()
        call = functools.partial(fn, *args, **kwargs) if (args or kwargs) else fn
        return await loop.run_in_executor(self._infer_executor, call)

    def start_preload(self, model_ids: List[str]) -> None:
        """Schedule background loading for configured startup models."""
        for model_id in model_ids:
            if model_id not in self.catalog:
                print(
                    f"Skipping preload of unknown or disabled model '{model_id}'",
                    flush=True,
                )
                continue
            print(f"Preloading model '{model_id}' in background...", flush=True)
            fut = self.start_load(model_id)
            fut.add_done_callback(_consume_future_exception)

    def is_loaded(self, model_id: str) -> bool:
        tagger = self._taggers.get(model_id)
        return bool(tagger and tagger.loaded)

    def unload(self, model_id: str) -> None:
        tagger = self._taggers.get(model_id)
        if tagger is not None:
            tagger.unload()

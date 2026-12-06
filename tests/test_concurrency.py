"""Tagging runs off the event loop and loads each model once: python -m unittest discover -s tests."""

import asyncio
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from PIL import Image

from app.backends.base import TagResult, Tagger
from app.backends.kaloscope import KaloscopeClassifier
from app.main import create_app
from app.manager import ModelManager


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return buf.getvalue()


class SlowTagger(Tagger):
    """Sleeps in load() and _tag_one() like a real model busy on the CPU."""

    def __init__(self, spec, delay):
        super().__init__(spec)
        self.delay = delay
        self.loads = 0
        self.started = threading.Event()
        self.finished = threading.Event()

    def load(self):
        self.loads += 1
        time.sleep(self.delay)
        self._loaded = True

    def _tag_one(self, image, general_threshold, character_threshold):
        self.started.set()
        time.sleep(self.delay)
        self.finished.set()
        return TagResult(general={"solo": 0.9})


class ControlledTagger(Tagger):
    """Test tagger supporting gated loads and transient first-load failures."""

    def __init__(self, spec, *, gate=None, fail_first=False):
        super().__init__(spec)
        self.gate = gate
        self.fail_first = fail_first
        self.loads = 0
        self.load_started = threading.Event()

    def load(self):
        self.loads += 1
        self.load_started.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
        if self.fail_first and self.loads == 1:
            raise RuntimeError("simulated load failure")
        self._loaded = True

    def _tag_one(self, image, general_threshold, character_threshold):
        return TagResult(general={"solo": 0.9})


class EventLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_slow_tagging_does_not_block_other_requests(self):
        app = create_app()
        manager = app.state.manager
        model_id = manager.catalog.default_model_id()
        tagger = SlowTagger(manager.catalog.get(model_id), delay=1.0)
        tagger._loaded = True
        manager._taggers[model_id] = tagger

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            slow = asyncio.create_task(client.post(
                f"/interrogate?model={model_id}", files={"file": ("a.png", _png(), "image/png")},
            ))
            self.assertTrue(await asyncio.to_thread(tagger.started.wait, 5))
            health = await client.get("/health")
            # Served while the tagger is still busy, not queued behind it.
            self.assertEqual(health.status_code, 200)
            self.assertFalse(tagger.finished.is_set())
            response = await slow

        self.assertEqual(response.status_code, 200)
        self.assertIn("solo", response.json()[0]["tags"])

    async def test_models_answers_while_every_worker_thread_is_busy(self):
        # A wedged HF Space once kept answering /health while /models hung,
        # because /models resolved its dependencies on the (exhausted) worker
        # thread pool. The frontend then showed only the saved model.
        import anyio.to_thread

        app = create_app()
        manager = app.state.manager
        model_id = manager.catalog.default_model_id()
        tagger = SlowTagger(manager.catalog.get(model_id), delay=1.0)
        tagger._loaded = True
        manager._taggers[model_id] = tagger

        limiter = anyio.to_thread.current_default_thread_limiter()
        saved_tokens = limiter.total_tokens
        limiter.total_tokens = 1
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                slow = asyncio.create_task(client.post(
                    f"/interrogate?model={model_id}", files={"file": ("a.png", _png(), "image/png")},
                ))
                self.assertTrue(await asyncio.to_thread(tagger.started.wait, 5))
                models = await asyncio.wait_for(client.get("/models"), timeout=0.5)
                self.assertEqual(models.status_code, 200)
                self.assertFalse(tagger.finished.is_set())
                await slow
        finally:
            limiter.total_tokens = saved_tokens

    async def test_stalled_model_load_does_not_exhaust_anyio_pool_or_block_other_models(self):
        import anyio.to_thread

        app = create_app()
        manager = app.state.manager
        specs = manager.catalog.specs
        model_a = specs[0].id
        model_b = specs[1].id

        gate = threading.Event()
        tagger_a = ControlledTagger(specs[0], gate=gate)
        tagger_b = ControlledTagger(specs[1])
        tagger_b._loaded = True
        manager._taggers[model_a] = tagger_a
        manager._taggers[model_b] = tagger_b

        limiter = anyio.to_thread.current_default_thread_limiter()
        saved_tokens = limiter.total_tokens
        limiter.total_tokens = 1
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                pending = [
                    asyncio.create_task(
                        client.post(
                            f"/interrogate?model={model_a}",
                            files={"file": ("a.png", _png(), "image/png")},
                        )
                    )
                    for _ in range(5)
                ]
                try:
                    self.assertTrue(await asyncio.to_thread(tagger_a.load_started.wait, 5))

                    anyio_probe = await asyncio.wait_for(
                        anyio.to_thread.run_sync(lambda: "ok"), timeout=0.5
                    )
                    self.assertEqual(anyio_probe, "ok")

                    models = await asyncio.wait_for(client.get("/models"), timeout=0.5)
                    self.assertEqual(models.status_code, 200)

                    other = await asyncio.wait_for(
                        client.post(
                            f"/interrogate?model={model_b}",
                            files={"file": ("b.png", _png(), "image/png")},
                        ),
                        timeout=1.0,
                    )
                    self.assertEqual(other.status_code, 200)
                    self.assertEqual(tagger_a.loads, 1)
                finally:
                    gate.set()

                responses = await asyncio.gather(*pending)
                self.assertTrue(all(r.status_code == 200 for r in responses))
                self.assertEqual(tagger_a.loads, 1)
        finally:
            gate.set()
            limiter.total_tokens = saved_tokens

    async def test_load_timeout_returns_504_and_recovers_when_load_finishes(self):
        app = create_app()
        manager = app.state.manager
        manager._load_timeout = 0.15
        model_id = manager.catalog.default_model_id()

        gate = threading.Event()
        tagger = ControlledTagger(manager.catalog.get(model_id), gate=gate)
        manager._taggers[model_id] = tagger

        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                timed_out = await client.post(
                    f"/interrogate?model={model_id}",
                    files={"file": ("a.png", _png(), "image/png")},
                )
                self.assertEqual(timed_out.status_code, 504)
                self.assertEqual(tagger.loads, 1)

                gate.set()
                recovered = await client.post(
                    f"/interrogate?model={model_id}",
                    files={"file": ("a.png", _png(), "image/png")},
                )
                self.assertEqual(recovered.status_code, 200)
                self.assertEqual(tagger.loads, 1)
        finally:
            gate.set()

    async def test_failed_load_can_be_retried(self):
        manager = create_app().state.manager
        model_id = manager.catalog.default_model_id()
        tagger = ControlledTagger(manager.catalog.get(model_id), fail_first=True)
        manager._taggers[model_id] = tagger

        with self.assertRaises(RuntimeError):
            await manager.ensure_loaded(model_id)
        self.assertFalse(tagger.loaded)

        loaded = await manager.ensure_loaded(model_id)
        self.assertIs(loaded, tagger)
        self.assertTrue(tagger.loaded)
        self.assertEqual(tagger.loads, 2)


class LoadOnceTests(unittest.TestCase):
    def _run_concurrently(self, target, n=4):
        results = [None] * n

        def run(i):
            results[i] = target()

        threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results

    def test_concurrent_first_requests_load_weights_once(self):
        manager = create_app().state.manager
        spec = manager.catalog.get(manager.catalog.default_model_id())
        tagger = SlowTagger(spec, delay=0.2)
        self._run_concurrently(lambda: tagger.tag([Image.new("RGB", (8, 8))]))
        self.assertEqual(tagger.loads, 1)

    def test_manager_builds_each_tagger_once(self):
        manager = create_app().state.manager
        model_id = manager.catalog.default_model_id()

        def slow_build(spec):
            time.sleep(0.1)
            return SlowTagger(spec, delay=0)

        with patch("app.manager.build_tagger", side_effect=slow_build) as build:
            taggers = self._run_concurrently(lambda: manager.get(model_id))
        build.assert_called_once()
        self.assertTrue(all(t is taggers[0] for t in taggers))

    def test_kaloscope_loads_once_with_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "class_mapping.csv"
            labels.write_text("class_id,class_name\n0,'artist_a'\n")

            def slow_build(state):
                time.sleep(0.2)
                return SimpleNamespace(to=lambda device: _FakeModel())

            classifier = KaloscopeClassifier()
            with patch("huggingface_hub.hf_hub_download", return_value=str(labels)) as download, \
                 patch("safetensors.torch.load_file", return_value={}), \
                 patch("app.backends.kaloscope._build_model", side_effect=slow_build) as build:
                self._run_concurrently(classifier.load)

        self.assertEqual(download.call_count, 2)  # weights + labels, one load
        build.assert_called_once()
        self.assertTrue(classifier.loaded)
        self.assertEqual(classifier._labels, {0: "artist_a"})

    def test_kaloscope_infer_returns_top_k_artists(self):
        import torch

        classifier = KaloscopeClassifier()
        classifier._labels = {0: "a", 1: "b", 2: "c"}
        classifier._transform = lambda image: torch.zeros(3, 512, 512)
        classifier._model = lambda x: torch.tensor([[0.0, 2.0, 1.0]])

        artists = classifier.infer(Image.new("RGB", (8, 8)), top_k=2)

        self.assertEqual([a["name"] for a in artists], ["b", "c"])
        self.assertGreater(artists[0]["score"], artists[1]["score"])

    def test_preload_models_loads_in_background_and_skips_unknown(self):
        catalog = create_app().state.catalog
        valid_id = catalog.default_model_id()
        created = []

        def fake_build(spec):
            tagger = ControlledTagger(spec)
            created.append(tagger)
            return tagger

        with patch("app.manager.build_tagger", side_effect=fake_build):
            manager = ModelManager(catalog, preload_models=[valid_id, "unknown-model"])
            manager.start_load(valid_id).result(timeout=5)
            manager._load_executor.shutdown(wait=True)
            manager._infer_executor.shutdown(wait=True)

        self.assertTrue(manager.is_loaded(valid_id))
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].loads, 1)


class _FakeModel:
    head = SimpleNamespace(out_features=1)

if __name__ == "__main__":
    unittest.main()

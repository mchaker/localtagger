"""Offline tests for catalog validation, zero-fork extensibility, and CLI tools."""

import ast
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient
from PIL import Image

import app.catalog as catalog_mod
from app.backends import (
    build_tagger,
    load_custom_backends,
    register_backend,
    registered_families,
    unregister_backend,
)
from app.backends.base import TagResult, Tagger
from app.catalog import load_catalog
from app.config import settings
from app.main import create_app
from app.manager import ModelManager
from scripts.add_model import add_model
from scripts.bump_version import bump_version, compute_next_version
from scripts.inspect_hf_model import detect_family, suggest_yaml_entry
from scripts.smoke_test_model import smoke_test_one
from scripts.validate_catalog import check_version_sync, validate_catalog

ROOT = Path(__file__).resolve().parent.parent


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return buf.getvalue()


class CatalogAndRegistryTests(unittest.TestCase):
    def test_valid_families_matches_backend_registry(self):
        self.assertEqual(catalog_mod.VALID_FAMILIES, registered_families())

    def test_all_default_models_build_cleanly(self):
        catalog = load_catalog(settings.catalog_path, include_disabled=True)
        self.assertGreaterEqual(len(catalog.specs), 12)
        for spec in catalog.specs:
            tagger = build_tagger(spec)
            self.assertEqual(tagger.id, spec.id)

    def test_validation_rejects_bad_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.yaml"

            # Duplicate id in the same file
            path.write_text(
                "models:\n"
                "  - id: dup-model\n    family: wd14\n    repo: owner/a\n    default: true\n"
                "  - id: dup-model\n    family: wd14\n    repo: owner/b\n    default: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_catalog(path)

            # Invalid id format
            path.write_text(
                "models:\n  - id: Bad_ID\n    family: wd14\n    repo: owner/a\n    default: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_catalog(path)

            # Unknown family
            path.write_text(
                "models:\n  - id: good-id\n    family: nope\n    repo: owner/a\n    default: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_catalog(path)

            # Out-of-range threshold
            path.write_text(
                "models:\n  - id: good-id\n    family: wd14\n    repo: owner/a\n"
                "    default: true\n    default_threshold: 1.5\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_catalog(path)

            # Invalid default_thresholds category key
            path.write_text(
                "models:\n  - id: good-id\n    family: wd14\n    repo: owner/a\n"
                "    default: true\n    default_thresholds:\n      unknown: 0.5\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_catalog(path)

    def test_options_are_kept_internal_and_hidden_from_models_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = Path(tmp) / "extra.yaml"
            extra.write_text(
                "models:\n"
                "  - id: wd-swinv2-v3\n"
                "    options:\n"
                "      custom_flag: true\n",
                encoding="utf-8",
            )
            with patch.object(settings, "extra_models_paths", [extra]):
                app = create_app()
            spec = app.state.catalog.get("wd-swinv2-v3")
            self.assertEqual(spec.options, {"custom_flag": True})
            models = {
                m["id"]: m for m in TestClient(app).get("/models").json()["models"]
            }
            self.assertNotIn("options", models["wd-swinv2-v3"])


class ZeroForkExtensibilityTests(unittest.TestCase):
    def test_extra_models_path_appends_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            overlay_dir = tmp_dir / "overlays"
            overlay_dir.mkdir()
            (overlay_dir / "01-override.yaml").write_text(
                "models:\n"
                "  - id: oppaioracle-x1.1\n"
                "    default: false\n"
                "  - id: wd-swinv2-v3\n"
                "    default_threshold: 0.42\n"
                "    default_thresholds:\n"
                "      rating: 0.5\n",
                encoding="utf-8",
            )
            (overlay_dir / "02-new.yml").write_text(
                "models:\n"
                "  - id: custom-wd-extra\n"
                "    group: wdtagger\n"
                "    label: Custom Extra\n"
                "    description: loaded via EXTRA_MODELS_PATH\n"
                "    family: wd14_st\n"
                "    repo: example/custom-wd-extra\n",
                encoding="utf-8",
            )

            catalog = load_catalog(settings.catalog_path, extra_paths=[overlay_dir])
            self.assertNotIn("oppaioracle-x1.1", catalog)
            self.assertIn("custom-wd-extra", catalog)
            self.assertEqual(catalog.get("wd-swinv2-v3").default_threshold, 0.42)
            self.assertEqual(catalog.get("wd-swinv2-v3").default_thresholds, {"rating": 0.5})
            # Newly added extra models default to enabled=True and append after base order.
            self.assertEqual(catalog.specs[-1].id, "custom-wd-extra")

    def test_custom_backends_dir_end_to_end(self):
        families_to_clean = ["plugin_attr", "plugin_register", "plugin_map"]
        for fam in families_to_clean:
            self.addCleanup(unregister_backend, fam)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            backends_dir = tmp_dir / "backends"
            backends_dir.mkdir()

            # Style 1: Tagger subclass with `family` attribute
            (backends_dir / "attr_plugin.py").write_text(
                "from app.backends.base import TagResult, Tagger\n"
                "class AttrPluginTagger(Tagger):\n"
                "    family = 'plugin_attr'\n"
                "    def load(self):\n"
                "        self._loaded = True\n"
                "    def _tag_one(self, image, gt, ct):\n"
                "        prefix = self.spec.options.get('prefix', 'tag')\n"
                "        return TagResult(general={f'{prefix}_1girl': 0.91}, rating={'general': 0.95})\n",
                encoding="utf-8",
            )
            # Style 2: register_backend() call at import time
            (backends_dir / "reg_plugin.py").write_text(
                "from app.backends import register_backend\n"
                "from app.backends.base import TagResult, Tagger\n"
                "class RegPluginTagger(Tagger):\n"
                "    def load(self):\n"
                "        self._loaded = True\n"
                "    def _tag_one(self, image, gt, ct):\n"
                "        return TagResult(general={'solo': 0.88})\n"
                "register_backend('plugin_register', RegPluginTagger)\n",
                encoding="utf-8",
            )
            # Style 3: BACKENDS mapping
            (backends_dir / "map_plugin.py").write_text(
                "from app.backends.base import TagResult, Tagger\n"
                "class MapPluginTagger(Tagger):\n"
                "    def load(self):\n"
                "        self._loaded = True\n"
                "    def _tag_one(self, image, gt, ct):\n"
                "        return TagResult(general={'smile': 0.77})\n"
                "BACKENDS = {'plugin_map': MapPluginTagger}\n",
                encoding="utf-8",
            )
            # Underscore files are ignored
            (backends_dir / "_helper.py").write_text("VALUE = 1\n", encoding="utf-8")

            extra_yaml = tmp_dir / "extra.yaml"
            extra_yaml.write_text(
                "models:\n"
                "  - id: my-plugin-model\n"
                "    group: customgroup\n"
                "    label: Plugin\n"
                "    description: runtime custom backend\n"
                "    family: plugin_attr\n"
                "    repo: local/plugin-model\n"
                "    options:\n"
                "      prefix: custom\n"
                "  - id: my-reg-model\n"
                "    group: customgroup\n"
                "    label: Reg\n"
                "    description: register_backend plugin\n"
                "    family: plugin_register\n"
                "    repo: local/reg-model\n"
                "  - id: my-map-model\n"
                "    group: customgroup\n"
                "    label: Map\n"
                "    description: BACKENDS dict plugin\n"
                "    family: plugin_map\n"
                "    repo: local/map-model\n",
                encoding="utf-8",
            )

            with patch.object(settings, "custom_backends_dir", backends_dir), \
                 patch.object(settings, "extra_models_paths", [extra_yaml]):
                app = create_app()

            client = TestClient(app)
            models = {m["id"]: m for m in client.get("/models").json()["models"]}
            self.assertIn("my-plugin-model", models)
            self.assertEqual(models["my-plugin-model"]["group"], "customgroup")
            self.assertIn("my-reg-model", models)
            self.assertIn("my-map-model", models)

            resp = client.post(
                "/interrogate",
                params={"model": "my-plugin-model"},
                files={"file": ("img.png", _png_bytes(), "image/png")},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()[0]["tags"], {"custom_1girl": 0.91})

    def test_custom_backends_dir_rejects_empty_plugin_or_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaises(ValueError):
                load_custom_backends(missing)

            empty_dir = Path(tmp) / "empty_plugin"
            empty_dir.mkdir()
            (empty_dir / "noop.py").write_text("X = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_custom_backends(empty_dir)

    def test_register_backend_rejects_duplicates_unless_overwrite(self):
        class DummyTagger(Tagger):
            def load(self):
                self._loaded = True

            def _tag_one(self, image, gt, ct):
                return TagResult()

        self.addCleanup(unregister_backend, "temp_dup_test")
        register_backend("temp_dup_test", DummyTagger)
        with self.assertRaises(ValueError):
            register_backend("temp_dup_test", DummyTagger)
        register_backend("temp_dup_test", DummyTagger, overwrite=True)


class CliToolsTests(unittest.TestCase):
    def _copy_minimal_repo(self, dest: Path) -> Path:
        (dest / "app" / "backends").mkdir(parents=True)
        (dest / "k8s").mkdir(parents=True)
        (dest / "tests").mkdir(parents=True)
        (dest / "scripts").mkdir(parents=True)
        shutil.copy(ROOT / "app" / "__init__.py", dest / "app" / "__init__.py")
        shutil.copy(ROOT / "app" / "models.yaml", dest / "app" / "models.yaml")
        shutil.copy(ROOT / "app" / "backends" / "__init__.py", dest / "app" / "backends" / "__init__.py")
        shutil.copy(ROOT / "k8s" / "deployment.yaml", dest / "k8s" / "deployment.yaml")
        return dest

    def test_validate_catalog_and_version_sync(self):
        self.assertEqual(validate_catalog(ROOT / "app" / "models.yaml"), [])
        self.assertEqual(check_version_sync(ROOT), [])

        with tempfile.TemporaryDirectory() as tmp:
            temp_root = self._copy_minimal_repo(Path(tmp))
            init_file = temp_root / "app" / "__init__.py"
            init_file.write_text('__version__ = "9.9.9"\n', encoding="utf-8")
            errors = check_version_sync(temp_root)
            self.assertEqual(len(errors), 1)
            self.assertIn("9.9.9", errors[0])

    def test_inspect_hf_model_detect_family_and_yaml(self):
        fam, _ = detect_family(["model.onnx", "model.onnx.data", "tags.json"], repo_id="noaione/pixai-tagger-v1.0-onnx")
        self.assertEqual(fam, "pixai_onnx")

        fam, _ = detect_family(
            ["model.safetensors", "config.json", "preprocess.json", "selected_tags.csv"],
            repo_id="animetimm/caformer_b36.dbv4-full",
        )
        self.assertEqual(fam, "animetimm")

        fam, _ = detect_family(
            ["model.safetensors", "config.json", "selected_tags.csv"],
            repo_id="ashen-sensored/wd-eva02-tagger-2026-canary",
        )
        self.assertEqual(fam, "wd14_st")

        fam, _ = detect_family(
            ["model.onnx", "selected_tags.csv"],
            repo_id="Grio43/OppaiOracle-experimental-X1.1",
        )
        self.assertEqual(fam, "oppaioracle")

        fam, _ = detect_family(
            ["config.json", "modeling_custom.py"],
            repo_id="pixai-labs/pixai-tagger-v1.0",
            config_data={"auto_map": {}},
        )
        self.assertEqual(fam, "pixai_transformers")

        fam, reason = detect_family(["weights.pt", "labels.txt"], repo_id="someone/novel-tagger")
        self.assertIsNone(fam)
        self.assertIn("--new-family", reason)

        snippet = suggest_yaml_entry("owner/My_Model_v2", family="wd14_st", gated=False)
        parsed = yaml.safe_load("models:\n" + snippet)
        self.assertEqual(parsed["models"][0]["id"], "my-model-v2")
        self.assertEqual(parsed["models"][0]["family"], "wd14_st")

    def test_add_model_existing_dry_run_and_new_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = self._copy_minimal_repo(Path(tmp))
            yaml_path = temp_root / "app" / "models.yaml"
            before_yaml = yaml_path.read_text(encoding="utf-8")

            # Dry-run modifies nothing
            add_model(
                model_id="test-wd-model",
                group="wdtagger",
                label="Test WD",
                description="test dry run",
                family="wd14_st",
                repo="owner/test-wd",
                root=temp_root,
                dry_run=True,
            )
            self.assertEqual(yaml_path.read_text(encoding="utf-8"), before_yaml)

            # Real append preserves header comments and adds valid model
            add_model(
                model_id="test-wd-model",
                group="wdtagger",
                label="Test WD",
                description="test real append",
                family="wd14_st",
                repo="owner/test-wd",
                root=temp_root,
            )
            after_yaml = yaml_path.read_text(encoding="utf-8")
            self.assertIn("# Model catalog for localtagger.", after_yaml)
            loaded = load_catalog(yaml_path)
            self.assertIn("test-wd-model", loaded)

            # Duplicate id is rejected
            with self.assertRaises(ValueError):
                add_model(
                    model_id="test-wd-model",
                    group="wdtagger",
                    label="Dup",
                    description="dup",
                    family="wd14_st",
                    repo="owner/dup",
                    root=temp_root,
                )

            # New family scaffolds backend, __init__.py, models.yaml, and test file
            written = add_model(
                model_id="brand-new-v1",
                group="brandnew",
                label="v1",
                description="new family test",
                family="brand_new",
                repo="owner/brand-new-v1",
                default_thresholds={"artist": 0.4},
                new_family=True,
                root=temp_root,
            )
            self.assertTrue(written["backend"].exists())
            self.assertTrue(written["test"].exists())
            ast.parse(written["backend"].read_text(encoding="utf-8"))
            ast.parse(written["test"].read_text(encoding="utf-8"))
            init_src = written["backends_init"].read_text(encoding="utf-8")
            ast.parse(init_src)
            self.assertIn("from .brand_new import BrandNewTagger", init_src)
            self.assertIn('"brand_new": BrandNewTagger', init_src)

    def test_bump_version(self):
        self.assertEqual(compute_next_version("2.3.2", bump="patch"), "2.3.3")
        self.assertEqual(compute_next_version("2.3.2", bump="minor"), "2.4.0")
        self.assertEqual(compute_next_version("2.3.2", bump="major"), "3.0.0")

        with tempfile.TemporaryDirectory() as tmp:
            temp_root = self._copy_minimal_repo(Path(tmp))
            target = bump_version(bump="patch", root=temp_root, skip_openapi=True)
            self.assertEqual(target, "2.3.3")
            self.assertEqual(check_version_sync(temp_root), [])
            self.assertIn('__version__ = "2.3.3"', (temp_root / "app" / "__init__.py").read_text())
            self.assertIn(
                "ghcr.io/mchaker/localtagger:2.3.3",
                (temp_root / "k8s" / "deployment.yaml").read_text(),
            )

    def test_smoke_test_one_with_mocked_tagger(self):
        class StubTagger(Tagger):
            def load(self):
                self._loaded = True

            def _tag_one(self, image, general_threshold, character_threshold):
                return TagResult(
                    general={"1girl": 0.95, "solo": 0.8},
                    character={"hatsune_miku": 0.9},
                    rating={"general": 0.99},
                )

        catalog = load_catalog(settings.catalog_path, ["wd-swinv2-v3"])
        manager = ModelManager(catalog, preload_models=[])
        stub = StubTagger(catalog.get("wd-swinv2-v3"))
        manager._taggers["wd-swinv2-v3"] = stub

        report = smoke_test_one(manager, "wd-swinv2-v3", Image.new("RGB", (16, 16)))
        self.assertEqual(report["model"], "wd-swinv2-v3")
        self.assertEqual(report["counts"]["general"], 2)
        self.assertEqual(report["counts"]["character"], 1)
        self.assertFalse(stub.loaded)  # unloaded cleanly after smoke test


if __name__ == "__main__":
    unittest.main()

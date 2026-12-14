"""Admin model-sync ops against a REAL worker app (`httpx.ASGITransport`,
never a real socket) - sync view join and push. A `FakeModelRepository`
stands in for the database, same idiom as `test_model_bundle_staging.py`."""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional

import httpx

from src.bootstrap.worker_app import create_worker_app
from src.bootstrap.worker_container import WorkerContainer
from src.features.models.locator import ModelFileUnavailable
from src.features.models.records import Model
from src.features.remote_execution import ops
from src.features.remote_execution.transfers import RemotePushTracker
from src.features.remote_execution.transport import WorkerTransport
from src.features.remote_execution.worker.config import WorkerConfig
from src.features.remote_execution.worker.coordinator import WorkerCoordinator
from src.features.remote_execution.worker.journal import WorkerJournal
from src.features.remote_execution.worker.model_depot import ModelDepot
from src.platform.filesystem.model_types import type_to_directory
from src.platform.worker_protocol import ContentDigest, ModelBundleEntryV1

TOKEN = "secret-worker-token"


class FakeCatalog:
    def get_pipe(self, name):
        return None

    def get_available_pipes(self):
        return []

    def remote_relevant_plugin_ids(self):
        return set()


class FakeModelRepository:
    """A `get_by_id`/`get_all` stand-in - no database."""

    def __init__(self):
        self._by_id: Dict[str, Model] = {}

    def add(self, model: Model) -> Model:
        self._by_id[model.id] = model
        return model

    def get_by_id(self, model_id: str, include_providers: bool = True, **_kwargs) -> Optional[Model]:
        return self._by_id.get(model_id)

    def get_all(self, *, limit=None, include_providers=True, include_tags=True, **_kwargs) -> List[Model]:
        return list(self._by_id.values())

    def update_digest(self, model_id: str, *, sha256: str, file_size: int) -> None:
        model = self._by_id[model_id]
        model.sha256, model.file_size = sha256, file_size


class FakeModelLocator:
    def __init__(self, repo: FakeModelRepository):
        self._repo = repo

    def path_for_model(self, model_id: str) -> Path:
        model = self._repo.get_by_id(model_id, include_providers=False)
        if model is None or not model.file_path:
            raise ModelFileUnavailable(f"model '{model_id}' has no known location")
        path = Path(model.file_path)
        if not path.is_file():
            raise ModelFileUnavailable(f"model '{model_id}' has no present copy reachable on any root")
        return path


def _model(*, model_id: str, filename: str, role: str, file_path=None, content=None, providers=None) -> Model:
    sha256 = hashlib.sha256(content).hexdigest() if content is not None else None
    file_size = len(content) if content is not None else None
    model = Model(
        id=model_id, filename=filename, model_type=role,
        sha256=sha256, file_size=file_size, providers=providers or [],
    )
    model.file_path = file_path
    return model


def _relative_path(role: str, filename: str) -> str:
    return f"{type_to_directory().get(role, role)}/{filename}"


class OpsTestCase(unittest.TestCase):
    def setUp(self):
        self.work_dir = Path(tempfile.mkdtemp())
        self.model_depot = ModelDepot(depot_dir=self.work_dir / "models")
        config = WorkerConfig(
            token=TOKEN, worker_id="worker-1", provider="manual", host="127.0.0.1", port=0,
            work_dir=self.work_dir / "work", artifacts_dir=self.work_dir / "work" / "artifacts",
            build_id="test-build", device="cpu", dtype="fp32", vram_limit_gb=None,
        )
        journal = WorkerJournal(config.work_dir)
        catalog = FakeCatalog()
        coordinator = WorkerCoordinator(
            worker_id=config.worker_id, pipe_catalog=catalog, journal=journal,
            artifacts_dir=config.artifacts_dir, device=config.device, dtype=config.dtype,
            vram_limit_gb=config.vram_limit_gb, build_id=config.build_id,
            model_depot=self.model_depot,
        )
        self.container = WorkerContainer(
            config=config, pipe_catalog=catalog, journal=journal, coordinator=coordinator,
            gpu_monitor=None, system_monitor=None, model_depot=self.model_depot,
        )
        self.app = create_worker_app(container=self.container)
        self.transport = WorkerTransport(
            "http://fake-worker", TOKEN, transport=httpx.ASGITransport(app=self.app),
        )
        self.repo = FakeModelRepository()
        self.locator = FakeModelLocator(self.repo)
        self.source_dir = self.work_dir / "sources"
        self.source_dir.mkdir()

    def _source(self, filename: str, content: bytes) -> Path:
        path = self.source_dir / filename
        path.write_bytes(content)
        return path

    def _stage_on_worker(self, *, role: str, filename: str, content: bytes) -> None:
        entry = ModelBundleEntryV1(
            logical_id=f"{role}/{filename}", role=role, relative_path=_relative_path(role, filename),
            digest=ContentDigest(algorithm="sha256", hex=hashlib.sha256(content).hexdigest()),
            size_bytes=len(content),
        )
        self.model_depot.stage(entry, [content])

    def _run(self, coro):
        return asyncio.run(coro)


# -- sync view ----------------------------------------------------------------

class TestSyncView(OpsTestCase):
    def test_the_join_reports_missing_on_worker_and_digest_mismatch(self):
        missing_content = b"checkpoint bytes" * 1000
        self.repo.add(_model(
            model_id="m-missing", filename="dit.safetensors", role="checkpoint",
            file_path=str(self._source("dit.safetensors", missing_content)), content=missing_content,
        ))

        present_content = b"vae bytes" * 500
        self.repo.add(_model(
            model_id="m-present", filename="vae.safetensors", role="vae",
            file_path=str(self._source("vae.safetensors", present_content)), content=present_content,
        ))
        self._stage_on_worker(role="vae", filename="vae.safetensors", content=present_content)

        host_content = b"lora bytes" * 200
        worker_content = b"stale lora bytes!" * 100  # different size than the host's copy
        self.repo.add(_model(
            model_id="m-stale", filename="style.safetensors", role="lora",
            file_path=str(self._source("style.safetensors", host_content)), content=host_content,
        ))
        self._stage_on_worker(role="lora", filename="style.safetensors", content=worker_content)

        view = self._run(ops.sync_view(self.repo, self.transport, self.locator))
        by_id = {r["model_id"]: r for r in view["models"]}

        self.assertEqual(by_id["m-missing"]["status"], "missing")
        self.assertEqual(by_id["m-present"]["status"], "on_worker")
        self.assertEqual(by_id["m-stale"]["status"], "digest_mismatch")
        self.assertEqual(by_id["m-missing"]["relative_path"], _relative_path("checkpoint", "dit.safetensors"))
        self.assertEqual(by_id["m-present"]["relative_path"], _relative_path("vae", "vae.safetensors"))

    def test_directory_layout_models_are_excluded(self):
        self.repo.add(Model(id="m-dir", filename="gemma3", model_type="llm", is_directory=True, providers=[]))

        view = self._run(ops.sync_view(self.repo, self.transport, self.locator))
        self.assertEqual(view["models"], [])

    def test_reports_the_worker_depot_root_and_type_directory_layout(self):
        view = self._run(ops.sync_view(self.repo, self.transport, self.locator))

        self.assertEqual(view["depot_dir"], str(self.model_depot.depot_dir.resolve()))
        self.assertEqual(view["layout"]["checkpoint"], "checkpoints")
        self.assertEqual(view["layout"], dict(type_to_directory()))


# -- push -----------------------------------------------------------------

class TestPushModels(OpsTestCase):
    def test_a_missing_model_is_pushed_and_lands_on_the_depot_with_a_transfer_id(self):
        content = b"checkpoint bytes" * 5000
        self.repo.add(_model(
            model_id="m-1", filename="dit.safetensors", role="checkpoint",
            file_path=str(self._source("dit.safetensors", content)), content=content,
        ))

        results = self._run(ops.push_models(
            ["m-1"], model_repository=self.repo, transport=self.transport, model_locator=self.locator,
        ))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["model_id"], "m-1")
        self.assertIsNotNone(results[0]["transfer_id"])
        self.assertNotIn("error", results[0])

        dest = self.model_depot.depot_dir / _relative_path("checkpoint", "dit.safetensors")
        self.assertEqual(dest.read_bytes(), content)

    def test_a_model_without_a_digest_is_hashed_through_the_digest_service_before_it_is_pushed(self):
        content = b"checkpoint bytes" * 100
        path = self._source("dit.safetensors", content)
        self.repo.add(_model(model_id="m-1", filename="dit.safetensors", role="checkpoint", file_path=str(path)))
        repo = self.repo

        class Digests:
            def __init__(self):
                self.calls = []

            def ensure_digest(self, model_id, timeout=None):
                self.calls.append(model_id)
                sha = hashlib.sha256(content).hexdigest()
                repo.update_digest(model_id, sha256=sha, file_size=len(content))
                return sha

        digests = Digests()

        results = self._run(ops.push_models(
            ["m-1"], model_repository=self.repo, transport=self.transport, model_locator=self.locator,
            digests=digests,
        ))

        self.assertEqual(digests.calls, ["m-1"])
        self.assertIsNotNone(results[0]["transfer_id"])
        dest = self.model_depot.depot_dir / _relative_path("checkpoint", "dit.safetensors")
        self.assertEqual(dest.read_bytes(), content)

    def test_the_upload_runs_under_the_push_tracker_for_the_target_backend(self):
        content = b"checkpoint bytes" * 100
        self.repo.add(_model(
            model_id="m-1", filename="dit.safetensors", role="checkpoint",
            file_path=str(self._source("dit.safetensors", content)), content=content,
        ))
        tracker = RemotePushTracker()
        seen = []
        original = self.transport.upload_model

        async def observed_upload(*args, **kwargs):
            seen.append(tracker.is_pushing_to("backend-1"))
            return await original(*args, **kwargs)

        self.transport.upload_model = observed_upload

        async def scenario():
            results = await ops.push_models(
                ["m-1"], model_repository=self.repo, transport=self.transport, model_locator=self.locator,
                push_tracker=tracker, backend_id="backend-1",
            )
            await asyncio.sleep(0.2)
            return results

        results = self._run(scenario())

        self.assertEqual(seen, [True])
        self.assertIsNotNone(results[0]["transfer_id"])
        self.assertFalse(tracker.is_pushing_to("backend-1"))

    def test_an_unreadable_model_is_reported_as_an_error_for_that_model_only(self):
        content = b"checkpoint bytes" * 100
        self.repo.add(_model(
            model_id="m-ok", filename="ok.safetensors", role="checkpoint",
            file_path=str(self._source("ok.safetensors", content)), content=content,
        ))
        self.repo.add(_model(
            model_id="m-bad", filename="bad.safetensors", role="checkpoint",
            file_path=str(self._source("bad.safetensors", b"x" * 100)),
        ))

        class Digests:
            def ensure_digest(self, model_id, timeout=None):
                return None

        results = self._run(ops.push_models(
            ["m-bad", "m-ok"], model_repository=self.repo, transport=self.transport, model_locator=self.locator,
            digests=Digests(),
        ))

        by_id = {r["model_id"]: r for r in results}
        self.assertIn("could not be hashed", by_id["m-bad"]["error"])
        self.assertIsNotNone(by_id["m-ok"]["transfer_id"])

    def test_an_unknown_model_id_is_reported_without_failing_the_batch(self):
        content = b"checkpoint bytes" * 100
        self.repo.add(_model(
            model_id="m-1", filename="dit.safetensors", role="checkpoint",
            file_path=str(self._source("dit.safetensors", content)), content=content,
        ))

        results = self._run(
            ops.push_models(
                ["does-not-exist", "m-1"], model_repository=self.repo, transport=self.transport,
                model_locator=self.locator,
            )
        )

        by_id = {r["model_id"]: r for r in results}
        self.assertEqual(by_id["does-not-exist"]["error"], "model not found")
        self.assertIsNone(by_id["does-not-exist"]["transfer_id"])
        self.assertIsNotNone(by_id["m-1"]["transfer_id"])


if __name__ == "__main__":
    unittest.main()

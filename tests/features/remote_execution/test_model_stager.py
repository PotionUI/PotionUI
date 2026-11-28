from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

from src.features.downloads.models import DownloadStatus
from src.features.models.locator import ModelFileUnavailable
from src.features.models.availability_records import ModelAvailability
from src.features.models.availability_repository import model_availability_repo
from src.features.models.records import ModelInfo
from src.features.models.repository import ModelRepository
from src.features.remote_execution.model_stager import (
    AUTO_FETCH_SETTING_KEY,
    GETTING_MODELS_STATE,
    RemoteModelStager,
)
from src.features.remote_execution.records import RemoteExecutionState
from src.features.remote_execution.transfers import RemotePushTracker
from src.pipelines.outputs import ErrorGenerationOutput, ProgressGenerationOutput
from tests.features.remote_execution.test_native_remote_backend import (
    ModelAwarePipe,
    NativeRemoteBackendTestCase,
)

S = RemoteExecutionState
CONTENT = b"fake checkpoint bytes" * 5000


class FakeSettings:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def get_setting(self, key, default=None, user_id=None):
        return self.enabled if key == AUTO_FETCH_SETTING_KEY else default


class FakeLocator:
    def __init__(self):
        self.paths: Dict[str, Path] = {}

    def path_for_model(self, model_id: str) -> Path:
        path = self.paths.get(model_id)
        if path is None:
            raise ModelFileUnavailable(f"model '{model_id}' has no known location")
        return path


class FakeDownloadRows:
    def __init__(self):
        self.active: List[SimpleNamespace] = []

    def get_all(self, status=None, **_):
        return [row for row in self.active if row.status == status]


class FakeDownloads:
    def __init__(self, on_complete=None, outcome: str = "completed"):
        self.queued: List[dict] = []
        self.outcome = outcome
        self.on_complete = on_complete
        self.repo = FakeDownloadRows()
        self.polls = 0
        self.started = asyncio.Event()

    async def queue_model_download(self, **kwargs):
        self.queued.append(kwargs)
        self.started.set()
        return SimpleNamespace(id=f"dl-{len(self.queued)}")

    def get_download(self, download_id: str):
        self.polls += 1
        if self.outcome == "hang" or self.polls < 3:
            return SimpleNamespace(status=DownloadStatus.DOWNLOADING, error_message=None)
        if self.outcome == "failed":
            return SimpleNamespace(status=DownloadStatus.FAILED, error_message="HTTP 401")
        if self.on_complete is not None:
            self.on_complete()
        return SimpleNamespace(status=DownloadStatus.COMPLETED, error_message=None)


class StagerTestCase(NativeRemoteBackendTestCase):
    def setUp(self):
        super().setUp()
        self.locator = FakeLocator()
        self.push_tracker = RemotePushTracker()
        self.reindexed: List[str] = []
        ModelAwarePipe.received_file_path = None

    def _stager(self, downloads, *, enabled: bool = True) -> RemoteModelStager:
        async def reindex(backend_id: str) -> None:
            self.reindexed.append(backend_id)

        return RemoteModelStager(
            settings=FakeSettings(enabled),
            model_repository=ModelRepository(),
            model_locator=self.locator,
            downloads=downloads,
            push_tracker=self.push_tracker,
            index_backend=reindex,
            poll_interval_seconds=0,
        )

    def _model(self, filename: str, *, source: str | None, content: bytes = CONTENT) -> Path:
        path = self._register_model(role="checkpoint", filename=filename, content=content)
        model = ModelRepository().get_by_identity("checkpoint", filename, include_providers=False)
        self.locator.paths[model.id] = path
        if source is not None:
            ModelRepository().create_provider(
                ModelInfo(model_id=model.id, provider="civitai-provider", download_url=source)
            )
        return path

    def _seed_from_fetch(self) -> None:
        self._seed_worker_depot(
            self.worker_container, role="checkpoint", filename="dit.safetensors", content=CONTENT,
        )

    def _pipeline(self, generation_id: str, filename: str) -> dict:
        return {
            "generation_id": generation_id, "preset_id": "preset-1",
            "pipes": [{
                "name": "model_aware/fake", "id": "p1", "enabled": True,
                "config": {"checkpoint": {"file_path": str(Path(self.temp_dir) / "model_sources" / filename)}},
                "input": [],
            }],
        }

    def _backend_with(self, stager):
        backend = self._backend(self.worker_app)
        backend.bind_model_stager(stager=stager)
        return backend

    def _drive(self, backend, pipelines, *, steer=None, timeout=60.0):
        outputs: Dict[str, list] = {p["generation_id"]: [] for p in pipelines}
        done = {gid: asyncio.Event() for gid in outputs}
        for gid in outputs:
            self._plant_generation_row(gid)

        def emitter(gid):
            def emit(output):
                outputs[gid].append(output)
                if output is None:
                    done[gid].set()
            return emit

        async def scenario():
            for pipeline in pipelines:
                await backend.start_generation(pipeline, emitter(pipeline["generation_id"]))
            if steer is not None:
                await steer(backend, outputs)
            await asyncio.wait_for(asyncio.gather(*(e.wait() for e in done.values())), timeout=timeout)

        asyncio.run(scenario())
        return outputs


class TestFetchFromSource(StagerTestCase):
    def test_a_model_with_a_known_source_is_fetched_by_the_worker_and_the_generation_runs(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        downloads = FakeDownloads(on_complete=self._seed_from_fetch)
        backend = self._backend_with(self._stager(downloads))

        outputs = self._drive(backend, [self._pipeline("gen-fetch", "dit.safetensors")])["gen-fetch"]

        self.assertEqual(self.repo.get_by_id("gen-fetch").state, S.SUCCEEDED)
        self.assertEqual(len(downloads.queued), 1)
        request = downloads.queued[0]
        self.assertEqual(request["url"], "https://example.invalid/dit")
        self.assertEqual(request["destination_backend_id"], "remote-1")
        self.assertEqual(request["model_type"], "checkpoint")
        self.assertEqual(request["checksum_sha256"], hashlib.sha256(CONTENT).hexdigest())
        waiting = [o for o in outputs if isinstance(o, ProgressGenerationOutput) and o.state == GETTING_MODELS_STATE]
        self.assertTrue(waiting)
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)

    def test_a_failed_fetch_falls_back_to_pushing_the_local_file(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        downloads = FakeDownloads(outcome="failed")
        backend = self._backend_with(self._stager(downloads))

        self._drive(backend, [self._pipeline("gen-fallback", "dit.safetensors")])

        self.assertEqual(self.repo.get_by_id("gen-fallback").state, S.SUCCEEDED)
        self.assertEqual(len(downloads.queued), 1)
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)
        self.assertEqual(self.reindexed, ["remote-1"])


class TestPushWithoutSource(StagerTestCase):
    def test_a_model_with_no_known_source_is_pushed_without_asking_for_a_download(self):
        self._model("hand_copied.safetensors", source=None)
        downloads = FakeDownloads()
        backend = self._backend_with(self._stager(downloads))

        self._drive(backend, [self._pipeline("gen-push", "hand_copied.safetensors")])

        self.assertEqual(self.repo.get_by_id("gen-push").state, S.SUCCEEDED)
        self.assertEqual(downloads.queued, [])
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)


class TestBothPathsFail(StagerTestCase):
    def test_the_generation_fails_naming_the_model_and_pointing_at_the_models_tab(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        self.locator.paths.clear()
        downloads = FakeDownloads(outcome="failed")
        backend = self._backend_with(self._stager(downloads))

        outputs = self._drive(backend, [self._pipeline("gen-fail", "dit.safetensors")])["gen-fail"]

        row = self.repo.get_by_id("gen-fail")
        self.assertEqual(row.state, S.FAILED)
        self.assertEqual(row.error_code, "models_not_staged")
        self.assertIn("dit.safetensors", row.error_message)
        self.assertIn("Admin → Backends → Remote Worker → Models", row.error_message)
        errors = [o for o in outputs if isinstance(o, ErrorGenerationOutput)]
        self.assertEqual(len(errors), 1)


class TestSharedTransfer(StagerTestCase):
    def test_two_generations_needing_the_same_file_share_one_transfer(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        downloads = FakeDownloads(on_complete=self._seed_from_fetch)
        backend = self._backend_with(self._stager(downloads))

        self._drive(backend, [
            self._pipeline("gen-a", "dit.safetensors"),
            self._pipeline("gen-b", "dit.safetensors"),
        ])

        self.assertEqual(self.repo.get_by_id("gen-a").state, S.SUCCEEDED)
        self.assertEqual(self.repo.get_by_id("gen-b").state, S.SUCCEEDED)
        self.assertEqual(len(downloads.queued), 1)

    def test_a_download_already_running_for_that_file_is_adopted_instead_of_started_again(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        downloads = FakeDownloads(on_complete=self._seed_from_fetch)
        downloads.repo.active.append(SimpleNamespace(
            id="dl-1", status=DownloadStatus.DOWNLOADING, filename="Dit.safetensors", destination_backend_id="remote-1",
        ))
        backend = self._backend_with(self._stager(downloads))

        self._drive(backend, [self._pipeline("gen-adopt", "dit.safetensors")])

        self.assertEqual(self.repo.get_by_id("gen-adopt").state, S.SUCCEEDED)
        self.assertEqual(downloads.queued, [])


class TestSettingOff(StagerTestCase):
    def test_with_the_switch_off_a_missing_model_fails_fast_and_nothing_is_fetched_or_pushed(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        downloads = FakeDownloads(on_complete=self._seed_from_fetch)
        stager = self._stager(downloads, enabled=False)
        backend = self._backend_with(stager)

        self._drive(backend, [self._pipeline("gen-off", "dit.safetensors")])

        row = self.repo.get_by_id("gen-off")
        self.assertEqual(row.state, S.FAILED)
        self.assertEqual(row.error_code, "models_not_staged")
        self.assertEqual(
            row.error_message,
            "Models not present on worker 'Remote Worker': dit.safetensors. "
            "Sync them in Admin → Backends → Remote Worker → Models.",
        )
        self.assertEqual(downloads.queued, [])
        self.assertFalse(backend.can_obtain_models(["anything"]))


class TestCancelWhileWaiting(StagerTestCase):
    def test_cancelling_a_generation_waiting_for_models_returns_promptly_and_leaves_the_transfer_running(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        downloads = FakeDownloads(outcome="hang")
        stager = self._stager(downloads)
        backend = self._backend_with(stager)
        observed = {}

        async def steer(backend, outputs):
            await asyncio.wait_for(downloads.started.wait(), timeout=30)
            observed["tracked_while_waiting"] = self.push_tracker.is_pushing_to("remote-1")
            observed["cancelled"] = await asyncio.wait_for(backend.cancel_generation("gen-cancel-wait"), timeout=5)

        outputs = self._drive(backend, [self._pipeline("gen-cancel-wait", "dit.safetensors")], steer=steer)

        self.assertTrue(observed["tracked_while_waiting"])
        self.assertTrue(observed["cancelled"])
        self.assertEqual(self.repo.get_by_id("gen-cancel-wait").state, S.CANCELLED)
        self.assertEqual([o for o in outputs["gen-cancel-wait"] if isinstance(o, ErrorGenerationOutput)], [])
        self.assertEqual(len(downloads.queued), 1)


class TestIdleVisibility(StagerTestCase):
    def test_the_transfer_is_visible_to_the_idle_tracker_until_it_finishes(self):
        self._model("dit.safetensors", source="https://example.invalid/dit")
        seen: List[bool] = []

        def complete():
            seen.append(self.push_tracker.is_pushing_to("remote-1"))
            self._seed_from_fetch()

        downloads = FakeDownloads(on_complete=complete)
        backend = self._backend_with(self._stager(downloads))

        self._drive(backend, [self._pipeline("gen-idle", "dit.safetensors")])

        self.assertEqual(seen, [True])
        self.assertFalse(self.push_tracker.is_pushing_to("remote-1"))


class TestCanObtain(StagerTestCase):
    def test_only_models_with_a_source_or_a_local_file_can_be_obtained(self):
        self._model("a.safetensors", source="https://example.invalid/a", content=b"a" * 64)
        self._model("b.safetensors", source=None, content=b"b" * 64)
        self._model("c.safetensors", source=None, content=b"c" * 64)
        repo = ModelRepository()
        ids = {n: repo.get_by_identity("checkpoint", f"{n}.safetensors", include_providers=False).id for n in "abc"}
        self.locator.paths.pop(ids["a"])
        self.locator.paths.pop(ids["c"])
        stager = self._stager(FakeDownloads())

        self.assertTrue(stager.can_obtain([ids["a"]]))
        self.assertTrue(stager.can_obtain([ids["b"]]))
        self.assertFalse(stager.can_obtain([ids["c"]]))
        self.assertFalse(stager.can_obtain([ids["a"], ids["c"]]))
        self.assertFalse(self._stager(FakeDownloads(), enabled=False).can_obtain([ids["a"]]))

    def test_a_backend_only_asks_about_the_models_it_does_not_already_hold(self):
        self._model("a.safetensors", source=None, content=b"a" * 64)
        self._model("b.safetensors", source=None, content=b"b" * 64)
        repo = ModelRepository()
        held = repo.get_by_identity("checkpoint", "a.safetensors", include_providers=False).id
        missing = repo.get_by_identity("checkpoint", "b.safetensors", include_providers=False).id
        self.locator.paths.pop(held)
        with self.db.get_cursor() as cursor:
            cursor.execute("INSERT INTO backends (id, name, engine) VALUES ('remote-1', 'Remote Worker', 'native')")
        model_availability_repo.upsert(ModelAvailability(
            id="avail-1", model_id=held, backend_id="remote-1", ref="checkpoints/a.safetensors",
        ))
        backend = self._backend_with(self._stager(FakeDownloads()))

        self.assertTrue(backend.can_obtain_models([held, missing]))
        self.assertFalse(backend.can_obtain_models([held]))

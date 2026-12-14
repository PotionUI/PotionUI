from __future__ import annotations

import asyncio
import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List
from unittest import mock

from src.features.downloads.models import NO_PROVIDER, DownloadStatus
from src.features.models.locator import ModelFileUnavailable
from src.features.models.availability_records import ModelAvailability
from src.features.models.availability_repository import model_availability_repo
from src.features.models.records import ModelInfo
from src.features.models.repository import ModelRepository
from src.features.providers.base_provider import ProviderCapability, RemoteDownloadRef
from src.features.remote_execution import model_stager as model_stager_module
from src.features.remote_execution.known_sources import KnownDownloadSources
from src.features.remote_execution.model_stager import (
    AUTO_FETCH_SETTING_KEY,
    GETTING_MODELS_STATE,
    ModelWaitCancelled,
    RemoteModelStager,
)
from src.features.remote_execution.records import RemoteExecutionState
from src.features.remote_execution.transfers import RemotePushTracker
from src.pipelines.outputs import ErrorGenerationOutput, ProgressGenerationOutput
from src.platform.worker_protocol import ContentDigest, ModelBundleEntryV1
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


def recommendation_loader(*recommendations):
    spec = SimpleNamespace(
        name="diffusion_model", type="model", children=None,
        configuration={"model_type": "checkpoint", "recommendations": list(recommendations)},
    )
    mode = SimpleNamespace(forms=[SimpleNamespace(fields=[spec])])
    return SimpleNamespace(all=lambda: [SimpleNamespace(modes={"txt2img": mode})])


class FakeProvider:
    def __init__(self, provider_id, *, ref=None, error=None, capable=True, initialized=True):
        self.provider_id = provider_id
        self.ref = ref
        self.error = error
        self.capable = capable
        self.initialized = initialized
        self.asked: List[str] = []

    def get_metadata(self):
        return SimpleNamespace(id=self.provider_id)

    async def resolve_remote_download_by_hash(self, sha256):
        self.asked.append(sha256)
        if self.error is not None:
            raise self.error
        return self.ref


class FakeProviderRegistry:
    def __init__(self, *providers):
        self.providers = list(providers)

    def get_providers_with_capability(self, capability):
        assert capability == ProviderCapability.REMOTE_DOWNLOAD_BY_HASH
        return [provider for provider in self.providers if provider.capable]

    def is_provider_initialized(self, provider_id):
        return next(p for p in self.providers if p.provider_id == provider_id).initialized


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

    def _stager(self, downloads, *, enabled: bool = True, presets=None, providers=()) -> RemoteModelStager:
        async def reindex(backend_id: str) -> None:
            self.reindexed.append(backend_id)

        return RemoteModelStager(
            settings=FakeSettings(enabled),
            model_repository=ModelRepository(),
            model_locator=self.locator,
            downloads=downloads,
            known_sources=KnownDownloadSources(presets or recommendation_loader()),
            provider_registry=lambda: FakeProviderRegistry(*providers),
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


CONTENT_SHA = hashlib.sha256(CONTENT).hexdigest()
RECOMMENDED_URL = "https://huggingface.invalid/repo/resolve/main/dit.safetensors"


class TestFetchByChecksum(StagerTestCase):
    def _recommended(self, sha256: str, link: str = RECOMMENDED_URL):
        return recommendation_loader({"name": "dit.safetensors", "link": link, "sha256": sha256})

    def test_a_local_only_model_is_fetched_from_the_recommendation_with_the_same_checksum(self):
        self._model("renamed_dit.safetensors", source=None)
        downloads = FakeDownloads(on_complete=lambda: self._seed_worker_depot(
            self.worker_container, role="checkpoint", filename="renamed_dit.safetensors", content=CONTENT,
        ))
        backend = self._backend_with(self._stager(downloads, presets=self._recommended(CONTENT_SHA)))

        self._drive(backend, [self._pipeline("gen-sha", "renamed_dit.safetensors")])

        self.assertEqual(self.repo.get_by_id("gen-sha").state, S.SUCCEEDED)
        self.assertEqual([request["url"] for request in downloads.queued], [RECOMMENDED_URL])
        self.assertEqual(downloads.queued[0]["checksum_sha256"], CONTENT_SHA)
        self.assertEqual(self.reindexed, [])

    def test_a_recommendation_with_another_checksum_is_not_used_and_the_file_is_pushed(self):
        self._model("renamed_dit.safetensors", source=None)
        downloads = FakeDownloads()
        backend = self._backend_with(self._stager(downloads, presets=self._recommended("ab" * 32)))

        self._drive(backend, [self._pipeline("gen-other", "renamed_dit.safetensors")])

        self.assertEqual(downloads.queued, [])
        self.assertEqual(self.repo.get_by_id("gen-other").state, S.SUCCEEDED)
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)

    def test_a_recorded_provider_url_wins_over_a_recommendation(self):
        self._model("dit.safetensors", source="https://example.invalid/recorded")
        downloads = FakeDownloads(on_complete=self._seed_from_fetch)
        backend = self._backend_with(self._stager(downloads, presets=self._recommended(CONTENT_SHA)))

        self._drive(backend, [self._pipeline("gen-recorded", "dit.safetensors")])

        self.assertEqual([request["url"] for request in downloads.queued], ["https://example.invalid/recorded"])


HASH_URL = "https://cdn.invalid/signed/dit.safetensors"


class TestFetchByProviderChecksum(StagerTestCase):
    def _run(self, providers, *, source=None, presets=None, outcome="completed", gen="gen-hash"):
        self._model("renamed_dit.safetensors", source=source)
        downloads = FakeDownloads(outcome=outcome, on_complete=lambda: self._seed_worker_depot(
            self.worker_container, role="checkpoint", filename="renamed_dit.safetensors", content=CONTENT,
        ))
        backend = self._backend_with(self._stager(downloads, presets=presets, providers=providers))
        self._drive(backend, [self._pipeline(gen, "renamed_dit.safetensors")])
        return downloads

    def test_a_provider_that_finds_the_file_by_checksum_supplies_the_link_and_nothing_is_pushed(self):
        provider = FakeProvider("civitai", ref=RemoteDownloadRef(url=HASH_URL))
        downloads = self._run([provider])

        self.assertEqual(self.repo.get_by_id("gen-hash").state, S.SUCCEEDED)
        self.assertEqual(provider.asked, [CONTENT_SHA])
        self.assertEqual([request["url"] for request in downloads.queued], [HASH_URL])
        self.assertEqual(downloads.queued[0]["checksum_sha256"], CONTENT_SHA)
        self.assertEqual(downloads.queued[0]["provider_id"], NO_PROVIDER)
        self.assertEqual(self.reindexed, [])

    def test_the_queued_download_carries_no_credential(self):
        provider = FakeProvider("civitai", ref=RemoteDownloadRef(url=HASH_URL, headers={"User-Agent": "x"}))
        downloads = self._run([provider])

        request = downloads.queued[0]
        self.assertEqual(set(request), {
            "url", "model_type", "filename", "checksum_sha256", "destination_backend_id", "provider_id",
        })
        self.assertNotIn("token", request["url"].lower())

    def test_a_link_that_needs_a_credential_header_is_not_used(self):
        provider = FakeProvider("civitai", ref=RemoteDownloadRef(url=HASH_URL, headers={"Authorization": "Bearer k"}))
        downloads = self._run([provider])

        self.assertEqual(downloads.queued, [])
        self.assertEqual(self.repo.get_by_id("gen-hash").state, S.SUCCEEDED)
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)

    def test_providers_that_cannot_help_are_skipped_in_order_until_one_can(self):
        from src.features.providers.base_provider import ProviderNotFoundError
        providers = [
            FakeProvider("incapable", capable=False, ref=RemoteDownloadRef(url="https://x.invalid/a")),
            FakeProvider("stopped", initialized=False, ref=RemoteDownloadRef(url="https://x.invalid/b")),
            FakeProvider("unimplemented", error=NotImplementedError()),
            FakeProvider("missing", error=ProviderNotFoundError("nope")),
            FakeProvider("broken", error=RuntimeError("boom")),
            FakeProvider("good", ref=RemoteDownloadRef(url=HASH_URL)),
            FakeProvider("later", ref=RemoteDownloadRef(url="https://x.invalid/c")),
        ]
        downloads = self._run(providers)

        self.assertEqual([request["url"] for request in downloads.queued], [HASH_URL])
        self.assertEqual(providers[0].asked, [])
        self.assertEqual(providers[1].asked, [])
        self.assertEqual(providers[6].asked, [])
        self.assertEqual(providers[4].asked, [CONTENT_SHA])

    def test_when_every_provider_fails_the_file_is_pushed(self):
        providers = [FakeProvider("a", error=NotImplementedError()), FakeProvider("b", error=RuntimeError("down"))]
        downloads = self._run(providers)

        self.assertEqual(downloads.queued, [])
        self.assertEqual(self.repo.get_by_id("gen-hash").state, S.SUCCEEDED)
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)

    def test_a_recorded_provider_url_and_a_preset_link_both_win_over_a_checksum_lookup(self):
        provider = FakeProvider("civitai", ref=RemoteDownloadRef(url=HASH_URL))
        downloads = self._run([provider], source="https://example.invalid/recorded", gen="gen-rec")
        self.assertEqual([request["url"] for request in downloads.queued], ["https://example.invalid/recorded"])
        self.assertEqual(provider.asked, [])

    def test_a_preset_link_wins_over_a_checksum_lookup(self):
        provider = FakeProvider("civitai", ref=RemoteDownloadRef(url=HASH_URL))
        presets = recommendation_loader({"name": "dit.safetensors", "link": RECOMMENDED_URL, "sha256": CONTENT_SHA})
        downloads = self._run([provider], presets=presets, gen="gen-preset")
        self.assertEqual([request["url"] for request in downloads.queued], [RECOMMENDED_URL])
        self.assertEqual(provider.asked, [])

    def test_a_wrong_file_from_a_checksum_lookup_fails_the_fetch_says_so_and_falls_back_to_a_push(self):
        provider = FakeProvider("civitai", ref=RemoteDownloadRef(url=HASH_URL))
        with self.assertLogs("is", level="WARNING") as logs:
            downloads = self._run([provider], outcome="failed", gen="gen-wrong")

        self.assertEqual(len(downloads.queued), 1)
        self.assertEqual(self.repo.get_by_id("gen-wrong").state, S.SUCCEEDED)
        self.assertEqual(Path(ModelAwarePipe.received_file_path).read_bytes(), CONTENT)
        self.assertIn("checksum lookup", "\n".join(logs.output))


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


REL = "checkpoints/dit.safetensors"
ENTRY = ModelBundleEntryV1(
    logical_id="checkpoint/dit.safetensors", role="checkpoint", relative_path=REL,
    digest=ContentDigest(algorithm="sha256", hex=hashlib.sha256(CONTENT).hexdigest()), size_bytes=len(CONTENT),
)


class World:
    def __init__(self, volumes: Dict[str, set]):
        self.volumes = volumes
        self.pushed: List[str] = []
        self.push_error = None
        self.push_adds_file = True

    async def find_unstaged(self, manifest, transport):
        return [] if REL in self.volumes[transport] else list(manifest.entries)

    async def stage(self, manifest, transport, emit, **_):
        self.pushed.append(transport)
        if self.push_error is not None:
            raise RuntimeError(self.push_error)
        if self.push_adds_file:
            self.volumes[transport].add(REL)


class ScriptedDownloads:
    def __init__(self, world: World, destinations: Dict[str, str]):
        self.world = world
        self.destinations = destinations
        self.queued: List[dict] = []
        self.states: Dict[str, SimpleNamespace] = {}
        self.on_poll = None
        self.polled: List[str] = []
        self.cancel_calls: List[str] = []
        self.running_now = 0
        self.max_running = 0
        self.repo = SimpleNamespace(get_all=self._get_all)
        self.rows: List[SimpleNamespace] = []

    def _get_all(self, status=None, **_):
        return [row for row in self.rows if row.status == status]

    async def queue_model_download(self, **kwargs):
        self.queued.append(kwargs)
        download_id = f"dl-{len(self.queued)}"
        self.running_now += 1
        self.max_running = max(self.max_running, self.running_now)
        self.states[download_id] = SimpleNamespace(
            status=DownloadStatus.DOWNLOADING, error_message=None, downloaded_bytes=0, progress=0.0,
            backend=kwargs["destination_backend_id"],
        )
        return SimpleNamespace(id=download_id)

    def get_download(self, download_id: str):
        self.polled.append(download_id)
        if self.on_poll is not None:
            self.on_poll(download_id)
        return self.states[download_id]

    def finish(self, download_id: str, status=DownloadStatus.COMPLETED, error=None):
        state = self.states[download_id]
        state.status = status
        state.error_message = error
        if download_id.startswith("dl-"):
            self.running_now -= 1
        if status == DownloadStatus.COMPLETED:
            self.world.volumes[state.backend].add(REL)

    def cancel_download(self, download_id: str):
        self.cancel_calls.append(download_id)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds: float):
        self.now += seconds
        await asyncio.sleep(0)


class FakeModelRows:
    def __init__(self, *, url="https://example.invalid/dit", sha256="ab" * 32, file_size=10, local=True):
        self.model = SimpleNamespace(
            id="m1", is_directory=False, model_type="checkpoint", sha256=sha256, file_size=file_size,
            providers=[SimpleNamespace(download_url=url)] if url else [],
        )
        self.local = local

    def get_by_identity(self, role, filename, include_providers=False):
        return self.model

    def get_by_id(self, model_id, **_):
        return self.model

    def path_for_model(self, model_id):
        if not self.local:
            raise ModelFileUnavailable("no local copy")
        return Path("/unused")


class DirectStagerCase(unittest.IsolatedAsyncioTestCase):
    def build(self, volumes, *, stall_seconds=900.0, poll=1.0, rows=None, destinations=None):
        self.world = World(volumes)
        self.downloads = ScriptedDownloads(self.world, destinations or {})
        self.clock = FakeClock()
        self.tracker = RemotePushTracker()
        self.rows = rows or FakeModelRows()
        self.reindexed: List[str] = []

        async def reindex(backend_id):
            self.reindexed.append(backend_id)

        self.stager = RemoteModelStager(
            settings=FakeSettings(True), model_repository=self.rows, model_locator=self.rows,
            downloads=self.downloads, known_sources=KnownDownloadSources(recommendation_loader()),
            provider_registry=lambda: FakeProviderRegistry(),
            push_tracker=self.tracker, index_backend=reindex,
            poll_interval_seconds=poll, stall_seconds=stall_seconds, clock=self.clock, sleep=self.clock.sleep,
        )
        patches = [
            mock.patch.object(model_stager_module, "find_unstaged_entries", self.world.find_unstaged),
            mock.patch.object(model_stager_module, "stage_model_bundle", self.world.stage),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def ensure(self, backend_id, cancelled=None):
        cancelled = cancelled or asyncio.Event()
        task = asyncio.ensure_future(self.stager.ensure(backend_id, [ENTRY], backend_id, lambda _o: None, cancelled))
        self.addCleanup(task.cancel)
        return task

    async def settle(self, turns=30):
        for _ in range(turns):
            await asyncio.sleep(0)

    async def until_queued(self, count):
        for _ in range(1000):
            if len(self.downloads.queued) >= count:
                return
            await asyncio.sleep(0.005)
        self.fail(f"only {len(self.downloads.queued)} downloads were queued")

    async def until_followed(self, download_id):
        for _ in range(1000):
            if download_id in self.downloads.polled:
                return
            await asyncio.sleep(0.005)
        self.fail(f"{download_id} was never followed")


class TestOneTransferPerFile(DirectStagerCase):
    async def test_a_second_backend_waits_and_a_shared_volume_means_one_transfer_in_total(self):
        volume = set()
        self.build({"b1": volume, "b2": volume})
        first = self.ensure("b1")
        await self.until_queued(1)
        second = self.ensure("b2")
        await self.settle()

        self.assertEqual(len(self.downloads.queued), 1)
        self.assertTrue(self.tracker.is_pushing_to("b2"))

        self.downloads.finish("dl-1")
        self.assertEqual(await asyncio.wait_for(first, 5), [])
        self.assertEqual(await asyncio.wait_for(second, 5), [])
        self.assertEqual(len(self.downloads.queued), 1)
        self.assertEqual(self.world.pushed, [])

    async def test_separate_volumes_transfer_strictly_one_after_the_other(self):
        self.build({"b1": set(), "b2": set()})
        first = self.ensure("b1")
        await self.until_queued(1)
        second = self.ensure("b2")
        await self.settle()
        self.assertEqual(len(self.downloads.queued), 1)

        self.downloads.finish("dl-1")
        await self.until_queued(2)
        self.assertEqual(self.downloads.queued[1]["destination_backend_id"], "b2")
        self.downloads.finish("dl-2")

        self.assertEqual(await asyncio.wait_for(first, 5), [])
        self.assertEqual(await asyncio.wait_for(second, 5), [])
        self.assertEqual(self.downloads.max_running, 1)

    async def test_when_the_first_transfer_fails_the_next_in_line_still_proceeds(self):
        self.build({"b1": set(), "b2": set()})
        self.world.push_error = "no local copy of the model"
        first = self.ensure("b1")
        await self.until_queued(1)
        second = self.ensure("b2")
        await self.settle()

        self.downloads.finish("dl-1", DownloadStatus.FAILED, "HTTP 401")
        self.assertEqual(len(await asyncio.wait_for(first, 5)), 1)

        await self.until_queued(2)
        self.downloads.finish("dl-2")
        self.assertEqual(await asyncio.wait_for(second, 5), [])

    async def test_a_waiter_that_is_cancelled_does_not_disturb_the_others(self):
        self.build({"b1": set(), "b2": set(), "b3": set()})
        first = self.ensure("b1")
        await self.until_queued(1)
        cancel_second = asyncio.Event()
        second = self.ensure("b2", cancel_second)
        third = self.ensure("b3")
        await self.settle()

        cancel_second.set()
        with self.assertRaises(ModelWaitCancelled):
            await asyncio.wait_for(second, 5)
        self.assertFalse(first.done())
        self.assertFalse(third.done())

        self.downloads.finish("dl-1")
        await self.until_queued(2)
        self.downloads.finish("dl-2")
        await self.until_queued(3)
        self.downloads.finish("dl-3")
        self.assertEqual(await asyncio.wait_for(first, 5), [])
        self.assertEqual(await asyncio.wait_for(third, 5), [])
        self.assertEqual(self.downloads.max_running, 1)

    async def test_a_download_running_for_another_backend_is_waited_for_not_raced(self):
        volume = set()
        self.build({"b1": volume, "b2": volume})
        self.downloads.rows.append(SimpleNamespace(
            id="ext-1", status=DownloadStatus.DOWNLOADING, filename="DIT.safetensors", destination_backend_id="b1",
        ))
        self.downloads.states["ext-1"] = SimpleNamespace(
            status=DownloadStatus.DOWNLOADING, error_message=None, downloaded_bytes=0, progress=0.0, backend="b1",
        )
        waiting = self.ensure("b2")
        await self.until_followed("ext-1")

        self.assertEqual(self.downloads.queued, [])
        self.assertFalse(waiting.done())

        self.downloads.rows.clear()
        self.downloads.finish("ext-1")
        self.assertEqual(await asyncio.wait_for(waiting, 5), [])
        self.assertEqual(self.downloads.queued, [])
        self.assertEqual(self.world.pushed, [])

    async def test_a_failed_shared_transfer_is_forgotten_so_a_later_generation_retries(self):
        self.build({"b1": set()})
        self.world.push_error = "no local copy of the model"
        first = self.ensure("b1")
        await self.until_queued(1)
        self.downloads.finish("dl-1", DownloadStatus.FAILED, "HTTP 500")
        self.assertEqual(len(await asyncio.wait_for(first, 5)), 1)

        self.world.push_error = None
        second = self.ensure("b1")
        await self.until_queued(2)
        self.downloads.finish("dl-2")
        self.assertEqual(await asyncio.wait_for(second, 5), [])


class TestWaitCannotLastForever(DirectStagerCase):
    async def test_a_paused_download_falls_back_to_pushing_and_is_left_alone(self):
        self.build({"b1": set()})
        task = self.ensure("b1")
        await self.until_queued(1)
        self.downloads.states["dl-1"].status = DownloadStatus.PAUSED

        self.assertEqual(await asyncio.wait_for(task, 5), [])
        self.assertEqual(self.world.pushed, ["b1"])
        self.assertEqual(self.downloads.cancel_calls, [])
        self.assertEqual(self.downloads.states["dl-1"].status, DownloadStatus.PAUSED)

    async def test_a_download_that_stops_advancing_is_given_up_on_after_the_deadline(self):
        self.build({"b1": set()}, stall_seconds=900.0, poll=100.0)
        task = self.ensure("b1")

        self.assertEqual(await asyncio.wait_for(task, 5), [])
        self.assertEqual(self.world.pushed, ["b1"])
        self.assertGreaterEqual(self.clock.now, 900.0)
        self.assertEqual(self.downloads.cancel_calls, [])
        self.assertEqual(self.downloads.states["dl-1"].status, DownloadStatus.DOWNLOADING)

    async def test_a_slow_download_that_keeps_advancing_is_never_cut_off(self):
        self.build({"b1": set()}, stall_seconds=900.0, poll=100.0)
        polls = {"count": 0}

        def advance(download_id):
            polls["count"] += 1
            state = self.downloads.states[download_id]
            state.downloaded_bytes = polls["count"] * 10
            if polls["count"] >= 40:
                self.downloads.finish(download_id)

        self.downloads.on_poll = advance
        task = self.ensure("b1")

        self.assertEqual(await asyncio.wait_for(task, 5), [])
        self.assertGreater(self.clock.now, 900.0)
        self.assertEqual(self.world.pushed, [])


class TestCancelledAndFailedFetches(DirectStagerCase):
    async def test_a_download_the_user_cancelled_is_not_pushed_and_says_so(self):
        self.build({"b1": set()})
        task = self.ensure("b1")
        await self.until_queued(1)
        self.downloads.finish("dl-1", DownloadStatus.CANCELLED)

        errors = await asyncio.wait_for(task, 5)

        self.assertEqual(self.world.pushed, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("dit.safetensors", errors[0])
        self.assertIn("cancelled", errors[0])

    async def test_when_the_fetch_and_the_push_both_fail_the_message_names_both(self):
        self.build({"b1": set()})
        self.world.push_error = "no local file to send"
        task = self.ensure("b1")
        await self.until_queued(1)
        self.downloads.finish("dl-1", DownloadStatus.FAILED, "HTTP 401")

        errors = await asyncio.wait_for(task, 5)

        self.assertEqual(len(errors), 1)
        self.assertIn("HTTP 401", errors[0])
        self.assertIn("no local file to send", errors[0])

    async def test_a_failed_fetch_followed_by_a_good_push_lets_the_generation_proceed(self):
        self.build({"b1": set()})
        task = self.ensure("b1")
        await self.until_queued(1)
        self.downloads.finish("dl-1", DownloadStatus.FAILED, "HTTP 401")

        self.assertEqual(await asyncio.wait_for(task, 5), [])
        self.assertEqual(self.world.pushed, ["b1"])
        self.assertEqual(self.reindexed, ["b1"])


class TestPushFailureReason(DirectStagerCase):
    async def test_a_push_failure_with_a_blank_message_still_names_its_type(self):
        self.build({"b1": set()}, rows=FakeModelRows(url=None))
        self.world.push_error = ""
        errors = await asyncio.wait_for(self.ensure("b1"), 5)

        self.assertEqual(len(errors), 1)
        self.assertIn("RuntimeError", errors[0])

    async def test_a_push_failure_without_a_source_says_no_download_source_was_recorded(self):
        self.build({"b1": set()}, rows=FakeModelRows(url=None))
        self.world.push_error = "upload died"
        errors = await asyncio.wait_for(self.ensure("b1"), 5)

        self.assertIn("upload died", errors[0])
        self.assertIn("No download source is recorded for this file", errors[0])

    async def test_a_push_failure_after_a_failed_fetch_does_not_claim_there_was_no_source(self):
        self.build({"b1": set()})
        self.world.push_error = "upload died"
        task = self.ensure("b1")
        await self.until_queued(1)
        self.downloads.finish("dl-1", DownloadStatus.FAILED, "HTTP 401")

        errors = await asyncio.wait_for(task, 5)

        self.assertNotIn("No download source", errors[0])


class TestObtainableMatchesDispatch(DirectStagerCase):
    def can(self, **kwargs):
        self.build({"b1": set()}, rows=FakeModelRows(**kwargs))
        return self.stager.can_obtain(["m1"])

    async def test_a_url_with_no_digest_and_no_local_file_is_not_obtainable(self):
        self.assertFalse(self.can(sha256=None, file_size=None, local=False))
        self.assertFalse(self.can(sha256="ab" * 32, file_size=None, local=False))

    async def test_a_url_with_a_digest_and_size_is_obtainable(self):
        self.assertTrue(self.can(local=False))

    async def test_a_local_file_alone_is_obtainable_with_or_without_a_url(self):
        self.assertTrue(self.can(url=None, sha256=None, file_size=None, local=True))
        self.assertTrue(self.can(sha256=None, file_size=None, local=True))
        self.assertFalse(self.can(url=None, local=False))

import asyncio
from types import SimpleNamespace

import pytest

from src.features.backends.backend_config import NativeRemoteBackendConfig
from src.features.downloads.models import DownloadStatus
from src.features.model_packages import fetcher as fetcher_module
from src.features.model_packages.fetcher import ModelPackageFetcher
from src.features.model_packages.records import ModelPackage
from src.features.recipes.mode_slots import PlanApprovalError
from src.features.remote_execution.model_stager import RemoteModelStager
from src.features.remote_execution.transfers import RemotePushTracker

BACKEND = "worker-1"
SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_M = "c" * 64


def _entry(filename, sha=SHA_A, url="https://files.example/a.safetensors", model_type="checkpoint", source=None):
    hint = {"download_url": url} if url else {}
    if source:
        hint["source"] = source
    return {
        "slot_id": filename, "filename": filename, "model_type": model_type, "size_bytes": 10,
        "sha256": sha, "provider_hint": hint, "display_name": filename, "gated": False,
    }


class FakePackages:
    def __init__(self, *packages):
        self.rows = {p.id: p for p in packages}

    def get_by_id(self, package_id):
        return self.rows.get(package_id)


class FakePlanner:
    def __init__(self, files=None, failures=None, events=None):
        self.files = files or {}
        self.failures = failures or {}
        self.events = events if events is not None else []
        self.assessed = []
        self.selected = []

    def assess(self, preset_id, **kwargs):
        self.events.append("assess")
        self.assessed.append((preset_id, kwargs))
        if preset_id in self.failures:
            raise PlanApprovalError(self.failures[preset_id])
        return SimpleNamespace(
            preset_id=preset_id, modes=list(kwargs["modes"]),
            profile=SimpleNamespace(destination_backend_id=BACKEND, probed=True),
        )

    def selection_files(self, assessment, modes, extras):
        self.selected.append((assessment.preset_id, list(modes)))
        found = []
        for mode in modes:
            found.extend(self.files.get((assessment.preset_id, mode), []))
        return found


class FakeModels:
    def __init__(self, by_id=None, by_identity=None):
        self.by_id = by_id or {}
        self.by_identity = by_identity or {}

    def get_by_id(self, model_id, include_providers=True, include_tags=True):
        return self.by_id.get(model_id)

    def get_by_identity(self, model_type, filename, include_providers=True):
        return self.by_identity.get((model_type, filename))


def _model(filename="lora.safetensors", sha=SHA_M, model_type="lora"):
    return SimpleNamespace(
        id="m-1", filename=filename, model_type=model_type, sha256=sha, file_size=10, is_directory=False,
    )


class FakeDownloads:
    def __init__(self):
        self.queued = []
        self.rows = {}
        self.outcome = DownloadStatus.COMPLETED
        self.error = None
        self.gate = None
        self.repo = SimpleNamespace(get_all=self._get_all)

    def _get_all(self, status=None, **kwargs):
        return [row for row in self.rows.values() if row.status == status]

    async def queue_model_download(self, **kwargs):
        self.queued.append(kwargs)
        row = SimpleNamespace(
            id=f"dl-{len(self.queued)}", status=DownloadStatus.PENDING, filename=kwargs["filename"],
            destination_backend_id=kwargs.get("destination_backend_id"), downloaded_bytes=0, progress=0,
            error_message=None,
        )
        self.rows[row.id] = row
        return row

    def get_download(self, download_id):
        row = self.rows[download_id]
        if self.gate is None or self.gate.is_set():
            row.status = self.outcome
            row.error_message = self.error
        return row


class FakeStager:
    def __init__(self):
        self.adopted = None
        self.ensured = []
        self.errors = []

    async def adopt_download(self, backend_id, filename):
        return self.adopted

    async def ensure(self, backend_id, entries, transport, emit, cancelled):
        self.ensured.append((backend_id, [entry.relative_path for entry in entries]))
        return list(self.errors)


class FakeTransport:
    def __init__(self, present=(), depot=()):
        self.present = set(present)
        self.depot = list(depot)
        self.asked = []

    async def list_models(self):
        return list(self.depot)

    async def model_inventory(self, manifest):
        self.asked.append([entry.logical_id for entry in manifest.entries])
        return SimpleNamespace(entries=[
            SimpleNamespace(logical_id=entry.logical_id, status="present" if entry.logical_id in self.present else "missing")
            for entry in manifest.entries
        ])


class Rig:
    def __init__(self, monkeypatch, *, packages, planner=None, models=None, stager=None, downloads=None, transport=None):
        self.events = []
        self.planner = planner or FakePlanner(events=self.events)
        self.downloads = downloads or FakeDownloads()
        self.stager = stager or FakeStager()
        self.transport = transport or FakeTransport()
        self.tracker = RemotePushTracker()
        self.lines = []
        self.indexed = []
        config = NativeRemoteBackendConfig(id=BACKEND, name="Pod", base_url="https://worker:8100", worker_token="t")
        registry = SimpleNamespace(backend_config_store=SimpleNamespace(get_backend=lambda backend_id: config))
        monkeypatch.setattr(fetcher_module, "transport_for", lambda config: self.transport)

        async def index_backend(backend_id):
            self.events.append("index")
            self.indexed.append(backend_id)

        async def no_registry():
            return None

        self.fetcher = ModelPackageFetcher(
            repository=FakePackages(*packages),
            mode_planner=self.planner,
            model_repository=models or FakeModels(),
            model_locator=SimpleNamespace(),
            digests=None,
            stager=self.stager,
            downloads=self.downloads,
            backend_registry=registry,
            push_tracker=self.tracker,
            provider_registry_factory=no_registry,
            index_backend=index_backend,
            poll_interval_seconds=0,
            sleep=lambda seconds: asyncio.sleep(0),
        )

    async def report(self, message):
        self.lines.append(message)

    async def apply(self, package_ids):
        await self.fetcher.apply(BACKEND, package_ids, self.report)


async def _until(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


def _package(package_id="pkg-1", items=None, name="Starter"):
    return ModelPackage(id=package_id, name=name, items=items or [{"kind": "mode", "preset_id": "flux", "mode": "txt2img"}])


async def test_a_mode_item_queues_each_planned_file_onto_the_worker_and_reports_counts(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [
        _entry("unet.safetensors", SHA_A, "https://files.example/unet"),
        _entry("vae.safetensors", SHA_B, "https://files.example/vae", model_type="vae"),
    ]})
    rig = Rig(monkeypatch, packages=[_package()], planner=planner)

    await rig.apply(["pkg-1"])

    queued = {q["filename"]: q for q in rig.downloads.queued}
    assert set(queued) == {"unet.safetensors", "vae.safetensors"}
    assert queued["unet.safetensors"]["destination_backend_id"] == BACKEND
    assert queued["unet.safetensors"]["url"] == "https://files.example/unet"
    assert queued["unet.safetensors"]["checksum_sha256"] == SHA_A
    assert queued["vae.safetensors"]["model_type"] == "vae"
    assert planner.assessed[0][0] == "flux"
    assert planner.assessed[0][1]["modes"] == ["txt2img"]
    assert planner.assessed[0][1]["target"] == BACKEND
    assert rig.lines[0] == "Fetching model packages: 0 of 2 files"
    assert rig.lines[-1] == "Model packages: all 2 files ready"


async def test_the_backend_is_reindexed_before_anything_is_planned(monkeypatch):
    rig = Rig(monkeypatch, packages=[_package()])

    await rig.apply(["pkg-1"])

    assert rig.indexed == [BACKEND]
    assert rig.events[:2] == ["index", "assess"]


async def test_nothing_missing_says_so(monkeypatch):
    rig = Rig(monkeypatch, packages=[_package()])

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []
    assert rig.lines == ["Model packages: everything is already on the worker"]


async def test_a_download_already_running_for_the_file_is_adopted_not_started_twice(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors")]})
    stager = FakeStager()
    stager.adopted = SimpleNamespace(id="dl-existing")
    downloads = FakeDownloads()
    downloads.rows["dl-existing"] = SimpleNamespace(
        id="dl-existing", status=DownloadStatus.COMPLETED, error_message=None, downloaded_bytes=1, progress=1,
    )
    rig = Rig(monkeypatch, packages=[_package()], planner=planner, stager=stager, downloads=downloads)

    await rig.apply(["pkg-1"])

    assert downloads.queued == []
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_generation_landing_mid_prefetch_adopts_the_queued_download(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors")]})
    downloads = FakeDownloads()
    downloads.gate = asyncio.Event()
    real_stager = RemoteModelStager(
        settings=None, model_repository=None, model_locator=None, downloads=downloads, known_sources=None,
        provider_registry=lambda: None, push_tracker=RemotePushTracker(), index_backend=None,
    )
    rig = Rig(monkeypatch, packages=[_package(), _package("pkg-2", name="Again")], planner=planner,
              stager=real_stager, downloads=downloads)

    first = asyncio.create_task(rig.apply(["pkg-1"]))
    await _until(lambda: downloads.queued)
    adopted = await real_stager.adopt_download(BACKEND, "unet.safetensors")
    second = asyncio.create_task(rig.apply(["pkg-2"]))
    await asyncio.sleep(0.2)

    assert adopted is not None and adopted.id == "dl-1"
    assert len(downloads.queued) == 1
    downloads.gate.set()
    await asyncio.gather(first, second)
    assert len(downloads.queued) == 1


async def test_a_running_prefetch_counts_as_work_for_the_idle_stop(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors")]})
    downloads = FakeDownloads()
    downloads.gate = asyncio.Event()
    rig = Rig(monkeypatch, packages=[_package()], planner=planner, downloads=downloads)

    task = asyncio.create_task(rig.apply(["pkg-1"]))
    await _until(lambda: downloads.queued)

    assert rig.tracker.is_pushing_to(BACKEND) is True
    downloads.gate.set()
    await task
    assert rig.tracker.is_pushing_to(BACKEND) is False


async def test_a_failed_download_without_a_host_copy_is_a_warning_naming_the_file(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors")]})
    downloads = FakeDownloads()
    downloads.outcome = DownloadStatus.FAILED
    downloads.error = "HTTP 403 forbidden"
    rig = Rig(monkeypatch, packages=[_package()], planner=planner, downloads=downloads)

    await rig.apply(["pkg-1"])

    assert any(line.startswith("Could not fetch unet.safetensors: HTTP 403 forbidden") for line in rig.lines)
    assert rig.lines[-1] == "Model packages finished with problems: 0 of 1 files ready, 1 failed, 0 skipped"


async def test_a_file_with_no_source_falls_back_to_pushing_the_host_copy(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors", url=None)]})
    models = FakeModels(by_identity={("checkpoint", "unet.safetensors"): _model("unet.safetensors", SHA_A, "checkpoint")})
    rig = Rig(monkeypatch, packages=[_package()], planner=planner, models=models)

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []
    assert rig.stager.ensured == [(BACKEND, ["checkpoints/unet.safetensors"])]
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_failed_download_also_falls_back_to_the_host_copy(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors")]})
    models = FakeModels(by_identity={("checkpoint", "unet.safetensors"): _model("unet.safetensors", SHA_A, "checkpoint")})
    downloads = FakeDownloads()
    downloads.outcome = DownloadStatus.FAILED
    rig = Rig(monkeypatch, packages=[_package()], planner=planner, models=models, downloads=downloads)

    await rig.apply(["pkg-1"])

    assert len(rig.stager.ensured) == 1
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_file_with_no_source_and_no_host_copy_says_why(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors", url=None)]})
    rig = Rig(monkeypatch, packages=[_package()], planner=planner)

    await rig.apply(["pkg-1"])

    assert any(
        line.startswith("Could not fetch unet.safetensors: no provider registry")
        or line.startswith("Could not fetch unet.safetensors: no marketplace provider plugin")
        for line in rig.lines
    )
    assert rig.stager.ensured == []


async def test_a_model_item_missing_from_the_worker_goes_through_the_stager(monkeypatch):
    models = FakeModels(by_id={"m-1": _model()})
    rig = Rig(monkeypatch, packages=[_package(items=[{"kind": "model", "model_id": "m-1"}])], models=models)

    await rig.apply(["pkg-1"])

    assert rig.stager.ensured == [(BACKEND, ["loras/lora.safetensors"])]
    assert rig.transport.asked == [["lora/lora.safetensors"]]
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_model_item_the_worker_already_has_is_left_alone(monkeypatch):
    models = FakeModels(by_id={"m-1": _model()})
    rig = Rig(
        monkeypatch, packages=[_package(items=[{"kind": "model", "model_id": "m-1"}])], models=models,
        transport=FakeTransport(present={"lora/lora.safetensors"}),
    )

    await rig.apply(["pkg-1"])

    assert rig.stager.ensured == []
    assert rig.lines == ["Model packages: everything is already on the worker"]


async def test_a_multi_mode_item_is_planned_with_one_call_and_shared_files_download_once(monkeypatch):
    shared = _entry("unet.safetensors", SHA_A, "https://files.example/unet")
    planner = FakePlanner(files={
        ("flux", "txt2img"): [shared],
        ("flux", "img2img"): [shared, _entry("extra.safetensors", SHA_B, "https://files.example/extra")],
    })
    package = _package(items=[{"kind": "mode", "preset_id": "flux", "modes": ["txt2img", "img2img"]}])
    rig = Rig(monkeypatch, packages=[package], planner=planner)

    await rig.apply(["pkg-1"])

    assert len(planner.assessed) == 1
    assert planner.assessed[0][1]["modes"] == ["txt2img", "img2img"]
    assert planner.selected == [("flux", ["txt2img", "img2img"])]
    assert sorted(q["filename"] for q in rig.downloads.queued) == ["extra.safetensors", "unet.safetensors"]


async def test_a_stager_failure_for_a_model_item_is_reported_not_raised(monkeypatch):
    models = FakeModels(by_id={"m-1": _model()})
    stager = FakeStager()
    stager.errors = ["lora.safetensors: it did not arrive on the worker"]
    rig = Rig(monkeypatch, packages=[_package(items=[{"kind": "model", "model_id": "m-1"}])], models=models, stager=stager)

    await rig.apply(["pkg-1"])

    assert "Could not fetch lora.safetensors: it did not arrive on the worker" in rig.lines


async def test_deleted_packages_and_unplannable_items_are_skipped_with_a_warning(monkeypatch):
    planner = FakePlanner(
        files={("flux", "txt2img"): [_entry("unet.safetensors")]},
        failures={"comfy": "'worker-1' is not a place this preset can install to."},
    )
    package = _package(items=[
        {"kind": "mode", "preset_id": "flux", "modes": ["txt2img"]},
        {"kind": "mode", "preset_id": "comfy", "mode": "txt2img"},
        {"kind": "model", "model_id": "gone"},
    ])
    rig = Rig(monkeypatch, packages=[package], planner=planner)

    await rig.apply(["deleted-id", "pkg-1"])

    assert rig.lines[0] == "Model package 'deleted-id' no longer exists, skipped"
    skipped = [line for line in rig.lines if line.startswith("Skipped ")]
    assert len(skipped) == 2
    assert "comfy / txt2img" in skipped[0] and "not a place this preset can install to" in skipped[0]
    assert "model gone" in skipped[1] and "no longer exists" in skipped[1]
    assert len(rig.downloads.queued) == 1
    assert rig.lines[-1] == "Model packages finished with problems: 1 of 1 files ready, 0 failed, 2 skipped"


async def test_only_deleted_packages_do_nothing_beyond_the_warning(monkeypatch):
    rig = Rig(monkeypatch, packages=[])

    await rig.apply(["gone"])

    assert rig.lines == ["Model package 'gone' no longer exists, skipped"]
    assert rig.indexed == []


async def test_the_same_file_in_two_packages_is_fetched_once(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("unet.safetensors")]})
    rig = Rig(monkeypatch, packages=[_package(), _package("pkg-2", name="Again")], planner=planner)

    await rig.apply(["pkg-1", "pkg-2"])

    assert len(rig.downloads.queued) == 1
    assert rig.lines[0] == "Fetching model packages: 0 of 1 files"


async def test_progress_lines_are_throttled_for_large_packages(monkeypatch):
    files = [_entry(f"f{index}.safetensors", url=f"https://files.example/{index}") for index in range(40)]
    rig = Rig(monkeypatch, packages=[_package()], planner=FakePlanner(files={("flux", "txt2img"): files}))

    await rig.apply(["pkg-1"])

    counts = [line for line in rig.lines if line.startswith("Fetching model packages")]
    assert len(counts) <= 12
    assert counts[-1] == "Fetching model packages: 40 of 40 files"


class FakeSession:
    def __init__(self, disposition=None, final_url="https://dl.example/blob"):
        self.disposition = disposition
        self.final_url = final_url

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def head(self, url, allow_redirects=True):
        outer = self

        class _Response:
            headers = {"Content-Disposition": outer.disposition} if outer.disposition else {}
            url = outer.final_url

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        return _Response()


class FakeProvider:
    provider_id = "civitai"

    def __init__(self, name=None):
        self.name = name

    async def resolve_download_filename(self, session, url):
        return self.name


class FakeProviders:
    def __init__(self, provider=None):
        self.provider = provider

    def find_provider_for_url(self, url):
        return self.provider if self.provider and "civitai" in url else None

    def get_provider_metadata(self, provider_id):
        return SimpleNamespace(name="CivitAI", website="https://civitai.com")

    def get_provider_secret_keys(self, provider_id):
        return ["api_key"]

    def get_provider_current_settings(self, provider_id):
        return {}


def _link(url="https://files.example/custom-vae.safetensors", model_type="vae", **extra):
    return {"kind": "link", "url": url, "model_type": model_type, **extra}


def _with_registry(rig, registry, session=None):
    async def factory():
        return registry

    rig.fetcher._provider_registry_factory = factory
    if session is not None:
        rig.fetcher._session_factory = lambda: session


async def test_a_link_item_queues_a_download_onto_the_worker_with_its_type_name_and_digest(monkeypatch):
    item = _link(filename="my-vae.safetensors", sha256=SHA_B)
    rig = Rig(monkeypatch, packages=[_package(items=[item])])

    await rig.apply(["pkg-1"])

    assert len(rig.downloads.queued) == 1
    queued = rig.downloads.queued[0]
    assert queued["url"] == item["url"]
    assert queued["model_type"] == "vae"
    assert queued["filename"] == "my-vae.safetensors"
    assert queued["checksum_sha256"] == SHA_B
    assert queued["destination_backend_id"] == BACKEND
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_link_without_a_name_takes_it_from_the_url_path(monkeypatch):
    rig = Rig(monkeypatch, packages=[_package(items=[_link()])])

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued[0]["filename"] == "custom-vae.safetensors"
    assert rig.downloads.queued[0]["checksum_sha256"] is None


async def test_a_link_without_a_name_asks_the_provider(monkeypatch):
    url = "https://civitai.example/api/download/models/123"
    rig = Rig(monkeypatch, packages=[_package(items=[_link(url)])])
    _with_registry(rig, FakeProviders(FakeProvider("From Provider.safetensors")), FakeSession())

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued[0]["filename"] == "From Provider.safetensors"
    assert rig.downloads.queued[0]["provider_id"] == "civitai"


async def test_a_link_without_a_name_reads_content_disposition(monkeypatch):
    rig = Rig(monkeypatch, packages=[_package(items=[_link("https://dl.example/get?id=7")])])
    _with_registry(rig, None, FakeSession(disposition='attachment; filename="served.safetensors"'))

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued[0]["filename"] == "served.safetensors"


async def test_a_link_whose_name_cannot_be_found_reports_it_instead_of_guessing(monkeypatch):
    rig = Rig(monkeypatch, packages=[_package(items=[_link("https://dl.example/get?id=7")])])
    _with_registry(rig, None, FakeSession())

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []
    assert any("add one" in line and line.startswith("Could not fetch") for line in rig.lines)
    assert "1 failed" in rig.lines[-1]


async def test_a_gated_link_names_where_to_add_the_key(monkeypatch):
    url = "https://civitai.example/api/download/models/9"
    downloads = FakeDownloads()
    downloads.outcome = DownloadStatus.FAILED
    downloads.error = "Access denied (HTTP 403) fetching 'x'"
    rig = Rig(monkeypatch, packages=[_package(items=[_link(url, filename="gated.safetensors")])], downloads=downloads)
    _with_registry(rig, FakeProviders(FakeProvider()))

    await rig.apply(["pkg-1"])

    assert any("HTTP 403" in line and "add your CivitAI API key" in line for line in rig.lines)


async def test_a_model_item_with_a_link_downloads_that_file_instead_of_the_recorded_source(monkeypatch):
    models = FakeModels(by_id={"m-1": _model("lora.safetensors", model_type="lora")})
    package = _package(items=[{"kind": "model", "model_id": "m-1", "url": "https://mine.example/other.safetensors"}])
    rig = Rig(monkeypatch, packages=[package], models=models)

    await rig.apply(["pkg-1"])

    queued = rig.downloads.queued[0]
    assert queued["url"] == "https://mine.example/other.safetensors"
    assert queued["filename"] == "lora.safetensors"
    assert queued["model_type"] == "lora"
    assert queued["checksum_sha256"] == SHA_M
    assert rig.stager.ensured == []


async def test_a_link_overrides_a_preset_file_with_the_same_name_and_duplicate_links_queue_once(monkeypatch):
    planner = FakePlanner(files={("flux", "txt2img"): [_entry("vae.safetensors", model_type="vae")]})
    items = [
        {"kind": "mode", "preset_id": "flux", "modes": ["txt2img"]},
        _link("https://mine.example/vae.safetensors", filename="vae.safetensors"),
        _link("https://mine.example/vae.safetensors", filename="VAE.safetensors"),
        _link("https://mine.example/a/blob"),
        _link("https://mine.example/a/blob"),
    ]
    rig = Rig(monkeypatch, packages=[_package(items=items)], planner=planner)
    _with_registry(rig, None, FakeSession(disposition='attachment; filename="blob.safetensors"'))

    await rig.apply(["pkg-1"])

    urls = sorted(q["url"] for q in rig.downloads.queued)
    assert urls == ["https://mine.example/a/blob", "https://mine.example/vae.safetensors"]


async def test_a_link_already_on_the_worker_by_name_is_not_downloaded_again(monkeypatch):
    transport = FakeTransport(depot=[{"relative_path": "vae/my-vae.safetensors", "size_bytes": 5, "digest": None}])
    rig = Rig(monkeypatch, packages=[_package(items=[_link(filename="my-vae.safetensors")])], transport=transport)

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []
    assert "my-vae.safetensors is already on the worker" in rig.lines
    assert rig.lines[-1] == "Model packages: everything is already on the worker"


async def test_a_link_already_on_the_worker_with_the_same_digest_is_not_downloaded_again(monkeypatch):
    transport = FakeTransport(depot=[{"relative_path": "vae/my-vae.safetensors", "size_bytes": 5, "digest": SHA_B}])
    item = _link(filename="my-vae.safetensors", sha256=SHA_B)
    rig = Rig(monkeypatch, packages=[_package(items=[item])], transport=transport)

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []
    assert rig.lines[-1] == "Model packages: everything is already on the worker"


async def test_a_link_on_the_worker_with_a_different_digest_is_downloaded_again(monkeypatch):
    transport = FakeTransport(depot=[{"relative_path": "vae/my-vae.safetensors", "size_bytes": 5, "digest": SHA_A}])
    item = _link(filename="my-vae.safetensors", sha256=SHA_B)
    rig = Rig(monkeypatch, packages=[_package(items=[item])], transport=transport)

    await rig.apply(["pkg-1"])

    assert [q["filename"] for q in rig.downloads.queued] == ["my-vae.safetensors"]
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_link_absent_from_the_worker_is_downloaded_and_a_derived_name_is_checked(monkeypatch):
    transport = FakeTransport(depot=[{"relative_path": "vae/other.safetensors", "size_bytes": 5, "digest": None}])
    rig = Rig(monkeypatch, packages=[_package(items=[_link(filename="my-vae.safetensors"), _link("https://f.example/named.safetensors")])], transport=transport)

    await rig.apply(["pkg-1"])

    assert sorted(q["filename"] for q in rig.downloads.queued) == ["my-vae.safetensors", "named.safetensors"]

    transport = FakeTransport(depot=[{"relative_path": "vae/custom-vae.safetensors", "size_bytes": 5, "digest": None}])
    rig = Rig(monkeypatch, packages=[_package(items=[_link()])], transport=transport)

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []


async def test_a_running_download_for_the_linked_file_is_adopted(monkeypatch):
    stager = FakeStager()
    stager.adopted = SimpleNamespace(id="dl-existing")
    downloads = FakeDownloads()
    downloads.rows["dl-existing"] = SimpleNamespace(
        id="dl-existing", status=DownloadStatus.COMPLETED, error_message=None, downloaded_bytes=1, progress=1,
    )
    rig = Rig(monkeypatch, packages=[_package(items=[_link()])], stager=stager, downloads=downloads)

    await rig.apply(["pkg-1"])

    assert downloads.queued == []
    assert rig.lines[-1] == "Model packages: all 1 files ready"


async def test_a_model_item_without_a_link_still_goes_through_the_library_path(monkeypatch):
    models = FakeModels(by_id={"m-1": _model()})
    rig = Rig(monkeypatch, packages=[_package(items=[{"kind": "model", "model_id": "m-1"}])], models=models)

    await rig.apply(["pkg-1"])

    assert rig.downloads.queued == []
    assert rig.stager.ensured == [(BACKEND, ["loras/lora.safetensors"])]


class _SteppedDownloads(FakeDownloads):
    def __init__(self, steps):
        super().__init__()
        self.steps = steps
        self.polled = {}

    def get_download(self, download_id):
        row = self.rows[download_id]
        index = self.polled.get(download_id, 0)
        self.polled[download_id] = index + 1
        status, downloaded, total, speed = self.steps[min(index, len(self.steps) - 1)]
        row.status = status
        row.downloaded_bytes = downloaded
        row.total_bytes = total
        row.speed_bytes_per_sec = speed
        return row


class _Sink:
    def __init__(self):
        self.snapshots = []

    async def __call__(self, snapshot):
        self.snapshots.append(snapshot)


def _progress_rig(monkeypatch, downloads, files=None):
    planner = FakePlanner(files={("flux", "txt2img"): files or [
        _entry("unet.safetensors", SHA_A, "https://files.example/unet"),
        _entry("vae.safetensors", SHA_B, "https://files.example/vae", model_type="vae"),
    ]})
    return Rig(monkeypatch, packages=[_package()], planner=planner, downloads=downloads)


async def test_per_file_progress_carries_bytes_state_and_speed(monkeypatch):
    downloads = _SteppedDownloads([
        (DownloadStatus.DOWNLOADING, 4, 10, 2.0),
        (DownloadStatus.COMPLETED, 10, 10, None),
    ])
    rig = _progress_rig(monkeypatch, downloads)
    sink = _Sink()

    await rig.fetcher.apply(BACKEND, ["pkg-1"], rig.report, progress=sink)

    first, last = sink.snapshots[0], sink.snapshots[-1]
    assert first["total"] == 2
    assert first["finished"] == 0
    assert first["complete"] is False
    assert [f["state"] for f in first["files"]] == ["pending", "pending"]
    assert {f["name"] for f in first["files"]} == {"unet.safetensors", "vae.safetensors"}
    assert any(
        f["state"] == "active" and f["downloaded_bytes"] == 4 and f["speed_bytes_per_sec"] == 2.0
        for snapshot in sink.snapshots for f in snapshot["files"]
    )
    assert last["complete"] is True
    assert last["finished"] == 2
    assert last["failed"] == 0
    assert last["downloaded_bytes"] == 20
    assert last["total_bytes"] == 20
    assert [f["state"] for f in last["files"]] == ["done", "done"]


async def test_a_failed_file_is_marked_failed_in_the_final_snapshot(monkeypatch):
    downloads = FakeDownloads()
    downloads.outcome = DownloadStatus.FAILED
    downloads.error = "disk full"
    rig = _progress_rig(monkeypatch, downloads)
    sink = _Sink()

    await rig.fetcher.apply(BACKEND, ["pkg-1"], rig.report, progress=sink)

    last = sink.snapshots[-1]
    assert last["complete"] is True
    assert last["failed"] == 2
    assert [f["state"] for f in last["files"]] == ["failed", "failed"]


async def test_nothing_to_fetch_emits_no_progress(monkeypatch):
    rig = Rig(monkeypatch, packages=[_package()])
    sink = _Sink()

    await rig.fetcher.apply(BACKEND, ["pkg-1"], rig.report, progress=sink)

    assert sink.snapshots == []


async def test_a_failing_progress_sink_never_fails_the_fetch(monkeypatch):
    rig = _progress_rig(monkeypatch, FakeDownloads())

    async def broken(snapshot):
        raise RuntimeError("socket closed")

    await rig.fetcher.apply(BACKEND, ["pkg-1"], rig.report, progress=broken)

    assert rig.lines[-1] == "Model packages: all 2 files ready"


async def test_the_fetch_works_without_a_progress_sink(monkeypatch):
    rig = _progress_rig(monkeypatch, FakeDownloads())

    await rig.apply(["pkg-1"])

    assert rig.lines[-1] == "Model packages: all 2 files ready"


async def test_a_pushed_file_reports_its_planned_size_when_done(monkeypatch):
    models = FakeModels(by_id={"m-1": _model()})
    rig = Rig(monkeypatch, packages=[_package(items=[{"kind": "model", "model_id": "m-1"}])], models=models)
    sink = _Sink()

    await rig.fetcher.apply(BACKEND, ["pkg-1"], rig.report, progress=sink)

    last = sink.snapshots[-1]
    assert last["files"][0]["name"] == "lora.safetensors"
    assert last["files"][0]["state"] == "done"
    assert last["complete"] is True

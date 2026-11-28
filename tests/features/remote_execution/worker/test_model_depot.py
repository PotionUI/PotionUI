"""ModelDepot: presence/digest checking and staging against a real filesystem
depot - no torch, no model load."""

import asyncio
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from src.features.remote_execution.worker import model_depot as model_depot_module
from src.features.remote_execution.worker.model_depot import ModelDepot, ModelStagingError
from src.platform.worker_protocol import ContentDigest, ModelBundleEntryV1, ModelBundleManifestV1
from src.platform.worker_protocol.model_fetch import ModelFetchRequestV1

CONTENT = b"fake checkpoint bytes" * 100
DIGEST = hashlib.sha256(CONTENT).hexdigest()


def _entry(relative_path="checkpoint/model.safetensors", digest=DIGEST, size=len(CONTENT)):
    return ModelBundleEntryV1(
        logical_id="checkpoint/model.safetensors",
        role="checkpoint",
        relative_path=relative_path,
        digest=ContentDigest(algorithm="sha256", hex=digest),
        size_bytes=size,
    )


def _manifest(*entries):
    return ModelBundleManifestV1(
        bundle_id="bundle-1",
        bundle_digest=ContentDigest(algorithm="sha256", hex="ab" * 32),
        entries=entries,
    )


def test_inventory_reports_missing_for_an_unstaged_entry(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    response = depot.inventory(_manifest(_entry()))
    assert response.entries[0].status == "missing"


def test_stage_then_inventory_reports_present(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry()
    depot.stage(entry, [CONTENT])

    response = depot.inventory(_manifest(entry))
    assert response.entries[0].status == "present"


def test_a_file_present_without_ever_being_staged_is_verified_by_hashing(tmp_path):
    """No sidecar exists yet (e.g. a manually-placed file on the depot) - the
    depot must hash it once to decide, then trust that answer next time."""
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry()
    dest = tmp_path / entry.relative_path
    dest.parent.mkdir(parents=True)
    dest.write_bytes(CONTENT)

    response = depot.inventory(_manifest(entry))
    assert response.entries[0].status == "present"
    # the hash it just computed must now be cached as a sidecar
    sidecar = dest.with_name(dest.name + ".digest")
    assert json.loads(sidecar.read_text())["digest"] == DIGEST


def test_wrong_content_at_the_right_size_is_mismatched_not_present(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry()
    dest = tmp_path / entry.relative_path
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"x" * len(CONTENT))  # same size, wrong bytes, no sidecar

    response = depot.inventory(_manifest(entry))
    assert response.entries[0].status == "mismatched"


def test_a_size_mismatch_is_reported_without_reading_the_file(tmp_path, monkeypatch):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry()
    dest = tmp_path / entry.relative_path
    dest.parent.mkdir(parents=True)
    dest.write_bytes(CONTENT[:-1])  # one byte short

    import src.features.remote_execution.worker.model_depot as module

    def _boom(*a, **k):
        raise AssertionError("must not hash when the size already disagrees")

    monkeypatch.setattr(module, "_hash_file", _boom)

    response = depot.inventory(_manifest(entry))
    assert response.entries[0].status == "mismatched"


def test_a_trusted_sidecar_skips_hashing_entirely(tmp_path, monkeypatch):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry()
    depot.stage(entry, [CONTENT])  # writes a real, correct sidecar

    import src.features.remote_execution.worker.model_depot as module

    def _boom(*a, **k):
        raise AssertionError("a trusted sidecar must not be re-hashed")

    monkeypatch.setattr(module, "_hash_file", _boom)

    response = depot.inventory(_manifest(entry))
    assert response.entries[0].status == "present"


def test_stage_rejects_a_digest_mismatch_and_leaves_no_partial_file(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry(digest="00" * 32)

    with pytest.raises(ModelStagingError):
        depot.stage(entry, [CONTENT])

    dest = tmp_path / entry.relative_path
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_stage_rejects_more_bytes_than_declared(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry(size=4)

    with pytest.raises(ModelStagingError):
        depot.stage(entry, [CONTENT])


def test_re_staging_identical_bytes_is_a_safe_no_op(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    entry = _entry()
    depot.stage(entry, [CONTENT])
    dest = depot.stage(entry, [CONTENT])
    assert dest.read_bytes() == CONTENT


def test_a_relative_path_escaping_the_depot_is_rejected_at_construction():
    with pytest.raises(ValueError):
        _entry(relative_path="../../etc/passwd")


def test_the_depot_itself_also_refuses_an_escaping_path(tmp_path):
    """Defense in depth: even an entry that bypassed pydantic's own structural
    check (``model_construct`` skips validators, standing in for a symlink or
    any other way a resolved path could still land outside the depot) must
    still be rejected by the depot's own resolved-path containment check."""
    depot = ModelDepot(depot_dir=tmp_path)
    malicious = ModelBundleEntryV1.model_construct(
        logical_id="checkpoint/evil",
        role="checkpoint",
        relative_path="../outside.bin",
        digest=ContentDigest(algorithm="sha256", hex=DIGEST),
        size_bytes=len(CONTENT),
    )

    with pytest.raises(ModelStagingError):
        depot.stage(malicious, [CONTENT])


def test_entry_for_returns_none_for_an_unregistered_bundle(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    assert depot.entry_for("never-registered", "checkpoint/model.safetensors") is None


def test_entry_for_finds_an_entry_after_inventory_registered_its_manifest(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)
    manifest = _manifest(_entry())
    depot.inventory(manifest)

    found = depot.entry_for(manifest.bundle_id, "checkpoint/model.safetensors")
    assert found is not None
    assert found.relative_path == "checkpoint/model.safetensors"


def _fetch_request(relative_path="checkpoint/model.safetensors"):
    return ModelFetchRequestV1(
        relative_path=relative_path,
        expected_digest=ContentDigest(algorithm="sha256", hex=DIGEST),
        expected_size=len(CONTENT),
        url="https://example.invalid/model.safetensors",
    )


def _slow_upstream(depot_dir, observed=None):
    async def body():
        third = len(CONTENT) // 3
        for start in range(0, len(CONTENT), third):
            yield CONTENT[start:start + third]
            if observed is not None:
                observed.append(sorted(p.name for p in Path(depot_dir).rglob("*") if p.is_file()))
            await asyncio.sleep(0)

    return httpx.MockTransport(lambda request: httpx.Response(200, content=body()))


def _leftovers(depot_dir):
    return sorted(p.name for p in Path(depot_dir).rglob("*") if p.is_file() and p.name.endswith(".part"))


async def test_two_fetches_of_one_file_into_one_depot_both_finish_with_a_correct_file(tmp_path, monkeypatch):
    monkeypatch.setattr(model_depot_module, "_FETCH_CHUNK_BYTES", 300)
    depot = ModelDepot(depot_dir=tmp_path, http_transport=_slow_upstream(tmp_path))
    request = _fetch_request()
    first, second = depot.start_fetch(request), depot.start_fetch(request)

    await asyncio.gather(depot.run_fetch(first.id, request), depot.run_fetch(second.id, request))

    assert depot.transfers.get(first.id).state == "completed"
    assert depot.transfers.get(second.id).state == "completed"
    assert (tmp_path / request.relative_path).read_bytes() == CONTENT
    assert depot.inventory(_manifest(_entry())).entries[0].status == "present"
    assert _leftovers(tmp_path) == []


async def test_a_fetch_in_flight_is_invisible_to_the_listing_and_the_inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(model_depot_module, "_FETCH_CHUNK_BYTES", 300)
    observed = []
    depot = ModelDepot(depot_dir=tmp_path, http_transport=_slow_upstream(tmp_path, observed))
    request = _fetch_request()
    transfer = depot.start_fetch(request)
    listings = []
    statuses = []

    async def watch():
        for _ in range(3):
            await asyncio.sleep(0)
            listings.append(depot.list_entries())
            statuses.append(depot.inventory(_manifest(_entry())).entries[0].status)

    await asyncio.gather(depot.run_fetch(transfer.id, request), watch())

    assert any(any(name.endswith(".part") for name in names) for names in observed)
    assert listings[0] == [] and statuses[0] == "missing"


async def test_a_rename_that_fails_ends_the_fetch_as_failed_and_leaves_no_temp_file(tmp_path, monkeypatch):
    depot = ModelDepot(depot_dir=tmp_path, http_transport=_slow_upstream(tmp_path))
    request = _fetch_request()
    transfer = depot.start_fetch(request)

    def refuse(self, target):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "replace", refuse)

    await asyncio.wait_for(depot.run_fetch(transfer.id, request), timeout=5)

    finished = depot.transfers.get(transfer.id)
    assert finished.state == "failed"
    assert "denied" in finished.error
    assert _leftovers(tmp_path) == []
    assert not (tmp_path / request.relative_path).exists()


def test_a_rename_that_fails_makes_stage_raise_and_leaves_no_temp_file(tmp_path, monkeypatch):
    depot = ModelDepot(depot_dir=tmp_path)

    def refuse(self, target):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "replace", refuse)

    with pytest.raises(ModelStagingError):
        depot.stage(_entry(), [CONTENT])

    assert _leftovers(tmp_path) == []


def test_a_rename_refused_onto_an_identical_verified_file_still_counts_as_published(tmp_path, monkeypatch):
    depot = ModelDepot(depot_dir=tmp_path)
    depot.stage(_entry(), [CONTENT])

    def refuse(self, target):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "replace", refuse)

    dest = depot.stage(_entry(), [CONTENT])

    assert dest.read_bytes() == CONTENT
    assert _leftovers(tmp_path) == []


def test_two_stages_of_one_file_interleaved_on_a_shared_disk_both_succeed_with_a_correct_file(tmp_path):
    first_depot = ModelDepot(depot_dir=tmp_path)
    second_depot = ModelDepot(depot_dir=tmp_path)
    half = len(CONTENT) // 2

    def first_stream():
        yield CONTENT[:half]
        second_depot.stage(_entry(), [CONTENT[:half], CONTENT[half:]])
        yield CONTENT[half:]

    dest = first_depot.stage(_entry(), first_stream())

    assert dest.read_bytes() == CONTENT
    assert first_depot.inventory(_manifest(_entry())).entries[0].status == "present"
    assert _leftovers(tmp_path) == []


def test_a_failed_stage_removes_its_own_temp_file(tmp_path):
    depot = ModelDepot(depot_dir=tmp_path)

    with pytest.raises(ModelStagingError):
        depot.stage(_entry(digest="00" * 32), [CONTENT])

    assert _leftovers(tmp_path) == []

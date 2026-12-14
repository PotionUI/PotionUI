"""build_model_bundle: turning a processed pipeline's model references into a
real ModelBundleManifestV1."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional

from src.features.models.locator import ModelFileUnavailable
from src.features.models.records import Model
from src.features.remote_execution.model_bundle_builder import (
    ModelBundleResolutionError,
    build_model_bundle,
)
from src.platform.worker_protocol import ProcessedPipeV1


class FakeModelRepository:
    """A `get_by_file_path`/`update_digest` stand-in - no database, no filesystem.

    `rows` is the source of truth (keyed by the physical path a pipe config
    would carry); `get_by_file_path` hands back a fresh `Model` each call,
    mirroring a real repository read. `digest_writes` records every
    `update_digest` call so a test can assert a second bundle build does not
    re-hash an already-digested model.
    """

    def __init__(self):
        self.rows: Dict[str, dict] = {}
        self.identity_rows: Dict[tuple, dict] = {}
        self.paths_by_id: Dict[str, str] = {}
        self.lookups: list = []
        self.digest_writes: list = []

    def register(self, file_path: str, **fields) -> None:
        self.rows[file_path] = dict(fields)
        if fields.get("id"):
            self.paths_by_id[fields["id"]] = file_path

    def register_identity(self, model_type: str, filename: str, file_path: Optional[str] = None, **fields) -> None:
        self.identity_rows[(model_type, filename)] = {
            "model_type": model_type, "filename": filename, **fields,
        }
        if file_path and fields.get("id"):
            self.paths_by_id[fields["id"]] = file_path

    def get_by_file_path(self, file_path: str, include_providers: bool = True) -> Optional[Model]:
        self.lookups.append(file_path)
        fields = self.rows.get(file_path)
        return Model(**fields) if fields is not None else None

    def get_by_identity(
        self, model_type: str, filename: str, include_providers: bool = True
    ) -> Optional[Model]:
        fields = self.identity_rows.get((model_type, filename))
        return Model(**fields) if fields is not None else None

    def update_digest(self, model_id: str, *, sha256: str, file_size: int) -> bool:
        self.digest_writes.append((model_id, sha256, file_size))
        for fields in list(self.rows.values()) + list(self.identity_rows.values()):
            if fields.get("id") == model_id:
                fields["sha256"] = sha256
                fields["file_size"] = file_size
                return True
        return False


class FakeDigests:
    def __init__(self, repo: "FakeModelRepository", locator: "FakeModelLocator", unreadable: bool = False):
        self._repo = repo
        self._locator = locator
        self._unreadable = unreadable
        self.ensure_calls: list = []

    def ensure_digest(self, model_id: str, timeout=None) -> Optional[str]:
        self.ensure_calls.append(model_id)
        if self._unreadable:
            return None
        path = self._locator.path_for_model(model_id)
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        for fields in list(self._repo.rows.values()) + list(self._repo.identity_rows.values()):
            if fields.get("id") == model_id:
                fields["sha256"] = sha256
                fields["file_size"] = path.stat().st_size
        return sha256


class FakeModelLocator:
    def __init__(self, repo: FakeModelRepository):
        self._repo = repo

    def model_for_path(self, path) -> Optional[Model]:
        return self._repo.get_by_file_path(str(path))

    def path_for_model(self, model_id: str) -> Path:
        file_path = self._repo.paths_by_id.get(model_id)
        if not file_path:
            raise ModelFileUnavailable(f"model '{model_id}' has no known location")
        path = Path(file_path)
        if path.is_file():
            return path
        raise ModelFileUnavailable(f"model '{model_id}' has no present copy reachable on any root")


def _pipe(pipe_id: str, config: dict) -> ProcessedPipeV1:
    return ProcessedPipeV1(pipe_id=pipe_id, pipe_type="model_loader", enabled=True, config=config, inputs={})


def _bundle(pipes, repo: FakeModelRepository, with_digests: bool = True, unreadable: bool = False):
    locator = FakeModelLocator(repo)
    digests = FakeDigests(repo, locator, unreadable) if with_digests else None
    bundle = build_model_bundle(pipes, model_repository=repo, model_locator=locator, digests=digests)
    repo.last_digests = digests
    return bundle


class TestEmptyPipeline(unittest.TestCase):
    def test_no_model_references_produces_an_empty_deterministic_bundle(self):
        repo = FakeModelRepository()
        bundle = _bundle([_pipe("p1", {"device": "cuda"})], repo)

        self.assertEqual(bundle.entries, ())
        self.assertEqual(bundle.total_size_bytes, 0)
        self.assertEqual(repo.lookups, [])

        again = _bundle([_pipe("p1", {"device": "cuda"})], repo)
        self.assertEqual(bundle.bundle_digest, again.bundle_digest)


class TestResolvedEntries(unittest.TestCase):
    def setUp(self):
        self.repo = FakeModelRepository()
        self.repo.register(
            "/models/checkpoints/dit.safetensors", id="m-dit", filename="dit.safetensors",
            model_type="diffusion_model", sha256="a" * 64, file_size=1000,
        )
        self.repo.register(
            "/models/vae/vae.safetensors", id="m-vae", filename="vae.safetensors",
            model_type="vae", sha256="b" * 64, file_size=200,
        )

    def test_each_referenced_file_becomes_an_entry_with_role_and_digest(self):
        pipe = _pipe("p1", {
            "diffusion_model": {"file_path": "/models/checkpoints/dit.safetensors", "name": "dit"},
            "vae": {"file_path": "/models/vae/vae.safetensors", "name": "vae"},
        })
        bundle = _bundle([pipe], self.repo)

        self.assertEqual(len(bundle.entries), 2)
        by_id = {e.logical_id: e for e in bundle.entries}
        dit = by_id["diffusion_model/dit.safetensors"]
        self.assertEqual(dit.role, "diffusion_model")
        self.assertEqual(dit.relative_path, "diffusion_models/dit.safetensors")
        self.assertEqual(dit.digest.hex, "a" * 64)
        self.assertEqual(dit.size_bytes, 1000)
        vae = by_id["vae/vae.safetensors"]
        self.assertEqual(vae.relative_path, "vae/vae.safetensors")
        self.assertEqual(bundle.total_size_bytes, 1200)

    def test_the_same_file_referenced_twice_dedups_to_one_entry(self):
        pipe_a = _pipe("p1", {"diffusion_model": {"file_path": "/models/checkpoints/dit.safetensors"}})
        pipe_b = _pipe("p2", {"unet": {"file_path": "/models/checkpoints/dit.safetensors"}})
        bundle = _bundle([pipe_a, pipe_b], self.repo)

        self.assertEqual(len(bundle.entries), 1)
        self.assertEqual(self.repo.lookups, ["/models/checkpoints/dit.safetensors"])

    def test_output_is_deterministic_regardless_of_pipe_order(self):
        pipe = _pipe("p1", {
            "diffusion_model": {"file_path": "/models/checkpoints/dit.safetensors"},
            "vae": {"file_path": "/models/vae/vae.safetensors"},
        })
        forward = _bundle([pipe], self.repo)

        reordered_pipe = _pipe("p1", {
            "vae": {"file_path": "/models/vae/vae.safetensors"},
            "diffusion_model": {"file_path": "/models/checkpoints/dit.safetensors"},
        })
        backward = _bundle([reordered_pipe], self.repo)

        self.assertEqual(forward.bundle_digest, backward.bundle_digest)
        self.assertEqual([e.logical_id for e in forward.entries], [e.logical_id for e in backward.entries])


class TestLoraWeightFiltering(unittest.TestCase):
    def test_a_zero_weight_lora_is_skipped_without_even_looking_it_up(self):
        repo = FakeModelRepository()
        pipe = _pipe("p1", {
            "loras": [{"file_path": "/models/loras/disabled.safetensors", "weight": 0.0}],
        })
        bundle = _bundle([pipe], repo)

        self.assertEqual(bundle.entries, ())
        self.assertEqual(repo.lookups, [])

    def test_a_nonzero_weight_lora_is_resolved_normally(self):
        repo = FakeModelRepository()
        repo.register(
            "/models/loras/active.safetensors", id="m-lora", filename="active.safetensors",
            model_type="lora", sha256="c" * 64, file_size=50,
        )
        pipe = _pipe("p1", {
            "loras": [{"file_path": "/models/loras/active.safetensors", "weight": 0.8}],
        })
        bundle = _bundle([pipe], repo)

        self.assertEqual(len(bundle.entries), 1)
        self.assertEqual(bundle.entries[0].role, "lora")


class TestMissingDigest(unittest.TestCase):
    def test_an_unindexed_model_path_fails_loudly_rather_than_hashing(self):
        repo = FakeModelRepository()
        pipe = _pipe("p1", {"diffusion_model": {"file_path": "/models/checkpoints/unknown.safetensors"}})

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([pipe], repo)
        self.assertIn("not indexed", str(ctx.exception))

    def test_a_bare_filename_with_no_model_row_says_it_is_not_in_the_library(self):
        repo = FakeModelRepository()
        pipe = _pipe("p1", {"diffusion_model": {"file_path": "krea2_turbo_fp8_scaled.safetensors"}})

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([pipe], repo)
        message = str(ctx.exception)
        self.assertIn("'krea2_turbo_fp8_scaled.safetensors' is not in the library", message)
        self.assertNotIn("not indexed", message)

    def test_a_remote_only_model_resolves_by_identity_from_its_depot_relative_path(self):
        repo = FakeModelRepository()
        repo.register_identity(
            "diffusion_model", "anima_aesthetic_1_1.safetensors",
            id="m-remote", sha256="b" * 64, file_size=5600,
        )
        pipe = _pipe("p1", {
            "diffusion_model": {"file_path": "diffusion_models/anima_aesthetic_1_1.safetensors"}
        })

        bundle = _bundle([pipe], repo)

        self.assertEqual(len(bundle.entries), 1)
        entry = bundle.entries[0]
        self.assertEqual(entry.logical_id, "diffusion_model/anima_aesthetic_1_1.safetensors")
        self.assertEqual(entry.relative_path, "diffusion_models/anima_aesthetic_1_1.safetensors")
        self.assertEqual(entry.digest.hex, "b" * 64)
        self.assertEqual(repo.digest_writes, [])

    def test_a_locally_indexed_model_referenced_by_its_remote_depot_ref_resolves_by_identity(self):
        repo = FakeModelRepository()
        repo.register_identity(
            "diffusion_model", "anima_aesthetic_1_1.safetensors",
            id="m-local", file_path="/srv/models/diffusion_models/anima_aesthetic_1_1.safetensors",
            sha256="c" * 64, file_size=5600,
        )
        pipe = _pipe("p1", {
            "diffusion_model": {"file_path": "diffusion_models/anima_aesthetic_1_1.safetensors"}
        })

        bundle = _bundle([pipe], repo)

        self.assertEqual(len(bundle.entries), 1)
        self.assertEqual(bundle.entries[0].digest.hex, "c" * 64)

    def test_a_remote_only_model_without_a_digest_refuses_with_a_named_remedy(self):
        repo = FakeModelRepository()
        repo.register_identity(
            "diffusion_model", "dropped_via_ssh.safetensors",
            id="m-ssh", sha256=None, file_size=None,
        )
        pipe = _pipe("p1", {
            "diffusion_model": {"file_path": "diffusion_models/dropped_via_ssh.safetensors"}
        })

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([pipe], repo)
        self.assertIn("no local file to hash", str(ctx.exception))

    def test_a_missing_digest_is_hashed_and_persisted_and_dispatch_proceeds(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"checkpoint bytes")
        expected_digest = hashlib.sha256(b"checkpoint bytes").hexdigest()

        repo = FakeModelRepository()
        repo.register(
            path, id="m-nd", filename="no_digest.safetensors",
            model_type="checkpoint", sha256=None, file_size=None,
        )
        pipe = _pipe("p1", {"diffusion_model": {"file_path": path}})

        bundle = _bundle([pipe], repo)

        self.assertEqual(len(bundle.entries), 1)
        self.assertEqual(bundle.entries[0].digest.hex, expected_digest)
        self.assertEqual(bundle.entries[0].size_bytes, len(b"checkpoint bytes"))
        self.assertEqual(repo.last_digests.ensure_calls, ["m-nd"])

    def test_a_second_build_does_not_rehash_an_already_digested_model(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"checkpoint bytes")

        repo = FakeModelRepository()
        repo.register(
            path, id="m-nd", filename="no_digest.safetensors",
            model_type="checkpoint", sha256=None, file_size=None,
        )
        pipe = _pipe("p1", {"diffusion_model": {"file_path": path}})

        _bundle([pipe], repo)
        first_calls = list(repo.last_digests.ensure_calls)
        _bundle([pipe], repo)

        self.assertEqual(first_calls, ["m-nd"])
        self.assertEqual(repo.last_digests.ensure_calls, [])

    def test_a_missing_digest_for_a_file_absent_on_disk_still_refuses(self):
        repo = FakeModelRepository()
        repo.register(
            "/models/checkpoints/gone.safetensors", id="m-gone", filename="gone.safetensors",
            model_type="checkpoint", sha256=None, file_size=None,
        )
        pipe = _pipe("p1", {"diffusion_model": {"file_path": "/models/checkpoints/gone.safetensors"}})

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([pipe], repo)
        self.assertIn("no local file to hash", str(ctx.exception))
        self.assertEqual(repo.digest_writes, [])

    def test_a_missing_digest_with_no_digest_service_refuses_plainly(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"checkpoint bytes")
        repo = FakeModelRepository()
        repo.register(path, id="m-nd", filename="no_digest.safetensors", model_type="checkpoint", sha256=None, file_size=None)

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([_pipe("p1", {"diffusion_model": {"file_path": path}})], repo, with_digests=False)
        self.assertIn("no digest service", str(ctx.exception))

    def test_a_file_the_digest_service_cannot_read_refuses_and_names_the_path(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"checkpoint bytes")
        repo = FakeModelRepository()
        repo.register(path, id="m-nd", filename="no_digest.safetensors", model_type="checkpoint", sha256=None, file_size=None)

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([_pipe("p1", {"diffusion_model": {"file_path": path}})], repo, unreadable=True)
        self.assertIn("could not be hashed", str(ctx.exception))
        self.assertIn(path, str(ctx.exception))

    def test_a_model_with_a_digest_but_no_recorded_size_gets_its_size_without_a_second_hash(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"checkpoint bytes")
        repo = FakeModelRepository()
        repo.register(path, id="m-ds", filename="x.safetensors", model_type="checkpoint", sha256="e" * 64, file_size=None)

        bundle = _bundle([_pipe("p1", {"diffusion_model": {"file_path": path}})], repo)

        self.assertEqual(bundle.entries[0].size_bytes, len(b"checkpoint bytes"))
        self.assertEqual(repo.last_digests.ensure_calls, [])
        self.assertEqual(repo.digest_writes, [("m-ds", "e" * 64, len(b"checkpoint bytes"))])

    def test_a_directory_layout_model_fails_loudly_rather_than_a_wrong_entry(self):
        repo = FakeModelRepository()
        repo.register(
            "/models/llm/gemma3", id="m-dir", filename="gemma3",
            model_type="llm", sha256="d" * 64, file_size=9999, is_directory=True,
        )
        pipe = _pipe("p1", {"text_encoder": {"file_path": "/models/llm/gemma3"}})

        with self.assertRaises(ModelBundleResolutionError) as ctx:
            _bundle([pipe], repo)
        self.assertIn("directory", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

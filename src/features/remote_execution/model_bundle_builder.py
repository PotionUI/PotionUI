"""Turning a processed pipeline's model references into a real model bundle.

``RemoteNativeBackend`` dispatches a pipeline it built for THIS host's own
model depot - every ``{"file_path": ..., "name": ...}`` dict a model-picker
field wrote into a pipe's config is a path on this host's filesystem
(``package_assembly``'s "model paths stay verbatim" note). Before this
module, nothing turned that set of paths into the
:class:`~src.platform.worker_protocol.ModelBundleManifestV1` an execution
package carries - ``RemoteNativeBackend`` sent an always-empty one.

A model with no recorded digest gets hashed here, once, through the digest
service, which records it so later dispatches skip straight to the stored
value. This function blocks while a file is hashed - the caller runs it off
the event loop.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple

from src.features.models.locator import ModelFileUnavailable, ModelLocator
from src.features.models.records import Model
from src.features.models.repository import ModelRepository
from src.features.models.repository import model_repo as _default_model_repo
from src.platform.filesystem.model_types import (
    UNDEFINED_MODEL_TYPE,
    directory_to_type,
    type_to_directory,
)
from src.platform.worker_protocol import (
    ContentDigest,
    ModelBundleEntryV1,
    ModelBundleManifestV1,
    ProcessedPipeV1,
)

_DIGEST_ALGORITHM = "sha256"


class ModelBundleResolutionError(RuntimeError):
    """A model a pipeline references cannot be turned into a bundle entry."""


def build_model_bundle(
    processed_pipes: Sequence[ProcessedPipeV1],
    *,
    model_repository: Optional[ModelRepository] = None,
    model_locator: ModelLocator,
    digests: Optional[Any] = None,
) -> ModelBundleManifestV1:
    """The bundle for every model file ``processed_pipes`` actually references.

    Walks each pipe's ``config`` (never ``inputs`` - that's provider wiring,
    not model selection) for the same ``{"file_path": ...}`` leaf shape every
    model-picker field writes, across every native model-loader family and
    the legacy checkpoint/controlnet loaders alike. A list entry that also
    carries a ``weight``/``strength`` key (the LoRA-stack shape) is skipped
    when that value is zero - mirroring ``loader_helpers.active_loras`` - so
    a LoRA slot a user picked and then disabled does not force a digest
    requirement on a file the pipeline will never actually load.

    Deduplicated by the resolved model's identity (``model_type/filename``),
    not by the raw path string, so the same model referenced from two pipes
    becomes one bundle entry. Deterministic: entries are sorted by
    ``logical_id`` before the bundle digest is computed, so the same
    pipeline always produces the same manifest bytes.
    """
    repo = model_repository or _default_model_repo
    entries: Dict[str, ModelBundleEntryV1] = {}
    seen_paths: set = set()

    for pipe in processed_pipes:
        for file_path in _referenced_paths(pipe.config):
            if file_path in seen_paths:
                continue
            seen_paths.add(file_path)
            entry = _entry_for(file_path, repo, model_locator, digests)
            entries[entry.logical_id] = entry

    return build_bundle_manifest(entries.values())


def build_bundle_manifest(entries: Iterable[ModelBundleEntryV1]) -> ModelBundleManifestV1:
    """A deterministic manifest for an already-resolved set of entries -
    the tail half of `build_model_bundle`, exposed for callers (the admin
    model-push op) that resolve entries by model id rather than by walking a
    pipeline."""
    ordered = tuple(sorted(entries, key=lambda e: e.logical_id))
    digest = _bundle_digest(ordered)
    return ModelBundleManifestV1(
        bundle_id=f"bundle-{digest.hex[:32]}",
        bundle_digest=digest,
        entries=ordered,
    )


def _referenced_paths(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        file_path = value.get("file_path")
        if isinstance(file_path, str) and file_path.strip():
            if not _is_disabled(value):
                yield file_path
            return
        for item in value.values():
            yield from _referenced_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from _referenced_paths(item)


def _is_disabled(entry: Dict[str, Any]) -> bool:
    if "weight" not in entry and "strength" not in entry:
        return False
    try:
        return float(entry.get("weight", entry.get("strength"))) == 0.0
    except (TypeError, ValueError):
        return False


def _entry_for(
    file_path: str, repo: ModelRepository, locator: ModelLocator, digests: Optional[Any]
) -> ModelBundleEntryV1:
    model: Optional[Model] = locator.model_for_path(file_path)
    if model is None:
        model = _by_identity(file_path, repo)
    if model is None and "/" not in file_path.replace("\\", "/"):
        raise ModelBundleResolutionError(
            f"Model file {file_path!r} is not in the library. Download it, or pick an "
            "installed model, before running on a remote GPU."
        )
    if model is None:
        raise ModelBundleResolutionError(
            f"Pipeline references model file {file_path!r}, which is not indexed. "
            "Re-index its location before dispatching to a remote worker."
        )
    return resolve_bundle_entry(model, repo, locator, digests)


def _by_identity(file_path: str, repo: ModelRepository) -> Optional[Model]:
    """When the executing backend is remote, `resolve_form_model_refs` writes
    that backend's availability ref - the depot-relative
    `{type_directory}/{filename}` - which never equals the row's local
    `file_path` (and a remote-only row has none at all). Both reduce to the
    `(model_type, filename)` identity the catalog is keyed on."""
    parts = file_path.replace("\\", "/").strip("/").split("/")
    if len(parts) == 3 and parts[0] == "models":
        parts = parts[1:]
    if len(parts) != 2:
        return None
    model_type = directory_to_type().get(parts[0])
    if model_type is None:
        return None
    return repo.get_by_identity(model_type, parts[1], include_providers=False)


def depot_relative_path(role: str, filename: str) -> str:
    return f"{type_to_directory().get(role, role)}/{filename}"


def resolve_bundle_entry(
    model: Model, repo: ModelRepository, locator: ModelLocator, digests: Optional[Any] = None
) -> ModelBundleEntryV1:
    """The bundle entry for an already-resolved model row, hashing it on
    demand if it has never been hashed. Shared by pipeline bundling
    (`_entry_for`) and the admin model-push op, which resolves a model by id
    rather than by the file path a pipe config carries."""
    if model.model_type == UNDEFINED_MODEL_TYPE:
        raise ModelBundleResolutionError(
            f"Model {model.filename!r} needs a type before it can be bundled (Admin → Models → Needs a type)."
        )
    if model.is_directory:
        try:
            location = str(locator.path_for_model(model.id))
        except ModelFileUnavailable:
            location = "unknown location"
        raise ModelBundleResolutionError(
            f"Model {model.filename!r} ({location}) is an HF-layout directory model - "
            "remote bundling of directory models is not implemented; it needs per-shard "
            "entries, not a single-file digest."
        )
    if not model.sha256 or model.file_size is None:
        model.sha256, model.file_size = _ensure_digest_and_size(model, repo, locator, digests)

    role = model.model_type or "unknown"
    return ModelBundleEntryV1(
        logical_id=f"{role}/{model.filename}",
        role=role,
        relative_path=depot_relative_path(role, model.filename),
        digest=ContentDigest(algorithm=_DIGEST_ALGORITHM, hex=model.sha256),
        size_bytes=model.file_size,
    )


def _ensure_digest_and_size(
    model: Model, repo: ModelRepository, locator: ModelLocator, digests: Optional[Any]
) -> Tuple[str, int]:
    try:
        path = locator.path_for_model(model.id)
    except ModelFileUnavailable as exc:
        raise ModelBundleResolutionError(
            f"Model {model.filename!r} has no recorded digest and no local file to hash "
            f"({exc.reason}) - re-fetch it via the Downloader, or re-index the backend once "
            "the worker has a digest for it."
        ) from exc
    sha256 = model.sha256
    if not sha256:
        if digests is None:
            raise ModelBundleResolutionError(
                f"Model {model.filename!r} has no recorded digest and no digest service to make one."
            )
        sha256 = digests.ensure_digest(model.id)
        if not sha256:
            raise ModelBundleResolutionError(
                f"Model {model.filename!r} could not be hashed ({path}) - check that the file is readable."
            )
    file_size = path.stat().st_size
    if model.file_size != file_size:
        repo.update_digest(model.id, sha256=sha256, file_size=file_size)
    return sha256, file_size


def _bundle_digest(entries: Tuple[ModelBundleEntryV1, ...]) -> ContentDigest:
    canonical = json.dumps(
        [entry.model_dump(mode="json") for entry in entries],
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return ContentDigest(algorithm=_DIGEST_ALGORITHM, hex=hashlib.sha256(canonical).hexdigest())

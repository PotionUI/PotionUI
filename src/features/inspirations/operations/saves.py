"""Save-to-library and unsave operations."""
import logging
import uuid
from pathlib import Path

from src.platform.http.errors import InvalidInputError, NotFoundError
from src.features.inspirations.collaborators import InspirationCollaborators
from src.features.inspirations.storage import inspiration_media_key
from src.features.media.records import Upload
from src.platform.filesystem.active_content import (
    SVG_MEDIA_TYPE,
    VECTOR_MEDIA_TYPE,
    has_active_extension,
    is_svg_upload,
    sanitize_svg_bytes,
)
from src.platform.filesystem.storage_driver import uploads_key
from src.platform.plugins.limit_kinds import AdmissionRequest

logger = logging.getLogger(__name__)


def _entry_size(collaborators: InspirationCollaborators, inspiration_id: str, entry) -> int:
    if entry.get("file_size"):
        return int(entry["file_size"])
    source = Path(collaborators.file_store.get_full_path(inspiration_media_key(inspiration_id, entry["filename"])))
    return source.stat().st_size if source.is_file() else 0


def _is_svg_entry(entry) -> bool:
    return is_svg_upload(entry.get("filename"), entry.get("mime_type"))


def save_to_library(collaborators: InspirationCollaborators, inspiration_id: str, user_id: str) -> int:
    """Copy this inspiration's media into the caller's library and mark it saved.

    Mirrors `src.features.library.operations.mutations.copy_generation_file`'s
    storage/DB writes, one file at a time, sourcing bytes from the
    inspiration's own copies rather than a generation.

    Raises:
        ValueError: If the inspiration is not found, or none of its media
            files could be copied.
    """
    insp = collaborators.repository.get_by_id(inspiration_id)
    if not insp:
        raise NotFoundError("not_found", "Inspiration not found")

    storage_root = Path(collaborators.file_store.base_storage_dir)
    copyable = [
        entry for entry in insp.media
        if _is_svg_entry(entry) or not has_active_extension(entry.get("filename"))
    ]
    if collaborators.limit_guard is not None:
        sizes = tuple(_entry_size(collaborators, inspiration_id, entry) for entry in copyable)
        collaborators.limit_guard.admit(AdmissionRequest(
            point="upload", user_id=user_id, incoming_bytes=sum(sizes), item_bytes=sizes,
        ))
    copied = 0
    for entry in copyable:
        source = Path(collaborators.file_store.get_full_path(inspiration_media_key(inspiration_id, entry["filename"])))
        if not collaborators.file_resolver.validate_path_security(source, storage_root):
            logger.warning(f"Refused library copy of out-of-tree inspiration file: {entry.get('filename')!r}")
            continue
        if not source.exists():
            continue

        is_vector = _is_svg_entry(entry)
        filename = f"{uuid.uuid4()}{'.svg' if is_vector else source.suffix}"
        if is_vector:
            try:
                content = sanitize_svg_bytes(source.read_bytes())
            except ValueError as e:
                logger.warning(f"Skipped library copy of an invalid inspiration SVG {entry.get('filename')!r}: {e}")
                continue
            written = collaborators.storage_driver.put_bytes(uploads_key(filename), content)
        else:
            written = collaborators.storage_driver.put_file(uploads_key(filename), source)

        collaborators.upload_repository.create(Upload(
            user_id=user_id,
            filename=filename,
            original_filename=entry.get("filename") or filename,
            media_type=VECTOR_MEDIA_TYPE if is_vector else entry.get("type"),
            mime_type=SVG_MEDIA_TYPE if is_vector else entry.get("mime_type"),
            width=entry.get("width"),
            height=entry.get("height"),
            duration_seconds=entry.get("duration_seconds"),
            fps=entry.get("fps"),
            file_size=written if is_vector else (entry.get("file_size") or written),
        ))
        copied += 1

    if copied == 0 and insp.media:
        raise InvalidInputError("invalid_request", "Could not copy any files into your library")

    collaborators.repository.create_save(user_id, inspiration_id)
    return collaborators.repository.count_saves(inspiration_id)


def unsave(collaborators: InspirationCollaborators, inspiration_id: str, user_id: str) -> int:
    """Remove the save marker - the library copies made by `save_to_library` stay."""
    collaborators.repository.delete_save(user_id, inspiration_id)
    return collaborators.repository.count_saves(inspiration_id)

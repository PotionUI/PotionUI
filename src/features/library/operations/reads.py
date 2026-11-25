"""Library read operations.

Not bare repository delegation - each of these validates the caller's
filters (media type, tag ownership), clamps paging, or resolves an ownership
guard, then maps the result onto the API shape. `LibraryController`
(`routes.py`) calls these directly rather than reaching into the repository
itself, the way it would for a genuinely bare read.
"""
import logging
from typing import Any, Dict, List, Optional

from src.features.library.collaborators import LibraryCollaborators
from src.features.library.dto import LibraryFacets, LibraryItem, LibraryListResult
from src.features.library.mappers import made_in_editor_for, upload_to_item
from src.features.library.operations.guards import get_owned_or_raise, validate_tag_ids

logger = logging.getLogger(__name__)

MAX_LIBRARY_LIST_LIMIT = 200

# The media kinds a library resource can be. Mirrors the media-loader upload
# gate (`MediaTypeResolver.is_valid_media_type`) - a mesh or anything else a
# pipe can emit has no place in a field a user picks an image or clip from.
LIBRARY_MEDIA_TYPES = ("image", "video", "audio")


def list_items(
    collaborators: LibraryCollaborators,
    user_id: str,
    media_type: Optional[str] = None,
    tag_ids: Optional[List[str]] = None,
    collection_id: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    include_descendants: bool = True,
    unsorted: bool = False,
    favorites_only: bool = False,
    sort_by: str = "added",
    sort_dir: Optional[str] = None,
    has_open_notes: bool = False,
) -> LibraryListResult:
    """One filtered page of the user's library.

    Costs a constant three queries - page, count, one batched tag fetch -
    however many rows the page holds.

    Raises:
        ValueError: If a filter is not valid for this user (unknown media
            type, or a tag that is not an UPLOAD tag they own).
    """
    if media_type and media_type not in LIBRARY_MEDIA_TYPES:
        raise ValueError(f"Invalid media type: {media_type}")

    tag_ids = [t for t in (tag_ids or []) if t]
    if tag_ids:
        validate_tag_ids(collaborators, tag_ids, user_id)

    limit = max(1, min(limit, MAX_LIBRARY_LIST_LIMIT))
    offset = max(0, offset)

    filters = dict(
        media_type=media_type,
        tag_ids=tag_ids or None,
        collection_id=collection_id,
        include_descendants=include_descendants,
        unsorted=unsorted,
        favorites_only=favorites_only,
        search=(search or "").strip() or None,
        has_open_notes=has_open_notes,
    )

    uploads = collaborators.repository.list_items(
        user_id, limit=limit, offset=offset, sort_by=sort_by, sort_dir=sort_dir, **filters,
    )
    total = collaborators.repository.count_items(user_id, **filters)
    tags_by_id = collaborators.tag_repository.get_upload_tags_bulk([u.id for u in uploads])

    editor = made_in_editor_for(collaborators.edit_repository, user_id, uploads)

    items = [upload_to_item(u, tags_by_id.get(u.id, []), editor.get(u.id)) for u in uploads]
    attach_note_counts(collaborators, user_id, uploads, items)

    return LibraryListResult(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


def attach_note_counts(collaborators: LibraryCollaborators, user_id: str, uploads, items) -> None:
    note_counts = getattr(collaborators, "note_counts", None)
    if note_counts is None or not uploads:
        return
    try:
        counts = note_counts(user_id, [(u.id, u.source_output_id) for u in uploads])
    except Exception:
        logger.exception("could not read note counts for the library")
        return
    for item in items:
        found = counts.get(item.id)
        if found is not None:
            item.notes_open = found.open
            item.notes_total = found.total
            item.has_unread_reply = found.unread > 0


def get_facets(
    collaborators: LibraryCollaborators,
    user_id: str,
    collection_id: Optional[str] = None,
    include_descendants: bool = True,
    unsorted: bool = False,
    favorites_only: bool = False,
) -> LibraryFacets:
    """Per-media-type counts for the user's library view."""
    return LibraryFacets(
        media_types=collaborators.repository.media_type_counts(
            user_id,
            collection_id=collection_id,
            include_descendants=include_descendants,
            unsorted=unsorted,
            favorites_only=favorites_only,
        ),
        has_open_notes=collaborators.repository.count_items(
            user_id,
            collection_id=collection_id,
            include_descendants=include_descendants,
            unsorted=unsorted,
            favorites_only=favorites_only,
            has_open_notes=True,
        ),
    )


def get_item(collaborators: LibraryCollaborators, item_id: str, user_id: str) -> LibraryItem:
    """One library item owned by the user.

    Raises:
        ValueError: If no such item is owned by this user.
    """
    upload = get_owned_or_raise(collaborators, item_id, user_id)
    editor = made_in_editor_for(collaborators.edit_repository, user_id, [upload])
    item = upload_to_item(upload, collaborators.tag_repository.get_upload_tags(upload.id), editor.get(upload.id))
    attach_note_counts(collaborators, user_id, [upload], [item])
    return item


def get_tags(collaborators: LibraryCollaborators, item_id: str, user_id: str) -> List[Dict[str, Any]]:
    """Tags on one library item owned by the user."""
    get_owned_or_raise(collaborators, item_id, user_id)
    return [tag.model_dump() for tag in collaborators.tag_repository.get_upload_tags(item_id)]

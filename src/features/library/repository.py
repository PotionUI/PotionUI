"""
Library Repository

The filtered read side of the library: the `uploads` table (migration 087)
queried the way the history page queries generations - by media type, tags,
collection membership and free text, paginated.

Row lifecycle (create / get / delete) stays with `UploadRepository`; this
repository never writes. Every query takes `user_id` as its first filter, not
as an option: a library is private, and there is no listing that spans owners.

The list path is deliberately two statements (page + count) with no per-row
follow-up. Tags for a page are fetched in one batch by
`TagRepository.get_upload_tags_bulk`, so a page of 20 costs the same number of
queries as a page of 200.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

from src.features.media.records import Upload
from src.platform.database.collection_tree import membership_clause, unsorted_clause
from src.platform.database import get_cursor
from src.platform.http.sorting import resolve_direction

logger = logging.getLogger(__name__)

# Same format `generations.created_at` is compared against
# (`GenerationRepository.find_by_criteria`) so `datetime(...)` comparisons
# against 'YYYY-MM-DD HH:MM:SS' stay correct.
_TIMESTAMP_FMT = '%Y-%m-%d %H:%M:%S'


_SORT_EXPRESSIONS = {
    "added": ("u.created_at", "DESC"),
    "name": ("LOWER(COALESCE(u.original_filename, u.filename))", "ASC"),
    "size": ("COALESCE(u.file_size, 0)", "DESC"),
}


def _order_by(sort_by: str, sort_dir: Optional[str]) -> str:
    expression, default_dir = _SORT_EXPRESSIONS[sort_by]
    direction = resolve_direction(sort_dir, default_dir)
    return f"{expression} {direction}, u.id {direction}"


class LibraryRepository:
    """Filtered, user-scoped queries over library resources."""

    def _filters(
        self,
        user_id: str,
        media_type: Optional[str] = None,
        tag_ids: Optional[List[str]] = None,
        collection_id: Optional[str] = None,
        search: Optional[str] = None,
        include_descendants: bool = True,
        unsorted: bool = False,
        favorites_only: bool = False,
        has_open_notes: bool = False,
    ) -> Tuple[str, list]:
        """Build the shared WHERE clause so list and count can never disagree."""
        # Excludes derived artifacts (e.g. inpainting masks, migration 120) -
        # the Library is a browsable collection, not every row `uploads` holds.
        clauses = ["u.user_id = ?", "u.purpose = 'user_upload'"]
        params: list = [user_id]

        if media_type:
            clauses.append("u.media_type = ?")
            params.append(media_type)

        if search:
            clauses.append("LOWER(COALESCE(u.original_filename, '')) LIKE LOWER(?)")
            params.append(f"%{search}%")

        if collection_id:
            clauses.append(membership_clause(
                tree_table="collections", member_table="collection_uploads",
                item_column="upload_id", item_ref="u.id",
                include_descendants=include_descendants,
            ))
            params.append(collection_id)

        if unsorted:
            clauses.append(unsorted_clause(
                tree_table="collections", member_table="collection_uploads",
                item_column="upload_id", item_ref="u.id", scope_column="scope",
            ))
            params.extend([user_id, "library"])

        if favorites_only:
            clauses.append("u.is_favorite = 1")

        if has_open_notes:
            clauses.append(
                "EXISTS (SELECT 1 FROM generation_notes n WHERE n.owner_user_id = u.user_id "
                "AND n.status = 'open' AND (n.library_item_id = u.id "
                "OR (u.source_output_id IS NOT NULL AND n.output_id = u.source_output_id)))"
            )

        if tag_ids:
            # ALL of the given tags must be present, matching the history
            # tag filter (`TagRepository.get_generations_by_tags`).
            placeholders = ','.join('?' * len(tag_ids))
            clauses.append(f"""
                u.id IN (
                    SELECT upload_id FROM upload_tags
                    WHERE tag_id IN ({placeholders})
                    GROUP BY upload_id
                    HAVING COUNT(DISTINCT tag_id) = ?
                )
            """)
            params.extend(tag_ids)
            params.append(len(tag_ids))

        return " AND ".join(clauses), params

    def list_items(
        self,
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
    ) -> List[Upload]:
        """One page of the user's library, newest first unless sorted."""
        where, params = self._filters(
            user_id, media_type, tag_ids, collection_id, search,
            include_descendants, unsorted, favorites_only, has_open_notes,
        )

        with get_cursor() as cursor:
            cursor.execute(f"""
                SELECT u.* FROM uploads u
                WHERE {where}
                ORDER BY {_order_by(sort_by, sort_dir)}
                LIMIT ? OFFSET ?
            """, (*params, limit, offset))
            return [Upload.from_row(row) for row in cursor.fetchall()]

    def set_favorite(self, item_id: str, user_id: str, is_favorite: bool) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE uploads SET is_favorite = ? WHERE id = ? AND user_id = ?",
                (1 if is_favorite else 0, item_id, user_id),
            )
            return cursor.rowcount > 0

    def count_items(
        self,
        user_id: str,
        media_type: Optional[str] = None,
        tag_ids: Optional[List[str]] = None,
        collection_id: Optional[str] = None,
        search: Optional[str] = None,
        include_descendants: bool = True,
        unsorted: bool = False,
        favorites_only: bool = False,
        has_open_notes: bool = False,
    ) -> int:
        """Total rows matching the same filters `list_items` applies."""
        where, params = self._filters(
            user_id, media_type, tag_ids, collection_id, search,
            include_descendants, unsorted, favorites_only, has_open_notes,
        )

        with get_cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) as count FROM uploads u WHERE {where}", params)
            row = cursor.fetchone()
            return row['count'] if row else 0

    def find_ids_by_criteria(
        self,
        user_id: str,
        tag_ids: Optional[List[str]] = None,
        older_than_days: Optional[int] = None,
        created_from: Optional[str] = None,
        created_to: Optional[str] = None,
        media_type: Optional[str] = None,
    ) -> List[str]:
        """Ids of `user_id`'s library items matching the given criteria,
        AND-ed - the "Delete by criteria" flow's candidate set. Always scoped
        to one owner; unlike generation history there is no cross-user
        housekeeping mode."""
        where, params = self._filters(user_id, media_type=media_type, tag_ids=tag_ids)
        conditions = [where]

        if older_than_days is not None:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).strftime(_TIMESTAMP_FMT)
            conditions.append("datetime(u.created_at) <= datetime(?)")
            params.append(cutoff)

        def _date_cond(value, op, day_suffix):
            if not value:
                return
            bound = value + day_suffix if len(value) == 10 else value
            conditions.append(f"datetime(u.created_at) {op} datetime(?)")
            params.append(bound)

        _date_cond(created_from, '>=', ' 00:00:00')
        _date_cond(created_to, '<=', ' 23:59:59')

        query = "SELECT u.id FROM uploads u WHERE " + " AND ".join(conditions)

        with get_cursor() as cursor:
            cursor.execute(query, params)
            return [row['id'] for row in cursor.fetchall()]

    def media_type_counts(
        self,
        user_id: str,
        collection_id: Optional[str] = None,
        include_descendants: bool = True,
        unsorted: bool = False,
        favorites_only: bool = False,
    ) -> dict:
        """How many items of each media type the user's library view holds."""
        where, params = self._filters(
            user_id, None, None, collection_id, None,
            include_descendants, unsorted, favorites_only,
        )
        with get_cursor() as cursor:
            cursor.execute(f"""
                SELECT u.media_type AS media_type, COUNT(*) AS count FROM uploads u
                WHERE {where}
                GROUP BY u.media_type
            """, params)
            return {row['media_type']: row['count'] for row in cursor.fetchall()}

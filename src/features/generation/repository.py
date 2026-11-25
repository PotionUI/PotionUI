import hashlib
import json
import re
from dataclasses import replace
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta, timezone
from src.features.generation.history_filter import HistoryFilter
from src.features.generation.origin import KIND_TAB
from src.features.generation.records import Generation, File, GenerationFile
from src.features.generation.history_revision_repository import (
    bump_history_revision,
    bump_history_revision_for_generation,
    read_history_revision,
)
from src.features.models.records import model_display_name
from .file_repository import file_repo
from .prompt_text import prompt_search_sql
from src.platform.util.ids import generate_ulid
from src.platform.database.collection_tree import membership_clause, unsorted_clause
from src.platform.database import get_cursor
from src.platform.database.rows import dt_column, dt_iso, json_column

# The format SQLite's CURRENT_TIMESTAMP uses for created_at/updated_at. Timestamps written
# from Python must match it so that the lexicographic date filters in `_date_cond` (which
# compare against 'YYYY-MM-DD HH:MM:SS') stay correct. This costs sub-second precision on
# duration_ms, which is why durations land on whole seconds.
_TIMESTAMP_FMT = '%Y-%m-%d %H:%M:%S'

FAILURE_COLUMNS = (
    'error_message',
    'error_code',
    'error_user_message',
    'error_detail',
    'failed_pipe_id',
    'failed_pipe_name',
    'failed_at_step',
)

# Columns allowed for ORDER BY (whitelist to prevent SQL injection).
# Maps a public sort key to the SQL ORDER BY expression (alias `g`).
_SORT_COLUMNS = {
    'created_at': 'g.created_at',
    'completed_at': 'g.completed_at',
    'rating': 'g.rating',
    'file_size': (
        '(SELECT COALESCE(SUM(f.file_size), 0) FROM generation_files gf '
        'JOIN files f ON gf.file_id = f.id WHERE gf.generation_id = g.id)'
    ),
}

# How many generation ids `matching_generation_ids` binds into one statement.
# SQLITE_MAX_VARIABLE_NUMBER is 32766 on modern builds and 999 on older ones;
# this stays under both, with room for the other filters' parameters.
_ID_FILTER_BATCH = 900

OWNER_NOTIFICATION_TYPES = ("generation.completed", "generation.failed", "generation.warning")

FILE_CITED_ELSEWHERE = (
    "EXISTS (SELECT 1 FROM generation_files other WHERE other.file_id = gf.file_id AND other.generation_id != gf.generation_id) "
    "OR EXISTS (SELECT 1 FROM model_files mf WHERE mf.file_id = gf.file_id) "
    "OR EXISTS (SELECT 1 FROM model_preview_media mp WHERE mp.file_id = gf.file_id) "
    "OR EXISTS (SELECT 1 FROM phrasebook_values pv WHERE pv.preview_file_id = gf.file_id)"
)


def _owned_files(cursor, generation_id: str) -> List[File]:
    cursor.execute(
        "SELECT f.* FROM generation_files gf JOIN files f ON f.id = gf.file_id "
        f"WHERE gf.generation_id = ? AND NOT ({FILE_CITED_ELSEWHERE}) ORDER BY f.created_at, f.id",
        (generation_id,),
    )
    return [File.from_row(row) for row in cursor.fetchall()]


class GenerationRepository:
    def create(self, generation: Generation) -> Generation:
        """Create a new generation"""
        import sqlite3
        from src.features.generation.exceptions import DuplicateIdempotencyKey
        from src.platform.database.database import db
        try:
            self._insert(db, generation)
        except sqlite3.IntegrityError as exc:
            if 'idempotency_key' in str(exc):
                raise DuplicateIdempotencyKey(generation.idempotency_key) from exc
            raise
        return self.get_by_id(generation.id)

    def _insert(self, db, generation: Generation) -> None:
        with db.get_cursor() as cursor:
            cursor.execute("""
                INSERT INTO generations (
                    id, preset_id, preset_version, form_data, user_id, status, progress,
                    mode, prompt_state, backend_id, tab_id, form_name, source_prompt_id, idempotency_key, idempotency_fingerprint,
                    grid_id, grid_x, grid_y, axis_values, origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                generation.id,
                generation.preset_id,
                generation.preset_version,
                generation.serialize_form_data(),
                generation.user_id,
                generation.status,
                generation.progress,
                generation.mode,
                generation.serialize_prompt_state(),
                generation.backend_id,
                generation.tab_id,
                generation.form_name,
                generation.source_prompt_id,
                generation.idempotency_key,
                generation.idempotency_fingerprint,
                generation.grid_id,
                generation.grid_x,
                generation.grid_y,
                json.dumps(generation.axis_values) if generation.axis_values is not None else None,
                json.dumps(generation.origin, separators=(",", ":")) if generation.origin is not None else None,
            ))
            bump_history_revision(cursor, generation.user_id)

    def batch_member_ids(self, batch_id: str, user_id: str) -> List[str]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT id FROM generations WHERE batch_id = ? AND user_id = ? ORDER BY rowid",
                (batch_id, user_id),
            )
            return [row["id"] for row in cursor.fetchall()]

    def get_by_idempotency_key(self, user_id: str, idempotency_key: str) -> Optional[Generation]:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT * FROM generations WHERE user_id = ? AND idempotency_key = ?",
                (user_id, idempotency_key)
            )
            row = cursor.fetchone()
            return Generation.from_row(row) if row else None

    def queue_rows(self, user_id: str, generation_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not generation_ids:
            return {}
        marks = ", ".join("?" for _ in generation_ids)
        with get_cursor() as cursor:
            cursor.execute(
                f"SELECT id, preset_id, mode, form_name, origin, created_at, started_at FROM generations "
                f"WHERE user_id = ? AND id IN ({marks})",
                (user_id, *generation_ids),
            )
            return {
                row["id"]: {
                    "preset_id": row["preset_id"],
                    "mode": row["mode"],
                    "form_name": row["form_name"],
                    "origin": json_column(row["origin"]),
                    "created_at": dt_iso(dt_column(row["created_at"])),
                    "started_at": dt_iso(dt_column(row["started_at"])),
                }
                for row in cursor.fetchall()
            }

    def get_by_id(self, generation_id: str, user_id: Optional[str] = None, include_files: bool = False) -> Optional[Generation]:
        """Get generation by ID, optionally filtered by user"""
        with get_cursor() as cursor:
            if user_id:
                cursor.execute("SELECT * FROM generations WHERE id = ? AND user_id = ?", (generation_id, user_id))
            else:
                cursor.execute("SELECT * FROM generations WHERE id = ?", (generation_id,))
            row = cursor.fetchone()

            if not row:
                return None

            generation = Generation.from_row(row)

            if include_files:
                generation.files = file_repo.get_generation_files(generation_id, user_id=user_id)

            return generation

    # --- Shared filter building -------------------------------------------------

    def _build_filters(
        self, alias: str = 'g', *,
        flt: HistoryFilter,
        group_grids: bool = False,
    ) -> Tuple[List[str], List[Any]]:
        conditions, params = self._build_base_filters(alias, flt)
        a = f"{alias}." if alias else ""
        if flt.grid_id:
            conditions.append(f"{a}grid_id = ?")
            params.append(flt.grid_id)
        elif group_grids:
            representative = (
                f"(SELECT r0.id FROM generations r0 WHERE r0.grid_id = {a}grid_id "
                f"ORDER BY r0.grid_y, r0.grid_x LIMIT 1)"
            )
            rep_conditions, rep_params = self._build_base_filters('r', flt)
            rep_where = " AND ".join(rep_conditions) if rep_conditions else "1 = 1"
            conditions.append(
                f"({a}grid_id IS NULL OR {a}id = {representative} OR NOT EXISTS ("
                f"SELECT 1 FROM generations r WHERE r.id = {representative} AND {rep_where}))"
            )
            params.extend(rep_params)
        return conditions, params

    def _build_base_filters(self, alias: str, flt: HistoryFilter) -> Tuple[List[str], List[Any]]:
        a = f"{alias}." if alias else ""
        conditions: List[str] = []
        params: List[Any] = []

        if flt.media_type:
            conditions.append(f"""EXISTS (
                SELECT 1 FROM generation_files gf
                JOIN files f ON gf.file_id = f.id
                WHERE gf.generation_id = {a}id
                AND f.file_type = ?
            )""")
            params.append(flt.media_type.upper())

        if flt.origin:
            kind = f"CASE WHEN json_valid({a}origin) THEN json_extract({a}origin, '$.kind') END"
            if flt.origin == KIND_TAB:
                conditions.append(f"{kind} IS NULL")
            else:
                conditions.append(f"{kind} = ?")
                params.append(flt.origin)

        if flt.has_open_notes or flt.note_tag:
            note_clauses = [f"n.generation_id = {a}id", f"n.owner_user_id = {a}user_id"]
            if flt.has_open_notes:
                note_clauses.append("n.status = 'open'")
            if flt.note_tag:
                note_clauses.append("EXISTS (SELECT 1 FROM json_each(n.tags) WHERE value = ?)")
                params.append(flt.note_tag)
            conditions.append(f"EXISTS (SELECT 1 FROM generation_notes n WHERE {' AND '.join(note_clauses)})")

        if flt.user_id:
            conditions.append(f"{a}user_id = ?")
            params.append(flt.user_id)

        if flt.status:
            conditions.append(f"{a}status = ?")
            params.append(flt.status)

        if flt.error_category:
            conditions.append(f"{a}error_code = ?")
            params.append(flt.error_category)

        def _date_cond(value, column, op, day_suffix):
            if not value:
                return
            bound = value + day_suffix if len(value) == 10 else value
            conditions.append(f"datetime({a}{column}) {op} datetime(?)")
            params.append(bound)

        _date_cond(flt.created_from, 'created_at', '>=', ' 00:00:00')
        _date_cond(flt.created_to, 'created_at', '<=', ' 23:59:59')
        _date_cond(flt.completed_from, 'completed_at', '>=', ' 00:00:00')
        _date_cond(flt.completed_to, 'completed_at', '<=', ' 23:59:59')

        if flt.mode:
            conditions.append(f"{a}mode = ?")
            params.append(flt.mode)

        if flt.preset_id:
            conditions.append(f"{a}preset_id = ?")
            params.append(flt.preset_id)

        if flt.min_rating:
            conditions.append(f"{a}rating >= ?")
            params.append(flt.min_rating)

        if flt.favorites_only:
            conditions.append(f"{a}is_favorite = 1")

        model_names = [n for n in (flt.model_name or '').split('\n') if n]
        if model_names:
            conditions.append(f"""EXISTS (
                SELECT 1 FROM generation_models gm
                JOIN models m ON gm.model_id = m.id
                WHERE gm.generation_id = {a}id
                AND ({" OR ".join(["m.filename LIKE ?"] * len(model_names))})
            )""")
            params.extend(f"%{name}%" for name in model_names)

        if flt.used_phrasebook_value_id:
            conditions.append(f"""EXISTS (
                SELECT 1 FROM generation_segment_phrasebook ga
                WHERE ga.generation_id = {a}id
                AND ga.phrasebook_value_id = ?
            )""")
            params.append(flt.used_phrasebook_value_id)

        if flt.tag_ids:
            placeholders = ','.join('?' * len(flt.tag_ids))
            conditions.append(f"""{a}id IN (
                SELECT gt.generation_id FROM generation_tags gt
                WHERE gt.tag_id IN ({placeholders})
                GROUP BY gt.generation_id
                HAVING COUNT(DISTINCT gt.tag_id) = ?
            )""")
            params.extend(flt.tag_ids)
            params.append(len(flt.tag_ids))

        if flt.collection_id:
            conditions.append(membership_clause(
                tree_table="collections", member_table="collection_generations",
                item_column="generation_id", item_ref=f"{a}id",
                include_descendants=flt.include_descendants,
            ))
            params.append(flt.collection_id)

        if flt.unsorted:
            conditions.append(unsorted_clause(
                tree_table="collections", member_table="collection_generations",
                item_column="generation_id", item_ref=f"{a}id", scope_column="scope",
            ))
            params.extend([flt.user_id or "", "history"])

        if flt.system_tag:
            conditions.append(f"""EXISTS (
                SELECT 1 FROM media_system_tags mst
                WHERE mst.generation_id = {a}id
                AND mst.category != 'rating'
                AND LOWER(mst.tag) = LOWER(?)
            )""")
            params.append(flt.system_tag)

        if flt.generation_ids is not None:
            if flt.generation_ids:
                placeholders = ','.join('?' * len(flt.generation_ids))
                conditions.append(f"{a}id IN ({placeholders})")
                params.extend(flt.generation_ids)
            else:
                conditions.append("1 = 0")

        if flt.search:
            search_conditions, search_params = self._build_search(flt.search, alias)
            conditions.extend(search_conditions)
            params.extend(search_params)

        return conditions, params

    def _parse_search_terms(self, search: str) -> List[Tuple[str, bool]]:
        """Parse a search string into (term, negate) tuples.

        Supports quoted phrases ("a b"), NOT terms (!term), and comma/space
        separated AND terms.
        """
        tokens = re.findall(r'!?"[^"]*"|!?[^\s,]+', search)
        terms: List[Tuple[str, bool]] = []
        for tok in tokens:
            negate = tok.startswith('!')
            if negate:
                tok = tok[1:]
            tok = tok.strip('"').strip()
            if tok:
                terms.append((tok, negate))
        return terms

    def _build_search(self, search: str, alias: str = 'g') -> Tuple[List[str], List[Any]]:
        """Build full-text search conditions across prompt (form_data), preset, models."""
        a = f"{alias}." if alias else ""
        conditions: List[str] = []
        params: List[Any] = []
        for term, negate in self._parse_search_terms(search):
            like = f"%{term}%"
            prompt_sql, prompt_params = prompt_search_sql(term, alias)
            clause = (
                f"({prompt_sql} OR {a}preset_id LIKE ? OR EXISTS ("
                f"SELECT 1 FROM generation_models gm JOIN models m ON gm.model_id = m.id "
                f"WHERE gm.generation_id = {a}id AND m.filename LIKE ?))"
            )
            if negate:
                clause = f"NOT {clause}"
            conditions.append(clause)
            params.extend([*prompt_params, like, like])
        return conditions, params

    def _resolve_sort(self, sort_by: Optional[str], sort_dir: Optional[str]) -> str:
        """Return a safe ORDER BY clause from whitelisted inputs.

        `g.id` breaks ties in the same direction: `created_at` has one-second
        resolution, so a burst of generations shares a value and LIMIT/OFFSET
        paging would otherwise drop or repeat rows between pages.
        """
        column = _SORT_COLUMNS.get((sort_by or 'created_at'), _SORT_COLUMNS['created_at'])
        direction = 'ASC' if (sort_dir or 'desc').lower() == 'asc' else 'DESC'
        return f" ORDER BY {column} {direction}, g.id {direction}"

    # --- Listing ----------------------------------------------------------------

    def get_all(self, flt: Optional[HistoryFilter] = None, *, limit: Optional[int] = None, offset: int = 0,
                include_files: bool = False, include_tags: bool = False, group_grids: bool = False,
                sort_by: Optional[str] = None, sort_dir: Optional[str] = None,
                **filters: Any) -> List[Generation]:
        flt = HistoryFilter.resolve(flt, filters)
        conditions, params = self._build_filters('g', flt=flt, group_grids=group_grids)

        query = "SELECT g.* FROM generations g"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += self._resolve_sort(sort_by, sort_dir)

        if limit:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])

        with get_cursor() as cursor:
            cursor.execute(query, params)
            generations = [Generation.from_row(row) for row in cursor.fetchall()]

            if include_files:
                generation_ids = [generation.id for generation in generations]
                files_by_generation = file_repo.get_generation_files_bulk(generation_ids, user_id=flt.user_id)
                for generation in generations:
                    generation.files = files_by_generation[generation.id]

            if include_tags:
                from src.features.tags.repository import tag_repo
                generation_ids = [generation.id for generation in generations]
                tags_by_generation = tag_repo.get_generation_tags_bulk(generation_ids)
                for generation in generations:
                    generation.tags = tags_by_generation[generation.id]

            return generations

    def count_by_status(self, flt: Optional[HistoryFilter] = None, *, group_grids: bool = False,
                        **filters: Any) -> int:
        flt = HistoryFilter.resolve(flt, filters)
        conditions, params = self._build_filters('g', flt=flt, group_grids=group_grids)

        query = "SELECT COUNT(*) FROM generations g"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        with get_cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchone()[0]

    def matching_generation_ids(self, generation_ids: List[str], flt: Optional[HistoryFilter] = None,
                                **filters: Any) -> List[str]:
        """Which of `generation_ids` pass the same filters as `count_by_status`.

        Projected to ids, not rows, so a caller holding a candidate set (a
        vector-search ranking, say) can both page it and count it without
        building a `Generation` per candidate. The result keeps the caller's
        order and is deduplicated, so `len()` on it is an exact total.

        The ids ride in as bound parameters, which SQLite caps per statement
        (`SQLITE_MAX_VARIABLE_NUMBER`), so the candidate list is queried in
        batches well under that cap and the matches unioned.
        """
        if not generation_ids:
            return []

        flt = HistoryFilter.resolve(flt, filters)
        ordered: List[str] = []
        seen = set()
        for generation_id in generation_ids:
            if generation_id not in seen:
                seen.add(generation_id)
                ordered.append(generation_id)

        matched = set()
        with get_cursor() as cursor:
            for start in range(0, len(ordered), _ID_FILTER_BATCH):
                batch = ordered[start:start + _ID_FILTER_BATCH]
                conditions, params = self._build_filters('g', flt=replace(flt, generation_ids=batch))
                query = "SELECT g.id FROM generations g"
                if conditions:
                    query += " WHERE " + " AND ".join(conditions)
                cursor.execute(query, params)
                matched.update(row[0] for row in cursor.fetchall())

        return [generation_id for generation_id in ordered if generation_id in matched]

    def history_version(self, user_id: Optional[str] = None) -> str:
        """An opaque token for the state of this user's history, for change detection.

        Normally this is the `history_revisions` counter, a primary-key lookup
        that every history-affecting mutation bumps (see
        `src.features.generation.history_revision_repository`). That counter - not an
        aggregate - is the signal, because tags, collection membership and
        attached files never touch a `generations` row.

        Users with no counter row yet (an install upgraded past migration 015
        that has not mutated anything since) fall back to an aggregate over
        their generations, so change detection still works before the first
        bump. The aggregate cannot see junction-table edits, which is why the
        client also runs a bounded recovery refresh.
        """
        revision = read_history_revision(user_id)
        if revision is not None:
            return f"r{revision}"

        conditions = []
        params: List[Any] = []
        if user_id:
            conditions.append("user_id = ?")
            params.append(user_id)

        query = """
            SELECT COUNT(*),
                   COALESCE(MAX(created_at), ''),
                   COALESCE(MAX(updated_at), ''),
                   COALESCE(MAX(completed_at), ''),
                   COALESCE(SUM(CASE WHEN status IN ('completed', 'failed', 'cancelled')
                                     THEN 1 ELSE 0 END), 0)
            FROM generations
        """
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        with get_cursor() as cursor:
            cursor.execute(query, params)
            row = cursor.fetchone()

        raw = "|".join(str(value) for value in row)
        return hashlib.blake2s(raw.encode("utf-8"), digest_size=16).hexdigest()

    # --- Prompt Library provenance -----------------------------------------------

    def get_by_source_prompt(
        self, prompt_id: str, user_id: str, limit: int = 20, offset: int = 0,
        include_files: bool = True,
    ) -> List[Generation]:
        """Completed generations submitted from this library prompt, newest first.

        Scoped to `user_id` the same way the history endpoints are - a prompt
        id alone can't leak another user's generations through this side door.
        """
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT * FROM generations WHERE source_prompt_id = ? AND user_id = ? "
                "AND status = 'completed' ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (prompt_id, user_id, limit, offset),
            )
            generations = [Generation.from_row(row) for row in cursor.fetchall()]

        if include_files:
            generation_ids = [generation.id for generation in generations]
            files_by_generation = file_repo.get_generation_files_bulk(generation_ids, user_id=user_id)
            for generation in generations:
                generation.files = files_by_generation[generation.id]

        return generations

    def count_by_source_prompt(self, prompt_id: str, user_id: str) -> int:
        """Total completed generations for `get_by_source_prompt`'s pagination."""
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FROM generations WHERE source_prompt_id = ? AND user_id = ? "
                "AND status = 'completed'",
                (prompt_id, user_id),
            )
            return cursor.fetchone()[0]

    def usage_stats_by_source_prompt(
        self, prompt_ids: List[str], user_id: str
    ) -> Dict[str, Dict[str, Any]]:
        """Per-prompt usage aggregate for the prompt list: `{prompt_id: {usage_count,
        last_used_at}}`. Counts generations of any status (a failed attempt still
        "used" the prompt); a prompt id missing from the result has zero usage.
        One grouped query for the whole page, not one query per prompt.
        """
        if not prompt_ids:
            return {}
        placeholders = ','.join('?' * len(prompt_ids))
        with get_cursor() as cursor:
            cursor.execute(
                f"SELECT source_prompt_id, COUNT(*) AS usage_count, MAX(created_at) AS last_used_at "
                f"FROM generations WHERE source_prompt_id IN ({placeholders}) AND user_id = ? "
                f"GROUP BY source_prompt_id",
                (*prompt_ids, user_id),
            )
            return {
                row['source_prompt_id']: {
                    'usage_count': row['usage_count'],
                    'last_used_at': row['last_used_at'],
                }
                for row in cursor.fetchall()
            }

    def cover_stats_by_source_prompt(
        self, prompt_ids: List[str], user_id: str
    ) -> Dict[str, Dict[str, Any]]:
        if not prompt_ids:
            return {}
        placeholders = ','.join('?' * len(prompt_ids))
        with get_cursor() as cursor:
            cursor.execute(
                f"SELECT g.source_prompt_id AS prompt_id, COUNT(*) AS generation_count, "
                f"(SELECT f2.id "
                f"FROM generation_files gf2 JOIN files f2 ON f2.id = gf2.file_id "
                f"WHERE gf2.generation_id = ("
                f"SELECT g3.id FROM generations g3 WHERE g3.source_prompt_id = g.source_prompt_id "
                f"AND g3.user_id = g.user_id AND g3.status = 'completed' "
                f"ORDER BY g3.created_at DESC LIMIT 1"
                f") AND f2.is_final = 1 "
                f"AND (f2.thumbnail_medium IS NOT NULL OR f2.thumbnail_small IS NOT NULL "
                f"OR f2.thumbnail_large IS NOT NULL) "
                f"ORDER BY f2.created_at DESC LIMIT 1"
                f") AS cover_file_id "
                f"FROM generations g WHERE g.source_prompt_id IN ({placeholders}) "
                f"AND g.user_id = ? AND g.status = 'completed' GROUP BY g.source_prompt_id",
                (*prompt_ids, user_id),
            )
            return {
                row['prompt_id']: {
                    'generation_count': row['generation_count'],
                    'cover_thumbnail': (
                        f"/api/media/files/{row['cover_file_id']}?size=medium"
                        if row['cover_file_id'] else None
                    ),
                }
                for row in cursor.fetchall()
            }

    # --- Ratings & favorites ----------------------------------------------------

    def update_rating(self, generation_id: str, rating: int, user_id: Optional[str] = None) -> bool:
        """Set the star rating (0-5) for a generation."""
        with get_cursor() as cursor:
            if user_id:
                cursor.execute(
                    "UPDATE generations SET rating = ? WHERE id = ? AND user_id = ?",
                    (rating, generation_id, user_id)
                )
            else:
                cursor.execute(
                    "UPDATE generations SET rating = ? WHERE id = ?",
                    (rating, generation_id)
                )
            changed = cursor.rowcount > 0
            if changed:
                bump_history_revision_for_generation(cursor, generation_id)
            return changed

    def set_favorite(self, generation_id: str, is_favorite: bool, user_id: Optional[str] = None) -> bool:
        """Toggle the favorite flag for a generation."""
        value = 1 if is_favorite else 0
        with get_cursor() as cursor:
            if user_id:
                cursor.execute(
                    "UPDATE generations SET is_favorite = ? WHERE id = ? AND user_id = ?",
                    (value, generation_id, user_id)
                )
            else:
                cursor.execute(
                    "UPDATE generations SET is_favorite = ? WHERE id = ?",
                    (value, generation_id)
                )
            changed = cursor.rowcount > 0
            if changed:
                bump_history_revision_for_generation(cursor, generation_id)
            return changed

    # --- Facets -----------------------------------------------------------------

    def get_facets(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Return distinct modes, presets and models (with counts) for filter UIs."""
        user_filter = " WHERE user_id = ?" if user_id else ""
        user_params: List[Any] = [user_id] if user_id else []

        with get_cursor() as cursor:
            # Modes
            cursor.execute(
                f"SELECT mode, COUNT(*) AS c FROM generations{user_filter} "
                f"GROUP BY mode ORDER BY c DESC",
                user_params
            )
            modes = [{'value': row['mode'], 'count': row['c']} for row in cursor.fetchall() if row['mode']]

            # Presets
            preset_filter = " WHERE preset_id IS NOT NULL"
            preset_params: List[Any] = []
            if user_id:
                preset_filter += " AND user_id = ?"
                preset_params.append(user_id)
            cursor.execute(
                f"SELECT preset_id, COUNT(*) AS c FROM generations{preset_filter} "
                f"GROUP BY preset_id ORDER BY c DESC",
                preset_params
            )
            # Ids only: display names live in preset YAML, not in this table.
            presets = [
                {'id': row['preset_id'], 'count': row['c']}
                for row in cursor.fetchall()
            ]

            model_join = ""
            model_params: List[Any] = [user_id or ""]
            where = ""
            if user_id:
                model_join = " JOIN generations g ON gm.generation_id = g.id"
                where = " WHERE g.user_id = ?"
                model_params.append(user_id)
            cursor.execute(
                f"SELECT m.filename AS name, m.model_type AS model_type, "
                f"umm.custom_name AS custom_name, "
                f"(SELECT p.name FROM providers p WHERE p.model_id = m.id "
                f"AND p.name IS NOT NULL AND p.name != '' ORDER BY p.rowid LIMIT 1) AS provider_name, "
                f"COUNT(DISTINCT gm.generation_id) AS c "
                f"FROM models m JOIN generation_models gm ON gm.model_id = m.id{model_join} "
                f"LEFT JOIN user_model_meta umm ON umm.model_id = m.id AND umm.user_id = ?{where} "
                f"GROUP BY m.id ORDER BY c DESC",
                model_params
            )
            models = [
                {
                    'name': row['name'],
                    'label': model_display_name(
                        row['custom_name'], row['provider_name'],
                        row['name'].replace('\\', '/').rsplit('/', 1)[-1], row['model_type']
                    ),
                    'count': row['c'],
                }
                for row in cursor.fetchall() if row['name']
            ]

        return {'modes': modes, 'presets': presets, 'models': models}

    # --- Status / progress / lifecycle -----------------------------------------

    def update_status(self, generation_id: str, status: str, failure: Optional[Dict[str, Optional[str]]] = None) -> bool:
        """Update generation status.

        Timestamps are written in UTC to match `created_at`/`updated_at`, which SQLite fills
        from CURRENT_TIMESTAMP. Writing naive local time here made `completed_at - created_at`
        off by the host's UTC offset (see migration 075).

        `duration_ms` is stored rather than derived: `updated_at` is bumped by any later write
        (rating, favouriting), so it cannot be trusted as a completion time after the fact.
        Duration runs from `started_at` when known, else from `created_at`. The queue's
        dispatcher transitions a generation to `running` when it claims a backend slot, so
        `started_at` marks execution start and the recorded duration excludes queue wait.
        A generation cancelled while still queued never ran, so it keeps a NULL `started_at`
        and its duration falls back to `created_at`.
        """
        failure = failure or {}
        with get_cursor() as cursor:
            now = datetime.now(timezone.utc).strftime(_TIMESTAMP_FMT)

            if status == 'running':
                cursor.execute(
                    "UPDATE generations SET status = ?, started_at = COALESCE(started_at, ?) WHERE id = ?",
                    (status, now, generation_id)
                )
            elif status in ['completed', 'failed', 'cancelled']:
                cursor.execute(
                    """
                    UPDATE generations
                    SET status = ?,
                        completed_at = ?,
                        duration_ms = CAST(ROUND(
                            (julianday(?) - julianday(COALESCE(started_at, created_at))) * 86400000.0
                        ) AS INTEGER),
                        error_message = ?,
                        error_code = ?,
                        error_user_message = ?,
                        error_detail = ?,
                        failed_pipe_id = ?,
                        failed_pipe_name = ?,
                        failed_at_step = ?
                    WHERE id = ?
                    """,
                    (status, now, now, *(failure.get(column) for column in FAILURE_COLUMNS), generation_id)
                )
            else:
                cursor.execute(
                    "UPDATE generations SET status = ? WHERE id = ?",
                    (status, generation_id)
                )

            changed = cursor.rowcount > 0
            if changed:
                bump_history_revision_for_generation(cursor, generation_id)
            return changed

    def update_routing_decision(self, generation_id: str, routing_decision: Dict[str, Any]) -> bool:
        """Record the router's decision trace for this generation. Best-effort,
        same call shape as `update_preset_version` - the caller wraps this in
        its own try/except so a serialization hiccup never fails the run."""
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE generations SET routing_decision = ? WHERE id = ?",
                (json.dumps(routing_decision), generation_id)
            )
            return cursor.rowcount > 0

    def update_origin(self, generation_id: str, origin: Dict[str, Any]) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE generations SET origin = ? WHERE id = ?",
                (json.dumps(origin, separators=(",", ":")), generation_id)
            )
            return cursor.rowcount > 0

    def update_preset_version(self, generation_id: str, preset_version: str) -> bool:
        """Record which preset version actually rendered this generation's pipeline."""
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE generations SET preset_version = ? WHERE id = ?",
                (preset_version, generation_id)
            )
            return cursor.rowcount > 0

    def update_backend(self, generation_id: str, backend_id: str) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE generations SET backend_id = ? WHERE id = ?",
                (backend_id, generation_id)
            )
            return cursor.rowcount > 0

    def update_progress(self, generation_id: str, progress: float) -> bool:
        """Update generation progress"""
        with get_cursor() as cursor:
            cursor.execute("""
                UPDATE generations
                SET progress = ?
                WHERE id = ?
            """, (progress, generation_id))

            return cursor.rowcount > 0

    def releasable_files(self, generation_id: str) -> List[File]:
        with get_cursor() as cursor:
            owned = _owned_files(cursor, generation_id)
            owned_ids = [file.id for file in owned]
            releasable = []
            for file in owned:
                cursor.execute(
                    f"SELECT 1 FROM files WHERE file_path = ? AND id NOT IN ({','.join('?' * len(owned_ids))}) LIMIT 1",
                    (file.file_path, *owned_ids),
                )
                if cursor.fetchone() is None:
                    releasable.append(file)
            return releasable

    def delete(self, generation_id: str) -> bool:
        """Delete generation and its files"""
        with get_cursor() as cursor:
            # Read the owner first: after the DELETE there is no row to resolve.
            cursor.execute("SELECT user_id FROM generations WHERE id = ?", (generation_id,))
            row = cursor.fetchone()
            owner = row[0] if row else None
            owned_ids = [file.id for file in _owned_files(cursor, generation_id)]

            cursor.execute("DELETE FROM generations WHERE id = ?", (generation_id,))
            deleted = cursor.rowcount > 0
            if deleted:
                for start in range(0, len(owned_ids), _ID_FILTER_BATCH):
                    batch = owned_ids[start:start + _ID_FILTER_BATCH]
                    cursor.execute(f"DELETE FROM files WHERE id IN ({','.join('?' * len(batch))})", batch)
                cursor.execute(
                    f"DELETE FROM notifications WHERE user_id = ? AND type IN ({','.join('?' * len(OWNER_NOTIFICATION_TYPES))}) "
                    "AND CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.generation_id') END = ?",
                    (owner, *OWNER_NOTIFICATION_TYPES, generation_id),
                )
                bump_history_revision(cursor, owner)
            return deleted

    def find_by_criteria(
        self,
        user_id: Optional[str] = None,
        tag_ids: Optional[List[str]] = None,
        older_than_days: Optional[int] = None,
        created_from: Optional[str] = None,
        created_to: Optional[str] = None,
        without_media: bool = False,
        statuses: Optional[List[str]] = None,
        keep_favorites: bool = True,
    ) -> List[Tuple[str, str]]:
        """(id, user_id) pairs matching the given criteria, AND-ed. `user_id`
        scopes the search to one owner; left `None` it matches every user
        (admin housekeeping). `tag_ids` requires ALL of them. A generation
        still `pending` or `running` is never a candidate, regardless of
        `statuses` (only terminal states match)."""
        from src.features.generation.status_tracker import TERMINAL_STATES  # status_tracker imports this module
        terminal = sorted(TERMINAL_STATES)
        conditions = [f"g.status IN ({','.join('?' * len(terminal))})"]
        params: List[Any] = list(terminal)

        if user_id:
            conditions.append("g.user_id = ?")
            params.append(user_id)

        if tag_ids:
            placeholders = ','.join('?' * len(tag_ids))
            conditions.append(f"""g.id IN (
                SELECT gt.generation_id FROM generation_tags gt
                WHERE gt.tag_id IN ({placeholders})
                GROUP BY gt.generation_id
                HAVING COUNT(DISTINCT gt.tag_id) = ?
            )""")
            params.extend(tag_ids)
            params.append(len(tag_ids))

        if older_than_days is not None:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).strftime(_TIMESTAMP_FMT)
            conditions.append("datetime(g.created_at) <= datetime(?)")
            params.append(cutoff)

        def _date_cond(value, op, day_suffix):
            if not value:
                return
            bound = value + day_suffix if len(value) == 10 else value
            conditions.append(f"datetime(g.created_at) {op} datetime(?)")
            params.append(bound)

        _date_cond(created_from, '>=', ' 00:00:00')
        _date_cond(created_to, '<=', ' 23:59:59')

        if without_media:
            conditions.append(
                "NOT EXISTS (SELECT 1 FROM generation_files gf WHERE gf.generation_id = g.id)"
            )

        if statuses:
            placeholders = ','.join('?' * len(statuses))
            conditions.append(f"g.status IN ({placeholders})")
            params.extend(statuses)

        if keep_favorites:
            conditions.append("g.is_favorite = 0")

        query = "SELECT g.id, g.user_id FROM generations g WHERE " + " AND ".join(conditions)

        with get_cursor() as cursor:
            cursor.execute(query, params)
            return [(row[0], row[1]) for row in cursor.fetchall()]

    def add_file(self, generation_id: str, file: File) -> File:
        """Add a file to a generation (creates file and associates it)"""
        # Create the file first
        created_file = file_repo.create(file)

        # Associate it with the generation
        file_repo.associate_with_generation(generation_id, created_file.id)

        # A new file changes the card the history renders (thumbnail, media type).
        with get_cursor() as cursor:
            bump_history_revision_for_generation(cursor, generation_id)

        return created_file

    def get_file_in_generation_directory(self, user_id: str, generation_id: str, filename: str) -> Optional[File]:
        return file_repo.get_in_generation_directory(user_id, generation_id, filename)

    def get_files(self, generation_id: str, user_id: Optional[str] = None, file_type: Optional[str] = None, is_final: Optional[bool] = None) -> List[File]:
        """Get files for a generation (delegates to file_repo)"""
        return file_repo.get_generation_files(generation_id, user_id=user_id, file_type=file_type, is_final=is_final)

    def reconcile_interrupted_generations(self) -> int:
        """Fail every generation still `pending`/`running` at boot.

        Generation state lives only in-process (`GenerationStatusTracker`); a non-terminal
        row surviving a restart means the process died mid-generation (OOM/kill/crash), not
        that it is somehow still running. Called once from the startup lifespan
        (`src.bootstrap.app`), alongside the download-worker resume.

        `duration_ms` is left NULL rather than synthesized -- a row stranded for months has
        no meaningful duration -- and `progress` is left at its last observed value. The
        `update_generations_updated_at` trigger bumps `updated_at` for touched rows only.
        """
        from src.features.generation.status_tracker import GenerationState

        with get_cursor() as cursor:
            now = datetime.now(timezone.utc).strftime(_TIMESTAMP_FMT)
            # The owners have to be read before the UPDATE: afterwards no row
            # still matches the pending/running predicate that identifies them.
            cursor.execute(
                "SELECT DISTINCT user_id FROM generations "
                "WHERE status IN (?, ?) AND user_id IS NOT NULL",
                (GenerationState.PENDING.value, GenerationState.RUNNING.value),
            )
            owners = [row[0] for row in cursor.fetchall()]

            cursor.execute(
                "UPDATE generations SET status = ?, completed_at = ? WHERE status IN (?, ?)",
                (
                    GenerationState.FAILED.value,
                    now,
                    GenerationState.PENDING.value,
                    GenerationState.RUNNING.value,
                ),
            )
            reconciled = cursor.rowcount

            for owner in owners:
                bump_history_revision(cursor, owner)
            return reconciled


# Global repository instance
generation_repo = GenerationRepository()

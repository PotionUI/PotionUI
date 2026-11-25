"""Read side of generation history.

Every method here is a query or a validation - it looks generations up, lists
them with filters, or checks ownership - and none of them mutate a generation or
touch the filesystem. Writes and file IO live in GenerationHistoryArchive.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Callable, Dict, List, Optional, Any, Tuple, TYPE_CHECKING

from src.features.presets.templates import is_editor_key

from src.features.generation.exceptions import (
    GenerationNotFoundException,
    InvalidTagException,
    InvalidDateFilterException,
)
from src.features.generation import profile_paths
from src.features.generation.history_filter import HistoryFilter
from src.features.generation.origin import KeyNameLookup, present_origins
from src.features.generation.records import Generation
from src.features.generation.references import collect_references, media_field_labels
from src.features.generation.repository import GenerationRepository
from src.pipelines.param_meta import normalize_param_meta

if TYPE_CHECKING:
    from src.features.content_safety.manager import ContentSafetyManager
    from src.platform.filesystem import FileStore
    from src.platform.settings.settings import Settings
    from src.features.media_index.indexer import MediaIndexer
    from src.features.media_index.repository import MediaIndexRepository
    from src.features.presets.name_resolver import PresetNameResolver

logger = logging.getLogger(__name__)


class GenerationHistoryQuery:
    """Read-side of the generation history: listing, lookup, facets, validation."""

    # Provenance chains (enhance-of-enhance-of-...): a hard stop so a
    # pathological or (despite the cycle guard) unexpectedly circular chain
    # can never turn one get_params call into unbounded recursion.
    _MAX_PROVENANCE_DEPTH = 5


    def __init__(
        self,
        generation_repo: GenerationRepository,
        file_service: Optional["FileStore"] = None,
        media_index_repository: Optional["MediaIndexRepository"] = None,
        settings: Optional["Settings"] = None,
        media_indexer: Optional["MediaIndexer"] = None,
        preset_name_resolver: Optional["PresetNameResolver"] = None,
        content_safety: Optional["ContentSafetyManager"] = None,
        origin_key_names: Optional[KeyNameLookup] = None,
        note_counts: Optional[Callable[[str, List[str]], Dict[str, Any]]] = None,
        note_facets: Optional[Callable[[str], Dict[str, Any]]] = None,
    ):
        """Initialize GenerationHistoryQuery.

        Args:
            generation_repo: Repository for generation data access
            file_service: File store, used only to locate per-generation profiler
                artifacts (its ``base_storage_dir`` is the same root the profiler
                writes under, so ``has_profile`` and the profile download endpoint
                agree). Optional so read paths that never touch profiles work
                without it.
            media_index_repository: Source of auto-tagger system tags and rating
                scores attached to each file in history payloads. Optional so
                read paths that never surface them work without it.
            settings: Resolves the NSFW blur threshold so each file's
                ``nsfw`` flag is decided server-side (the threshold is a SYSTEM
                setting regular users cannot read). Optional; defaults apply.
            media_indexer: Backs semantic (visual) history search via
                its gallery vector store. Optional; ``semantic_query`` returns
                no results when absent.
            preset_name_resolver: Resolves preset ids to their YAML display
                names. Optional; ids are shown verbatim when absent.
        """
        self.generation_repo = generation_repo
        self.file_service = file_service
        self.media_index_repository = media_index_repository
        self.settings = settings
        self.media_indexer = media_indexer
        self.preset_name_resolver = preset_name_resolver
        self.content_safety = content_safety
        self.origin_key_names = origin_key_names
        self.note_counts = note_counts
        self.note_facets = note_facets

    def preset_names(self) -> Dict[str, str]:
        return self._preset_name_map()

    def _preset_name_map(self) -> Dict[str, str]:
        """One id -> name snapshot per serialization pass; never per row."""
        if self.preset_name_resolver is None:
            return {}
        try:
            return self.preset_name_resolver.name_map()
        except Exception:
            logger.exception("preset name resolution failed; falling back to ids")
            return {}

    def _get_generation_or_raise(
        self, generation_id: str, user_id: str, include_files: bool = False
    ) -> Generation:
        """Get generation by ID or raise GenerationNotFoundException.

        Args:
            generation_id: The generation ID to look up
            user_id: The user ID for ownership verification
            include_files: Whether to include file records

        Returns:
            Generation if found

        Raises:
            GenerationNotFoundException: If generation not found
        """
        generation = self.generation_repo.get_by_id(
            generation_id, user_id=user_id, include_files=include_files
        )
        if not generation:
            raise GenerationNotFoundException(f"Generation '{generation_id}' not found")
        return generation

    def _validate_tag_ids(self, tag_ids: List[str], user_id: str) -> None:
        """Validate that all tag IDs are valid GENERATION type tags owned by user.

        Args:
            tag_ids: List of tag IDs to validate
            user_id: The user ID for ownership verification

        Raises:
            InvalidTagException: If any tag is invalid
        """
        from src.features.tags.repository import tag_repo

        for tag_id in tag_ids:
            tag = tag_repo.get_tag_by_id(tag_id)
            if not tag or tag.type != 'GENERATION' or tag.user_id != user_id:
                raise InvalidTagException(f"Invalid tag ID: {tag_id}")

    def validate_date_filters(
        self,
        created_from: Optional[str],
        created_to: Optional[str],
        completed_from: Optional[str],
        completed_to: Optional[str]
    ) -> None:
        """Validate date filter parameters.

        Args:
            created_from: Start date for creation filter
            created_to: End date for creation filter
            completed_from: Start date for completion filter
            completed_to: End date for completion filter

        Raises:
            InvalidDateFilterException: If any date format is invalid or range is invalid
        """
        def parse_date(date_str: str, param_name: str) -> None:
            """Parse and validate a date string."""
            if not date_str:
                return

            try:
                # Try parsing as date only (YYYY-MM-DD)
                try:
                    datetime.strptime(date_str, '%Y-%m-%d')
                except ValueError:
                    # Try parsing as datetime (YYYY-MM-DD HH:MM:SS)
                    datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')
            except ValueError:
                raise InvalidDateFilterException(
                    f"Invalid date format for {param_name}. Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS"
                )

        # Validate each date parameter
        for date_str, param_name in [
            (created_from, "created_from"),
            (created_to, "created_to"),
            (completed_from, "completed_from"),
            (completed_to, "completed_to")
        ]:
            parse_date(date_str, param_name)

        # Validate date ranges
        def compare_dates(from_date: Optional[str], to_date: Optional[str], prefix: str) -> None:
            if from_date and to_date:
                try:
                    from_dt = datetime.fromisoformat(from_date.replace(' ', 'T'))
                    to_dt = datetime.fromisoformat(to_date.replace(' ', 'T'))

                    if from_dt > to_dt:
                        raise InvalidDateFilterException(
                            f"{prefix}_from date must be before {prefix}_to date"
                        )
                except ValueError:
                    pass  # Date format validation already handled above

        # Check date ranges
        compare_dates(created_from, created_to, "created")
        compare_dates(completed_from, completed_to, "completed")

    def get_history(
        self,
        flt: Optional[HistoryFilter] = None,
        *,
        limit: Optional[int] = 50,
        offset: int = 0,
        include_tags: bool = True,
        sort_by: Optional[str] = None,
        sort_dir: Optional[str] = None,
        group_grids: bool = False,
        **filters: Any,
    ) -> Dict[str, Any]:
        flt = HistoryFilter.resolve(flt, filters)
        self.validate_date_filters(flt.created_from, flt.created_to, flt.completed_from, flt.completed_to)

        if flt.semantic_query and flt.semantic_query.strip():
            return self._get_semantic_history(flt, limit, offset, include_tags)

        generations = self.generation_repo.get_all(
            flt,
            limit=limit,
            offset=offset,
            include_files=True,
            include_tags=include_tags,
            sort_by=sort_by,
            sort_dir=sort_dir,
            group_grids=group_grids,
        )

        history_data = self.serialize_generations(generations, include_tags, viewer_id=flt.user_id)
        if group_grids and not flt.grid_id:
            self._attach_grid_summaries(history_data)

        total_count = self.generation_repo.count_by_status(flt, group_grids=group_grids)

        return {
            'generations': history_data,
            'total': total_count,
            'limit': limit,
            'offset': offset,
            'filters': {
                'status': flt.status,
                'tag_ids': flt.tag_ids,
                'created_from': flt.created_from,
                'created_to': flt.created_to,
                'completed_from': flt.completed_from,
                'completed_to': flt.completed_to
            }
        }

    def _attach_grid_summaries(self, gen_dicts: List[Dict[str, Any]]) -> None:
        from src.features.generation.grids.repository import grid_repo
        grid_ids = sorted({item['grid_id'] for item in gen_dicts if item.get('grid_id')})
        if not grid_ids:
            return
        grids = grid_repo.get_many(grid_ids)
        representatives = grid_repo.representative_ids(grid_ids)
        for item in gen_dicts:
            grid = grids.get(item.get('grid_id'))
            if grid is None:
                continue
            if representatives.get(grid.id) == item['id']:
                item['grid'] = grid.summary()
            else:
                item['grid_cols'] = grid.cols

    def _reuse_mode(self, generation: Generation) -> Optional[str]:
        if not is_editor_key(generation.mode):
            return generation.mode
        resolver = self.preset_name_resolver
        reuse = getattr(resolver, 'reuse_mode', None)
        return reuse(generation.preset_id, generation.mode) if callable(reuse) else None

    def serialize_generations(
        self, generations: List[Generation], include_tags: bool, *, viewer_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Serialize generations for history payloads and attach system tags."""
        names = self._preset_name_map()
        history_data = []
        for gen in generations:
            gen_dict = gen.to_dict(include_files=True, include_tags=include_tags)
            if gen.preset_id:
                gen_dict['preset_name'] = names.get(gen.preset_id, gen.preset_id)
            else:
                gen_dict['preset_name'] = "Uploaded"
            gen_dict['reuse_mode'] = self._reuse_mode(gen)
            history_data.append(gen_dict)
        present_origins(history_data, self.origin_key_names)
        self._attach_system_tags(history_data)
        self._attach_note_counts(history_data, viewer_id)
        return self._apply_content_ledger(history_data, viewer_id=viewer_id)

    def _attach_note_counts(self, gen_dicts: List[Dict[str, Any]], owner: Optional[str]) -> None:
        for item in gen_dicts:
            item['notes_open'] = 0
            item['notes_total'] = 0
            item['has_unread_reply'] = False
        if self.note_counts is None or not owner or not gen_dicts:
            return
        counts = self.note_counts(owner, [item['id'] for item in gen_dicts])
        for item in gen_dicts:
            found = counts.get(item['id'])
            if found is not None:
                item['notes_open'] = found.open
                item['notes_total'] = found.total
                item['has_unread_reply'] = found.unread > 0

    def _semantic_query_embedding(
        self, user_id: str, semantic_query: str
    ) -> Optional[List[float]]:
        """Embed the query text once, for every pass of the widening loop."""
        if self.media_indexer is None:
            return None
        try:
            return self.media_indexer.embed_gallery_query(user_id, semantic_query)
        except Exception:
            logger.exception("semantic query embedding failed")
            return None

    def _semantic_generation_ids(
        self, user_id: str, embedding: List[float], limit: int
    ) -> List[str]:
        """Visually rank the user's gallery; unique generation ids, best-first."""
        if self.media_indexer is None:
            return []
        try:
            hits = self.media_indexer.search_gallery_embedding(
                user_id, embedding, limit=limit
            )
        except Exception:
            logger.exception("semantic gallery search failed")
            return []
        ordered: List[str] = []
        seen = set()
        for hit in hits:
            generation_id = hit.get("generation_id")
            if generation_id and generation_id not in seen:
                seen.add(generation_id)
                ordered.append(generation_id)
        return ordered

    def _get_semantic_history(
        self,
        flt: HistoryFilter,
        limit: Optional[int],
        offset: int,
        include_tags: bool,
    ) -> Dict[str, Any]:
        """History listing ordered by visual relevance to ``semantic_query``.

        The other filters (status, tags, dates, favorites, collections, ...)
        need SQL joins the vector store cannot express - its embedding
        metadata carries nothing but ``generation_id`` - so they are applied
        after ranking, by intersecting ranked ids with a normal
        ``generation_repo.get_all`` call.

        Two different questions need two different queries:

        - "What page do I show, in relevance order?" - a similarity (ANN)
          query, which only ever needs to rank enough of the collection to
          fill the requested page. A single, small vector query would
          silently drop filter-matching items that happen to rank below its
          cutoff, so this widens - doubling from ``SEMANTIC_TOP_K`` - until
          either the page is filled or the widened query has covered the
          whole collection.
        - "How many matches are there in total?" - ranking is irrelevant to
          membership, so this is answered exactly, independent of how far
          the page query widened: every embedded generation id, intersected
          with the filters. Sizing this to whatever the page query happened
          to rank would under-report ``total`` (and break "how many pages
          are there" on the frontend) whenever a filter has more matches
          than one page's worth.

        Both stay off the expensive paths. The query text is embedded once
        and every widening pass reuses that vector; a pass only asks SQL
        about ids no earlier pass has already decided; and both the widening
        and the total intersect ids against ``matching_generation_ids``,
        which answers in ids rather than building a ``Generation`` per
        candidate - only the page itself is ever materialized.
        """
        from src.features.media_index.indexer import SEMANTIC_TOP_K

        user_id = flt.user_id
        semantic_query = flt.semantic_query
        needed = (offset + limit) if limit else None

        embedding = self._semantic_query_embedding(user_id, semantic_query)

        # Widening re-runs the vector query, and nothing holds the index
        # still while it does: a concurrent write, or a relative cutoff
        # recomputed against a different best hit, can reorder a later
        # ranking or drop an id an earlier one returned. So only the
        # matched/not-matched decision per id is carried between passes
        # (`decided`, which is what keeps SQL from re-checking a seen id);
        # the ordered result is rebuilt from the ranking in hand, every
        # pass, and never accumulated across them.
        decided: Dict[str, bool] = {}
        matched_ids: List[str] = []
        query_limit = SEMANTIC_TOP_K
        # `ranked_ids` is deduped down from file-level hits (several files can
        # share a generation), so its length can't tell "more to find" from
        # "collection exhausted" - `collection_size` (raw vector count) is the
        # only reliable ceiling for the widening loop.
        collection_size: Optional[int] = None
        while embedding is not None:
            ranked_ids = self._semantic_generation_ids(user_id, embedding, limit=query_limit)
            undecided = [gen_id for gen_id in ranked_ids if gen_id not in decided]
            if undecided:
                matches = set(
                    self.generation_repo.matching_generation_ids(undecided, flt)
                )
                for gen_id in undecided:
                    decided[gen_id] = gen_id in matches
            matched_ids = [gen_id for gen_id in ranked_ids if decided[gen_id]]
            if not ranked_ids:
                break
            if needed is not None and len(matched_ids) >= needed:
                break
            if collection_size is None:
                collection_size = self.media_indexer.gallery_collection_size(user_id)
            if query_limit >= collection_size:
                break
            query_limit = min(query_limit * 2, collection_size)

        total_count = 0
        if self.media_indexer is not None:
            all_ids = self.media_indexer.all_gallery_generation_ids(user_id)
            if all_ids:
                total_count = len(
                    self.generation_repo.matching_generation_ids(all_ids, flt)
                )

        page_ids = matched_ids[offset:offset + limit] if limit else matched_ids[offset:]

        history_data: List[Dict[str, Any]] = []
        if page_ids:
            page_order = {gen_id: index for index, gen_id in enumerate(page_ids)}
            page_generations = self.generation_repo.get_all(
                HistoryFilter(user_id=user_id, generation_ids=page_ids),
                include_files=True,
                include_tags=include_tags,
            )
            page_generations.sort(key=lambda g: page_order.get(g.id, len(page_order)))
            history_data = self.serialize_generations(
                page_generations, include_tags, viewer_id=user_id
            )

        return {
            'generations': history_data,
            'total': total_count,
            'limit': limit,
            'offset': offset,
            'filters': {
                'status': flt.status,
                'tag_ids': flt.tag_ids,
                'created_from': flt.created_from,
                'created_to': flt.created_to,
                'completed_from': flt.completed_from,
                'completed_to': flt.completed_to,
                'semantic_query': semantic_query,
            }
        }

    def _attach_system_tags(self, gen_dicts: List[Dict[str, Any]]) -> None:
        """Decorate each file dict with its system tags and rating scores.

        One batched lookup for the whole page; every file always gets all
        three keys so the frontend can distinguish "not tagged yet" (empty
        list, null scores, nsfw False) without probing for missing fields.
        The ``nsfw`` flag is decided here because the blur threshold is a
        SYSTEM setting regular users cannot read.
        """
        for gen_dict in gen_dicts:
            for file_dict in gen_dict.get('files') or []:
                file_dict['system_tags'] = []
                file_dict['rating_scores'] = None
                file_dict['nsfw'] = False

        if self.media_index_repository is None:
            return

        file_ids = [
            file_dict['id']
            for gen_dict in gen_dicts
            for file_dict in gen_dict.get('files') or []
        ]
        if not file_ids:
            return

        try:
            tag_data = self.media_index_repository.get_for_files(file_ids)
        except Exception:
            logger.debug("system-tag lookup failed", exc_info=True)
            return

        threshold = 0.6
        if self.settings is not None:
            try:
                threshold = float(
                    self.settings.get_setting("media_nsfw_blur_threshold", 0.6)
                )
            except (TypeError, ValueError):
                pass

        for gen_dict in gen_dicts:
            for file_dict in gen_dict.get('files') or []:
                entry = tag_data.get(file_dict['id'])
                if entry:
                    file_dict['system_tags'] = entry['system_tags']
                    ratings = entry['rating_scores'] or None
                    file_dict['rating_scores'] = ratings
                    if ratings:
                        nsfw_score = (
                            ratings.get('questionable', 0.0) + ratings.get('explicit', 0.0)
                        )
                        file_dict['nsfw'] = nsfw_score >= threshold

    def is_viewable(self, generation_id: str, viewer_id: Optional[str]) -> bool:
        if self.content_safety is None or not self.content_safety.is_restricted(viewer_id):
            return True
        return generation_id in self.content_safety.viewable_generation_ids(viewer_id, [generation_id])

    def visible_file_dicts(
        self, file_dicts: List[Dict[str, Any]], *, viewer_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        visible = self._apply_content_ledger([{'files': file_dicts}], viewer_id=viewer_id)
        return visible[0]['files'] if visible else []

    def _apply_content_ledger(
        self, gen_dicts: List[Dict[str, Any]], *, viewer_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        for gen_dict in gen_dicts:
            for file_dict in gen_dict.get('files') or []:
                file_dict['content_flagged'] = False
        if self.content_safety is None:
            return gen_dicts

        paths = [
            file_dict.get('file_path')
            for gen_dict in gen_dicts
            for file_dict in gen_dict.get('files') or []
        ]
        if not paths:
            return gen_dicts

        policy = self.content_safety.policy_for(viewer_id)
        states = self.content_safety.ledger.states(paths)

        visible: List[Dict[str, Any]] = []
        for gen_dict in gen_dicts:
            files = gen_dict.get('files') or []
            kept: List[Dict[str, Any]] = []
            for file_dict in files:
                state = states.get(file_dict.get('file_path'), 'unrated')
                if state == 'flagged':
                    file_dict['nsfw'] = True
                    file_dict['content_flagged'] = not policy.allowed
                if not policy.restricted or state == 'safe':
                    kept.append(file_dict)
                elif state == 'unrated':
                    kept.append({
                        'id': file_dict.get('id'),
                        'file_type': file_dict.get('file_type'),
                        'is_final': file_dict.get('is_final'),
                        'is_derived': file_dict.get('is_derived'),
                        'label': file_dict.get('label'),
                        'content_state': 'unrated',
                        'nsfw': False,
                        'content_flagged': False,
                        'system_tags': [],
                        'rating_scores': None,
                    })
            if files and not kept:
                continue
            if 'files' in gen_dict:
                gen_dict['files'] = kept
            visible.append(gen_dict)
        return visible

    def get_facets(self, user_id: str) -> Dict[str, Any]:
        """Return distinct modes, presets and models (with counts) for filter UIs."""
        facets = self.generation_repo.get_facets(user_id=user_id)
        names = self._preset_name_map()
        facets['presets'] = [
            {**preset, 'name': names.get(preset['id'], preset['id'])}
            for preset in facets.get('presets', [])
        ]
        facets['notes'] = self._note_facets(user_id)
        return facets

    def _note_facets(self, user_id: str) -> Dict[str, Any]:
        if self.note_facets is None:
            return {'open_generations': 0}
        return self.note_facets(user_id)

    def _batch_files(self, batch_id: str, user_id: str) -> List[Dict[str, Any]]:
        files: List[Dict[str, Any]] = []
        for prompt_index, member_id in enumerate(self.generation_repo.batch_member_ids(batch_id, user_id)):
            member = self.generation_repo.get_by_id(member_id, user_id=user_id, include_files=True)
            if member is None:
                continue
            prompt = self._authored_prompt(member)
            for entry in member.to_dict(include_files=True).get('files') or []:
                files.append({**entry, 'prompt_index': prompt_index, 'prompt': prompt, 'generation_id': member_id})
        return files

    @staticmethod
    def _authored_prompt(generation: Generation) -> Optional[str]:
        state = generation.prompt_state if isinstance(generation.prompt_state, dict) else {}
        for key in ('prompt', 'positive', 'text'):
            if isinstance(state.get(key), str):
                return state[key]
        from src.features.generation.segment_repository import generation_segment_repo
        texts = [
            segment.text for segment in generation_segment_repo.get_by_generation(generation.id)
            if segment.channel == 'positive' and not segment.is_disabled and segment.text
        ]
        return ' '.join(texts) if texts else None

    def get_by_id(
        self,
        generation_id: str,
        user_id: str,
        include_files: bool = True,
        include_batch: bool = False,
    ) -> Dict[str, Any]:
        """Get specific generation by ID with parameters and models.

        Args:
            generation_id: The generation ID
            user_id: The user ID for ownership verification
            include_files: Whether to include file records

        Returns:
            Dict with generation data, parameters, and models

        Raises:
            GenerationNotFoundException: If generation not found
        """
        generation = self._get_generation_or_raise(generation_id, user_id, include_files)

        # Get base generation data
        generation_data = generation.to_dict(include_files=include_files)
        present_origins([generation_data], self.origin_key_names)
        self._attach_note_counts([generation_data], user_id)
        if include_batch and include_files and generation.batch_id:
            generation_data['files'] = self._batch_files(generation.batch_id, user_id)
        if include_files:
            self._attach_system_tags([generation_data])
            if not self._apply_content_ledger([generation_data], viewer_id=user_id):
                raise GenerationNotFoundException(f"Generation '{generation_id}' not found")

        # Fetch and include parameters
        from src.features.generation.parameter_repository import generation_parameter_repo
        parameters = generation_parameter_repo.get_by_generation(generation_id)

        # Format parameters as {param_name: [values]}
        params_dict = {}
        for param in parameters:
            if param.parameter_name not in params_dict:
                params_dict[param.parameter_name] = []
            params_dict[param.parameter_name].append(param.to_dict()['parameter_value'])

        generation_data['parameters'] = params_dict

        # Fetch and include models. Generation history is user-facing, so the models it
        # names carry no path, size or hash - only what the model is. See docs/models.md.
        from src.features.generation.model_repository import generation_model_repo
        models = generation_model_repo.get_by_generation(generation_id)
        generation_data['models'] = [model.to_dict(admin=False) for model in models]

        # Fetch and include prompt segments (with their phrasebook provenance)
        from src.features.generation.segment_repository import generation_segment_repo
        segments = generation_segment_repo.get_by_generation(generation_id)
        generation_data['segments'] = [segment.to_dict() for segment in segments]

        # The router's decision trace, if one was captured at creation - see
        # `GenerationOrchestrator.start_generation`. `None` for a generation
        # started with no router wired, or one predating migration 009.
        generation_data['routing'] = generation.routing_decision

        # Fetch and include tags (get_history's list path already does this;
        # this by-id path never did, so every detail fetch reported no tags).
        from src.features.tags.repository import tag_repo
        tags = tag_repo.get_generation_tags(generation_id)
        generation_data['tags'] = [tag.model_dump(mode="json") for tag in tags]

        # Whether a resource profile was captured for this run (admin-only viewer
        # keys off this). Cheap file-existence check; the profile content itself
        # stays behind the admin-gated profile endpoint.
        generation_data['has_profile'] = self._has_profile(generation_id)
        generation_data['references'] = self._references_of(generation)

        return generation_data

    def _has_profile(self, generation_id: str) -> bool:
        """Whether a ``profile.jsonl`` exists on disk for this generation.

        Best-effort: ``False`` when no file store was provided or the storage
        path can't be resolved -- this flag must never break the generation
        detail response it rides on."""
        if self.file_service is None:
            return False
        try:
            return profile_paths.has_profile(
                self.file_service.base_storage_dir, generation_id
            )
        except Exception:
            logger.debug("has_profile check failed for %s", generation_id, exc_info=True)
            return False

    def get_params(
        self,
        generation_id: str,
        index: int,
        user_id: str
    ) -> Dict[str, Any]:
        """Get parameters for a specific generation and image index.

        When `generation_id` carries a `generation_sources` link (a
        standalone "enhance" run whose source field was seeded from a prior
        generation's output, rather than a bare upload - see
        `src/features/generation/orchestrator.py`'s `_parse_generation_origins`),
        params/models are inherited from the linked source generation: an own
        value that is present and non-empty wins; a missing key or an
        empty-string value falls back to the source's value at the same key.
        Models are a union (own first, then any source model not already
        present by `id`). The source's own params are themselves resolved
        through this same inheritance, so an enhance-of-enhance chain
        resolves all the way back to its root, up to
        `_MAX_PROVENANCE_DEPTH` hops (cycle-guarded).

        A generation with more than one origin field (multiple media inputs)
        only inherits from the first one, by `field_name` sort order - see
        `GenerationSourceRepository.get_by_generation`.

        Ownership is checked once, here, for `generation_id` itself; inherited
        hops are not re-checked against `user_id` because submission-time
        validation (`_validate_generation_origins`) already guaranteed every
        link points at a generation owned by the same user who created it.

        Args:
            generation_id: The generation ID
            index: The image index
            user_id: The user ID for ownership verification

        Returns:
            Dict with generation_id, index, parameters, and models

        Raises:
            GenerationNotFoundException: If generation not found
        """
        generation = self._get_generation_or_raise(generation_id, user_id)

        param_dict, models, meta, positioned = self._resolve_params_and_models(
            generation_id, index, visited=set()
        )
        ordered = [name for name in positioned if name in param_dict]
        listed = set(ordered)
        ordered.extend(name for name in sorted(param_dict) if name not in listed)

        return {
            "generation_id": generation_id,
            "index": index,
            "parameters": param_dict,
            "models": models,
            "parameter_meta": {name: meta[name] for name in param_dict if name in meta},
            "parameter_order": ordered,
            "references": self._references_of(generation),
        }

    def _references_of(self, generation: Generation) -> List[Dict[str, Any]]:
        resolver = self.preset_name_resolver
        loader = getattr(resolver, "preset_loader", None) if resolver is not None else None
        try:
            labels = media_field_labels(loader, generation.preset_id, generation.mode, generation.form_name)
            storage_dir = Path(self.file_service.base_storage_dir) if self.file_service is not None else None
            return collect_references(generation.form_data, storage_dir, labels)
        except Exception:
            logger.debug("reference extraction failed for %s", generation.id, exc_info=True)
            return []

    @staticmethod
    def _row_meta(row) -> Optional[Dict[str, str]]:
        if not row.meta:
            return None
        try:
            return normalize_param_meta(json.loads(row.meta))
        except (TypeError, ValueError):
            return None

    def _resolve_params_and_models(
        self,
        generation_id: str,
        index: int,
        visited: set,
        depth: int = 0,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, str]], List[str]]:
        """Own params/models for (generation_id, index), merged with whatever
        `generation_id`'s provenance link (if any) inherits from its source.
        See `get_params`'s docstring for the exact merge rule. No ownership
        check here - only `get_params` gates on `user_id`."""
        from src.features.generation.parameter_repository import generation_parameter_repo
        from src.features.generation.model_repository import generation_model_repo
        from src.features.generation.source_repository import generation_source_repo

        own_param_rows = generation_parameter_repo.get_by_generation_and_index(generation_id, index)
        own_params = {p.parameter_name: p.to_dict()['parameter_value'] for p in own_param_rows}
        own_meta = {}
        for row in own_param_rows:
            row_meta = self._row_meta(row)
            if row_meta:
                own_meta[row.parameter_name] = row_meta
        own_positioned = [
            row.parameter_name
            for row in sorted(
                (r for r in own_param_rows if r.position is not None), key=lambda r: r.position
            )
        ]

        own_models = [
            model.to_dict(include_providers=True, include_tags=False, admin=False)
            for model in generation_model_repo.get_by_generation(
                generation_id, include_model_info=True, include_files=True
            )
        ]

        if generation_id in visited or depth >= self._MAX_PROVENANCE_DEPTH:
            return own_params, own_models, own_meta, own_positioned

        source_link = generation_source_repo.get_primary_for_generation(generation_id)
        if source_link is None:
            return own_params, own_models, own_meta, own_positioned

        source_generation = self.generation_repo.get_by_id(source_link.source_generation_id)
        if source_generation is None:
            return own_params, own_models, own_meta, own_positioned

        inherited_params, inherited_models, inherited_meta, inherited_positioned = self._resolve_params_and_models(
            source_link.source_generation_id,
            source_link.source_file_index,
            visited | {generation_id},
            depth + 1,
        )

        merged_params = dict(own_params)
        merged_meta = dict(own_meta)
        for key, value in inherited_params.items():
            if key not in merged_params or merged_params[key] in (None, ""):
                merged_params[key] = value
                if key in inherited_meta:
                    merged_meta[key] = inherited_meta[key]

        merged_positioned = list(own_positioned)
        merged_positioned.extend(
            name for name in inherited_positioned
            if name not in own_positioned and name in merged_params and name not in own_params
        )

        merged_models = list(own_models)
        seen_ids = {m.get('id') for m in own_models}
        for model in inherited_models:
            model_id = model.get('id')
            if model_id is not None and model_id in seen_ids:
                continue
            merged_models.append(model)
            if model_id is not None:
                seen_ids.add(model_id)

        return merged_params, merged_models, merged_meta, merged_positioned

    def get_tags(self, generation_id: str, user_id: str) -> List[Dict[str, Any]]:
        """Get all tags for a generation.

        Args:
            generation_id: The generation ID
            user_id: The user ID for ownership verification

        Returns:
            List of tag dicts

        Raises:
            GenerationNotFoundException: If generation not found
        """
        # Verify ownership
        self._get_generation_or_raise(generation_id, user_id)

        from src.features.tags.repository import tag_repo
        tags = tag_repo.get_generation_tags(generation_id)
        return [tag.model_dump(mode="json") for tag in tags]

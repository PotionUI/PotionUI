import asyncio
import logging
from typing import Any, Dict, List, Optional

from src.features.generation.details_url import REQUEST_ORIGIN_KEY, resolve_public_base_url
from src.features.llm.tools.base import BaseTool, ToolContext, ToolResult
from src.features.llm.tools.builtin.domain_support import ArgumentError, bounded_int, failure, payload, unknown_arguments
from src.features.notes import validation
from src.features.notes.errors import (
    GenerationNotFound,
    LibraryItemNotFound,
    NoteError,
    NoteInvalid,
    NoteLimitReached,
    NoteNotFound,
    NoteTagUnknown,
    OutputNotFound,
)
from src.features.notes.manager import Actor
from src.features.notes.observers import note_link
from src.features.notes.presenter import time_seconds

logger = logging.getLogger(__name__)

LIST_DEFAULT = 25
LIST_MAX = 100
NOT_AVAILABLE = "Notes are not available on this server."
NOT_FOUND = "That note was not found."
SOURCES = ("history", "library")
STATUSES = ("open", "resolved")

PIN_SCHEMA = {
    "type": "object",
    "description": (
        "Where on the picture, as fractions from 0 to 1 of its width and height with the origin top left. "
        "{kind:'point', x, y} or {kind:'box', x, y, w, h} (x+w and y+h at most 1)."
    ),
    "properties": {
        "kind": {"type": "string", "enum": ["point", "box"]},
        "x": {"type": "number", "minimum": 0, "maximum": 1},
        "y": {"type": "number", "minimum": 0, "maximum": 1},
        "w": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "h": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
    },
    "required": ["kind", "x", "y"],
}


def actor_of(context: ToolContext) -> Actor:
    origin = context.origin or {}
    return Actor(author="mcp", label=origin.get("key_name"), key_id=origin.get("key_id"))


def failure_for(exc: NoteError) -> ToolResult:
    if isinstance(exc, NoteNotFound):
        return failure(NOT_FOUND)
    if isinstance(exc, OutputNotFound):
        return failure("That output was not found.")
    if isinstance(exc, GenerationNotFound):
        return failure("That generation was not found.")
    if isinstance(exc, LibraryItemNotFound):
        return failure("That library item was not found.")
    if isinstance(exc, NoteTagUnknown):
        return failure(f"Unknown note tag(s): {', '.join(exc.keys)}. Use the tag keys the user has set up.")
    if isinstance(exc, NoteLimitReached):
        return failure(str(exc))
    if isinstance(exc, NoteInvalid):
        return failure(f"'{exc.field}' {exc.reason}.")
    return failure(str(exc))


def text_argument(kwargs: Dict[str, Any], name: str, required: bool = True) -> Optional[str]:
    value = kwargs.get(name)
    if value is None or value == "":
        if required:
            raise ArgumentError(f"'{name}' is required.")
        return None
    if not isinstance(value, str):
        raise ArgumentError(f"'{name}' must be a string.")
    return value


class NoteTool(BaseTool):
    modes = ["mcp"]
    mcp = True
    group = "Notes"
    context_group = "library"
    icon = "message-square"

    async def execute(self, context: ToolContext, **kwargs) -> ToolResult:
        unknown = unknown_arguments(self, kwargs)
        if unknown is not None:
            return unknown
        if context.notes is None:
            return failure(NOT_AVAILABLE)
        try:
            return await self.run(context, **kwargs)
        except ArgumentError as exc:
            return failure(str(exc))
        except NoteError as exc:
            return failure_for(exc)

    async def run(self, context: ToolContext, **kwargs) -> ToolResult:
        raise NotImplementedError

    def _note_id_property(self) -> Dict[str, Any]:
        return {"type": "string", "description": "The id of the note, from list_notes or get_generation_results."}


def listed(note: Dict[str, Any]) -> Dict[str, Any]:
    time = note["time"]
    target = note["target"]
    return {
        "id": note["id"],
        "status": note["status"],
        "tags": note["tags"],
        "text": note["text"],
        "time": {"start_s": time["start_ms"] / 1000, "end_s": time["end_ms"] / 1000} if time else None,
        "pin": note["pin"],
        "target": {k: target[k] for k in ("kind", "generation_id", "output_id", "library_item_id") if k in target},
        "has_unread_reply": note["has_unread_reply"],
        "last_activity_at": note["last_activity_at"],
    }


class ListNotesTool(NoteTool):
    name = "list_notes"
    read_only = True
    user_description = "Reads the review notes on your generations and library items."

    @property
    def description(self) -> str:
        return (
            "List the user's review notes, newest activity first: what is wrong with an output, where, and "
            "(for video) when. Each note has an id, status (open or resolved), tags, text, pin (fractions of "
            "the picture), time in seconds, its target and whether it has a reply the user has not read yet. "
            f"'limit' defaults to {LIST_DEFAULT} (at most {LIST_MAX}); pass 'next_cursor' back as 'cursor' for "
            "the next page. Read one note in full with get_note."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": list(SOURCES), "description": "Only notes on generations (history) or on library items."},
                "status": {"type": "string", "enum": list(STATUSES)},
                "preset": {"type": "string", "description": "Only notes on generations made with this preset id."},
                "mode": {"type": "string", "description": "Only notes on generations of this mode."},
                "tag": {"type": "string", "description": "Only notes carrying this tag key."},
                "generation_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": LIST_MAX, "default": LIST_DEFAULT},
                "cursor": {"type": "string"},
            },
            "required": [],
        }

    async def run(self, context: ToolContext, **kwargs) -> ToolResult:
        source = kwargs.get("source") or None
        status = kwargs.get("status") or None
        if source is not None and source not in SOURCES:
            raise ArgumentError(f"'source' must be one of {', '.join(SOURCES)}.")
        if status is not None and status not in STATUSES:
            raise ArgumentError(f"'status' must be one of {', '.join(STATUSES)}.")
        limit = bounded_int(kwargs, "limit", LIST_DEFAULT, 1, LIST_MAX)
        page = await asyncio.to_thread(
            context.notes.inbox,
            context.user_id,
            source=source,
            status=status,
            preset=kwargs.get("preset") or None,
            mode=kwargs.get("mode") or None,
            tag=kwargs.get("tag") or None,
            generation_id=kwargs.get("generation_id") or None,
            limit=limit,
            cursor=kwargs.get("cursor") or None,
        )
        return payload({"notes": [listed(note) for note in page["notes"]], "next_cursor": page["next_cursor"]})


async def generation_context(context: ToolContext, generation_id: str) -> Optional[Dict[str, Any]]:
    facade = context.generation_history_facade
    if facade is None:
        return None
    try:
        detail = await facade.get_by_id_async(generation_id, context.user_id, False, False)
    except Exception:
        logger.warning("could not read the generation behind a note", exc_info=True)
        return None
    info: Dict[str, Any] = {
        "id": generation_id,
        "preset_id": detail.get("preset_id"),
        "mode": detail.get("mode"),
        "status": detail.get("status"),
    }
    if detail.get("parameters"):
        info["params"] = detail["parameters"]
    errors = [
        {key: detail.get(key) for key in ("error_code", "error_user_message", "error_message", "failed_pipe_name", "failed_at_step") if detail.get(key)}
    ]
    errors = [error for error in errors if error]
    return {"generation": {k: v for k, v in info.items() if v is not None}, "run_errors": errors}


class GetNoteTool(NoteTool):
    name = "get_note"
    read_only = True
    user_description = "Reads one review note with its thread and the settings of the generation it is about."

    @property
    def description(self) -> str:
        return (
            "Read one review note in full: its text, tags, pin (fractions of the picture), time in seconds, the "
            "output it points at (file_id, url), the generation it came from (preset, mode and parameters; "
            "absent for library uploads), any run errors, the whole reply thread and the generations already "
            "linked as reruns. Reading does not mark anything read. Answer with reply_to_note or resolve_note."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"note_id": self._note_id_property()}, "required": ["note_id"]}

    async def run(self, context: ToolContext, **kwargs) -> ToolResult:
        note_id = text_argument(kwargs, "note_id")
        detail = await asyncio.to_thread(context.notes.get, context.user_id, note_id)
        target = detail["target"]
        output = detail.get("output") or {}
        time = detail["time"]
        result: Dict[str, Any] = {
            "id": detail["id"],
            "status": detail["status"],
            "tags": detail["tags"],
            "text": detail["text"],
            "pin": detail["pin"],
            "time": (
                {"start_s": time["start_ms"] / 1000, "end_s": time["end_ms"] / 1000, **({"fps": output["fps"]} if output.get("fps") else {})}
                if time else None
            ),
            "target": {k: target[k] for k in ("kind", "generation_id", "output_id", "library_item_id", "output_index", "media_type") if k in target},
            "output": {
                "file_id": target.get("output_id"),
                "library_item_id": target.get("library_item_id"),
                "url": self._absolute(context, output.get("url")),
                "media_type": output.get("media_type"),
                "width": output.get("width"),
                "height": output.get("height"),
            },
            "origin": detail["origin"],
            "origin_label": detail["origin_label"],
            "thread": [
                {k: message[k] for k in ("id", "author", "kind", "text", "origin_label", "follow_up_generation_id", "created_at")}
                for message in detail["thread"]
            ],
            "linked_generations": await asyncio.to_thread(
                context.notes.generation_states, context.user_id, detail["linked_generation_ids"]
            ),
            "details_url": self._absolute(context, note_link_for(detail)),
        }
        generation_id = target.get("generation_id")
        result["run_errors"] = []
        if generation_id:
            extra = await generation_context(context, generation_id)
            if extra is not None:
                result["generation"] = extra["generation"]
                result["run_errors"] = extra["run_errors"]
            else:
                result["generation"] = {"id": generation_id}
        result["output"] = {k: v for k, v in result["output"].items() if v is not None}
        return payload({k: v for k, v in result.items() if v is not None})

    @staticmethod
    def _absolute(context: ToolContext, path: Optional[str]) -> Optional[str]:
        if not path:
            return None
        return f"{resolve_public_base_url(context.settings, context.session_metadata.get(REQUEST_ORIGIN_KEY))}{path}"


def note_link_for(detail: Dict[str, Any]) -> str:
    target = detail["target"]
    if target.get("generation_id"):
        return f"/history?generation={target['generation_id']}&note={detail['id']}"
    return f"/library?item={target.get('library_item_id')}&note={detail['id']}"


class ReplyToNoteTool(NoteTool):
    name = "reply_to_note"
    user_description = "Answers one of your review notes."

    @property
    def description(self) -> str:
        return (
            "Reply in a review note's thread, as this client. Use it to say what you found or changed. Pass "
            "'follow_up_generation_id' to link the generation you started to fix it; the user sees it as a "
            "rerun card. The user is notified. Replying does not resolve the note: use resolve_note for that."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "note_id": self._note_id_property(),
                "text": {"type": "string", "maxLength": validation.MESSAGE_LIMIT},
                "follow_up_generation_id": {"type": "string", "description": "A generation of the user's that reruns the fix."},
            },
            "required": ["note_id", "text"],
        }

    async def run(self, context: ToolContext, **kwargs) -> ToolResult:
        note_id = text_argument(kwargs, "note_id")
        message = await asyncio.to_thread(
            context.notes.add_message,
            context.user_id, note_id, kwargs.get("text"), kwargs.get("follow_up_generation_id"), actor_of(context),
        )
        status = await asyncio.to_thread(context.notes.status_of, context.user_id, note_id)
        return payload({"note_id": note_id, "message_id": message["id"], "status": status})


class ResolveNoteTool(NoteTool):
    name = "resolve_note"
    user_description = "Marks one of your review notes resolved."

    @property
    def description(self) -> str:
        return (
            "Resolve a review note, optionally with a closing message and a link to the rerun that fixed it. "
            "The user is notified and can reopen it. Resolving an already resolved note changes nothing."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "note_id": self._note_id_property(),
                "text": {"type": "string", "maxLength": validation.MESSAGE_LIMIT},
                "follow_up_generation_id": {"type": "string"},
            },
            "required": ["note_id"],
        }

    async def run(self, context: ToolContext, **kwargs) -> ToolResult:
        note_id = text_argument(kwargs, "note_id")
        result = await asyncio.to_thread(
            context.notes.resolve,
            context.user_id, note_id, kwargs.get("text"), kwargs.get("follow_up_generation_id"), actor_of(context),
        )
        return payload({"note_id": result["note_id"], "status": result["status"]})


class AddNoteTool(NoteTool):
    name = "add_note"
    user_description = "Flags a problem you found on one of your outputs or library items."

    @property
    def description(self) -> str:
        return (
            "Flag a finding on an output (output_id, a file id from get_generation_results) or a library item "
            "(library_item_id), exactly one of the two. 'tags' are the user's tag keys; 'pin' marks where; for "
            "a video 'time' is {start_s, end_s?} in seconds with 0.1 precision. The note is stored as coming "
            "from this client and the user is notified."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "output_id": {"type": "string"},
                "library_item_id": {"type": "string"},
                "text": {"type": "string", "maxLength": validation.TEXT_LIMIT},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": validation.TAG_LIMIT},
                "pin": PIN_SCHEMA,
                "time": {
                    "type": "object",
                    "properties": {"start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0}},
                    "required": ["start_s"],
                },
            },
            "required": ["text"],
        }

    async def run(self, context: ToolContext, **kwargs) -> ToolResult:
        output_id, item_id = kwargs.get("output_id") or None, kwargs.get("library_item_id") or None
        if bool(output_id) == bool(item_id):
            raise ArgumentError("Give exactly one of 'output_id' or 'library_item_id'.")
        body: Dict[str, Any] = {"text": kwargs.get("text"), "tags": kwargs.get("tags"), "pin": kwargs.get("pin")}
        if kwargs.get("time") is not None:
            body["time"] = validation.time_from_seconds(kwargs["time"])
        actor = actor_of(context)
        if output_id:
            created = await asyncio.to_thread(context.notes.create_for_output, context.user_id, output_id, body, actor)
        else:
            created = await asyncio.to_thread(
                context.notes.create_for_library_item, context.user_id, item_id, body, actor
            )
        return payload({"note_id": created["id"], "status": created["status"]})


NOTES_TOOLS = [ListNotesTool, GetNoteTool, ReplyToNoteTool, ResolveNoteTool, AddNoteTool]

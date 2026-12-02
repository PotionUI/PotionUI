import asyncio
import base64
import json
import logging
from typing import Any, Callable, Dict, List, Optional

from . import core_bridge, crop, service, validation
from .core_bridge import BaseTool, ToolContext, ToolResult
from .errors import StorylineError, invalid

logger = logging.getLogger("plugins.storyline")

MAX_CROPS = 6
SOURCE_KEYS = ("output_id", "generation_id", "library_item_id")

SOURCE_PROPERTIES = {
    "output_id": {"type": "string", "description": "Id of a finished picture or video in the user's history"},
    "generation_id": {
        "type": "string",
        "description": "Id of a generation, finished or still running. A running one shows as pending and fills in when it ends",
    },
    "library_item_id": {"type": "string", "description": "Id of a Library item the user uploaded"},
}

PIN_SCHEMA = {
    "type": "object",
    "description": "Where on the picture the comment points, as fractions 0 to 1 of its width and height",
    "properties": {
        "kind": {"type": "string", "enum": ["point", "box"]},
        "x": {"type": "number"},
        "y": {"type": "number"},
        "w": {"type": "number", "description": "Box width, boxes only"},
        "h": {"type": "number", "description": "Box height, boxes only"},
    },
    "required": ["kind", "x", "y"],
}

FRAME_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string", "enum": list(("main", "angle", "first", "last", "reference"))},
        "label": {"type": "string", "description": "Optional name; frames are lettered A, B, C when empty"},
        **SOURCE_PROPERTIES,
    },
}

ADDRESSES = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Ids of the comments this revision answers. They are marked addressed and the reviewer is asked to check them",
}


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _source(arguments: Dict[str, Any]) -> Dict[str, Any]:
    found = {key: arguments[key] for key in SOURCE_KEYS if arguments.get(key)}
    if not found:
        raise invalid("give output_id, generation_id or library_item_id", "source")
    return found


def _seconds(value: Any) -> Optional[int]:
    return None if value is None else validation.seconds_to_ms(value)


def _block_input(item: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise invalid("each block must be an object", "blocks")
    duration = item.get("duration_s")
    return {
        "title": item.get("title"),
        "intent": item.get("intent"),
        "duration_ms": _seconds(duration),
        "position": item.get("position"),
        "frames": [
            {"role": frame.get("role", "main"), "label": frame.get("label"), "source": _source(frame)}
            for frame in (item.get("frames") or [])
            if isinstance(frame, dict)
        ],
    }


def _revision_brief(revision: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if revision is None:
        return None
    return {
        "id": revision["id"],
        "number": revision["number"],
        "state": revision["state"],
        "by": revision["created_by"]["kind"],
        "output_id": revision["output_id"],
        "generation_id": revision["generation_id"],
        "message": revision["message"],
    }


def compact(tree: Dict[str, Any]) -> Dict[str, Any]:
    def current(holder: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        found = next((item for item in holder["revisions"] if item["id"] == holder["current_revision_id"]), None)
        return _revision_brief(found)

    blocks = []
    for block in tree["blocks"]:
        frames = []
        for frame in block["frames"]:
            frames.append(
                {
                    "id": frame["id"],
                    "label": frame["label"],
                    "role": frame["role"],
                    "current": current(frame),
                    "revisions": len(frame["revisions"]),
                    "pending_candidates": sum(
                        1 for item in frame["revisions"] if item["candidate_group"] and item["candidate_state"] == "pending"
                    ),
                    "open_comments": frame["open_comments"],
                }
            )
        blocks.append(
            {
                "id": block["id"],
                "position": block["position"],
                "title": block["title"],
                "intent": block["intent"],
                "duration_s": round(block["duration_ms"] / 1000, 2),
                "status": block["status"],
                "approved": block["approved_at"] is not None,
                "clip_id": block["clip_id"],
                "open_comments": block["open_comments"],
                "addressed_comments": block["addressed_comments"],
                "frames": frames,
            }
        )
    clips = [
        {
            "id": clip["id"],
            "title": clip["title"],
            "block_ids": clip["block_ids"],
            "status": clip["status"],
            "duration_s": round(clip["duration_ms"] / 1000, 2),
            "approved": clip["approved_at"] is not None,
            "current": current(clip),
            "open_comments": clip["open_comments"],
        }
        for clip in tree["clips"]
    ]
    return {
        "id": tree["id"],
        "title": tree["title"],
        "brief": tree["brief"],
        "aspect": tree["aspect"],
        "width": tree["width"],
        "height": tree["height"],
        "blocks": blocks,
        "clips": clips,
        "waiting_on_user": [item["summary"] for item in tree["waiting"]],
    }


class StorylineTool(BaseTool):
    group = "Storyline"
    icon = "layout-grid"
    mcp = True
    context_group = "storyline"
    requires_approval = False

    async def run(self, context: ToolContext, work: Callable[[service.Caller], Any]) -> ToolResult:
        user = await asyncio.to_thread(core_bridge.get_user, context.user_id)
        if user is None:
            return ToolResult(success=False, data="", error="not_found: the signed-in user could not be found")
        origin = context.origin if isinstance(context.origin, dict) else {}
        label = origin.get("key_name") if origin.get("kind") == "mcp" else None
        caller = service.caller_for_agent(user, label)
        try:
            payload = await asyncio.to_thread(work, caller)
        except StorylineError as error:
            return ToolResult(success=False, data="", error=f"{error.code}: {error.message}")
        if isinstance(payload, ToolResult):
            return payload
        return ToolResult(success=True, data=_json(payload))


class StorylineListTool(StorylineTool):
    name = "storyline_list"
    read_only = True
    user_description = "Lists your storylines."

    @property
    def description(self) -> str:
        return (
            "List the user's storylines: boards where a video is planned as blocks (scenes), frames (pictures) and clips "
            "(grouped blocks). Returns id, title, aspect, how many blocks and clips, and how many things wait on the user."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, context: ToolContext, **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            items = service.list_storylines(caller)["storylines"]
            return {
                "storylines": [
                    {
                        "id": item["id"],
                        "title": item["title"],
                        "aspect": item["aspect"],
                        "blocks": item["block_count"],
                        "clips": item["clip_count"],
                        "duration_s": round(item["duration_ms"] / 1000, 2),
                        "waiting_on_user": item["waiting_count"],
                        "updated_at": item["updated_at"],
                    }
                    for item in items
                ]
            }

        return await self.run(context, work)


class StorylineGetTool(StorylineTool):
    name = "storyline_get"
    read_only = True
    user_description = "Reads one storyline: its blocks, frames, clips and what is waiting."

    @property
    def description(self) -> str:
        return (
            "Read one storyline as a compact tree: the brief, every block with its status (draft, changes_requested, approved, "
            "in_clip, clip_ready), its frames with their current revision, the clips, and what waits on the user. "
            "Call it before changing anything, and use storyline_feedback to read the user's comments."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"storyline_id": {"type": "string"}},
            "required": ["storyline_id"],
        }

    async def execute(self, context: ToolContext, storyline_id: str = "", **kwargs) -> ToolResult:
        return await self.run(context, lambda caller: compact(service.get_storyline(caller, storyline_id)))


class StorylineCreateTool(StorylineTool):
    name = "storyline_create"
    user_description = "Starts a storyline, optionally with its first blocks and frames."

    @property
    def description(self) -> str:
        return (
            "Create a storyline, the board where the user and you plan a video. Give a title, a brief and an aspect ratio "
            "such as 9:16 or 16:9, and optionally the blocks: each block is one scene with a title, an intent (what must "
            "happen), a duration in seconds and frames (pictures with a role main, angle, first, last or reference). "
            "The result also says whether an image preset and a video preset are ready to use, so you know what you can generate."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "brief": {"type": "string", "description": "What the whole video is about, in a few sentences"},
                "aspect": {"type": "string", "description": "Such as 16:9 (default), 9:16, 1:1"},
                "blocks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "intent": {"type": "string"},
                            "duration_s": {"type": "number"},
                            "frames": {"type": "array", "items": FRAME_SCHEMA},
                        },
                        "required": ["title"],
                    },
                },
            },
            "required": ["title"],
        }

    async def execute(
        self, context: ToolContext, title: str = "", brief: str = "", aspect: str = "16:9", blocks: Optional[list] = None, **kwargs
    ) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            prepared = [_block_input(item) for item in (blocks or [])]
            tree = service.create_storyline(caller, title, brief, aspect, prepared)
            return {**compact(tree), "capabilities": core_bridge.capabilities(caller.user)}

        return await self.run(context, work)


class StorylineUpdateTool(StorylineTool):
    name = "storyline_update"
    user_description = "Changes the title or brief of a storyline."

    @property
    def description(self) -> str:
        return "Change a storyline's title or brief. Use it when the direction of the whole video changes."

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"storyline_id": {"type": "string"}, "title": {"type": "string"}, "brief": {"type": "string"}},
            "required": ["storyline_id"],
        }

    async def execute(self, context: ToolContext, storyline_id: str = "", **kwargs) -> ToolResult:
        changes = {key: kwargs[key] for key in ("title", "brief") if key in kwargs}
        return await self.run(
            context, lambda caller: compact(service.update_storyline(caller, storyline_id, changes))
        )


class StorylineBlockAddTool(StorylineTool):
    name = "storyline_block_add"
    user_description = "Adds a block (a scene) to a storyline."

    @property
    def description(self) -> str:
        return (
            "Add a block, one scene of the video, to a storyline. Give a title, the intent (what happens and why) and a "
            "duration in seconds. A position (0 is first) inserts it before the block at that place; without it the block goes last."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "storyline_id": {"type": "string"},
                "title": {"type": "string"},
                "intent": {"type": "string"},
                "duration_s": {"type": "number"},
                "position": {"type": "integer"},
                "frames": {"type": "array", "items": FRAME_SCHEMA},
            },
            "required": ["storyline_id", "title"],
        }

    async def execute(self, context: ToolContext, storyline_id: str = "", **kwargs) -> ToolResult:
        return await self.run(
            context, lambda caller: service.add_block(caller, storyline_id, _block_input(kwargs))
        )


class StorylineBlockUpdateTool(StorylineTool):
    name = "storyline_block_update"
    user_description = "Changes a block's title, intent, duration or place."

    @property
    def description(self) -> str:
        return (
            "Change a block: its title, intent, duration in seconds, or its position in the storyline (0 is first). "
            "Changing the duration does not touch a clip that already covers the block."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "block_id": {"type": "string"},
                "title": {"type": "string"},
                "intent": {"type": "string"},
                "duration_s": {"type": "number"},
                "position": {"type": "integer"},
            },
            "required": ["block_id"],
        }

    async def execute(self, context: ToolContext, block_id: str = "", **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            changes = {key: kwargs[key] for key in ("title", "intent", "position") if key in kwargs}
            if kwargs.get("duration_s") is not None:
                changes["duration_ms"] = validation.seconds_to_ms(kwargs["duration_s"])
            return service.update_block(caller, block_id, changes)

        return await self.run(context, work)


class StorylineBlockRemoveTool(StorylineTool):
    name = "storyline_block_remove"
    user_description = "Removes a block with its frames and comments."

    @property
    def description(self) -> str:
        return "Remove a block, with its frames, revisions and comments. Do this only when the user asked for it."

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"block_id": {"type": "string"}}, "required": ["block_id"]}

    async def execute(self, context: ToolContext, block_id: str = "", **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            service.remove_block(caller, block_id)
            return {"removed": block_id}

        return await self.run(context, work)


class StorylineFrameSetTool(StorylineTool):
    name = "storyline_frame_set"
    user_description = "Adds a frame to a block, or posts a new revision of a frame."

    @property
    def description(self) -> str:
        return (
            "Put a picture on a block. Without frame_id it adds a new frame to the block (give a role: main, angle, first, "
            "last or reference, and an optional label). With frame_id it posts a new revision of that frame, which becomes "
            "its current picture. Name the picture with output_id, generation_id (may still be running) or library_item_id. "
            "message explains what changed; addresses lists the ids of the comments this revision answers, so the user is "
            "asked to check exactly those. You cannot approve anything or resolve comments."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "block_id": {"type": "string"},
                "frame_id": {"type": "string", "description": "The frame to revise; leave out to add a new frame"},
                "role": {"type": "string", "enum": ["main", "angle", "first", "last", "reference"]},
                "label": {"type": "string"},
                "message": {"type": "string"},
                "addresses": ADDRESSES,
                **SOURCE_PROPERTIES,
            },
            "required": ["block_id"],
        }

    async def execute(self, context: ToolContext, block_id: str = "", frame_id: str = "", **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            source = _source(kwargs)
            if frame_id:
                return service.add_frame_revision(
                    caller, frame_id, {"source": source, "message": kwargs.get("message"), "addresses": kwargs.get("addresses")}
                )
            return service.add_frame(
                caller, block_id, {"role": kwargs.get("role", "main"), "label": kwargs.get("label"), "source": source}
            )

        return await self.run(context, work)


class StorylineFrameCandidatesTool(StorylineTool):
    name = "storyline_frame_candidates"
    user_description = "Offers two to four alternative pictures for a frame to choose from."

    @property
    def description(self) -> str:
        return (
            "Offer 2 to 4 alternative pictures for one frame. The user picks one, and only that one becomes the frame's current "
            "picture. Name each with output_id, generation_id or library_item_id."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string"},
                "sources": {"type": "array", "items": {"type": "object", "properties": SOURCE_PROPERTIES}, "minItems": 2, "maxItems": 4},
                "message": {"type": "string"},
            },
            "required": ["frame_id", "sources"],
        }

    async def execute(self, context: ToolContext, frame_id: str = "", sources: Optional[list] = None, message: str = "", **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            prepared = [_source(item) if isinstance(item, dict) else item for item in (sources or [])]
            created = service.add_candidates(caller, frame_id, {"sources": prepared, "message": message})
            return {"candidates": [_revision_brief(item) for item in created]}

        return await self.run(context, work)


class StorylineClipGroupTool(StorylineTool):
    name = "storyline_clip_group"
    user_description = "Groups approved blocks into a clip to be generated as one video."

    @property
    def description(self) -> str:
        return (
            "Group blocks that follow each other into a clip, the unit that is generated as one video. Only blocks the user "
            "has approved can be grouped; if some are not approved the error names them, and you wait for the user to approve. "
            "A block belongs to at most one clip."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "storyline_id": {"type": "string"},
                "block_ids": {"type": "array", "items": {"type": "string"}},
                "title": {"type": "string"},
            },
            "required": ["storyline_id", "block_ids"],
        }

    async def execute(self, context: ToolContext, storyline_id: str = "", block_ids: Optional[list] = None, title: str = "", **kwargs) -> ToolResult:
        return await self.run(
            context,
            lambda caller: service.create_clip(
                caller, storyline_id, {"block_ids": block_ids, "title": title}, approved_only=True
            ),
        )


class StorylineClipSetTool(StorylineTool):
    name = "storyline_clip_set"
    user_description = "Posts a new take of a clip."

    @property
    def description(self) -> str:
        return (
            "Post a video as the next take (revision) of a clip. Name it with output_id, generation_id (may still be running) "
            "or library_item_id. message explains what changed; addresses lists the comment ids this take answers. "
            "You cannot approve the clip or resolve comments."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "clip_id": {"type": "string"},
                "message": {"type": "string"},
                "addresses": ADDRESSES,
                **SOURCE_PROPERTIES,
            },
            "required": ["clip_id"],
        }

    async def execute(self, context: ToolContext, clip_id: str = "", **kwargs) -> ToolResult:
        return await self.run(
            context,
            lambda caller: service.add_clip_revision(
                caller, clip_id, {"source": _source(kwargs), "message": kwargs.get("message"), "addresses": kwargs.get("addresses")}
            ),
        )


class StorylineFeedbackTool(StorylineTool):
    name = "storyline_feedback"
    read_only = True
    user_description = "Reads the user's open comments on a storyline, with the cropped pictures they point at."

    @property
    def description(self) -> str:
        return (
            "Read what the user wants changed: every open comment on a storyline with the block's title and intent, the frame, "
            "the pin and, when the comment points at part of a picture, a crop of that region attached as an image. "
            "Also lists frames that have candidates waiting for the user's pick. After you answer a comment, cite its id in "
            "addresses when you post the revision."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"storyline_id": {"type": "string"}}, "required": ["storyline_id"]}

    async def execute(self, context: ToolContext, storyline_id: str = "", **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> ToolResult:
            report = service.feedback(caller, storyline_id)
            blocks: List[Dict[str, Any]] = []
            first: Optional[str] = None
            for item in report["items"]:
                if item["crop_url"] is None or len(blocks) >= MAX_CROPS * 2:
                    continue
                try:
                    encoded = base64.b64encode(crop.comment_crop(caller, item["comment"]["id"])).decode("ascii")
                except StorylineError:
                    continue
                first = first or encoded
                blocks.append({"type": "text", "text": f"Crop of comment {item['comment']['id']} (number {item['comment']['number']})"})
                blocks.append({"type": "image", "data": encoded, "mimeType": "image/png"})
            return ToolResult(success=True, data=_json(report), image_data=first, mcp_content=blocks or None)

        return await self.run(context, work)


class StorylineCommentAddTool(StorylineTool):
    name = "storyline_comment_add"
    user_description = "Writes a comment or a reply on a storyline."

    @property
    def description(self) -> str:
        return (
            "Write a comment on a block, a frame or a clip, or reply in a thread by giving parent_id. Use it to ask the user a "
            "question or explain a choice. A clip comment may carry a time range in seconds. You cannot resolve or reopen "
            "comments; the user does that."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "storyline_id": {"type": "string"},
                "subject_kind": {"type": "string", "enum": ["block", "frame", "clip"]},
                "subject_id": {"type": "string"},
                "text": {"type": "string"},
                "parent_id": {"type": "string", "description": "The comment you reply to"},
                "pin": PIN_SCHEMA,
                "time_start_s": {"type": "number"},
                "time_end_s": {"type": "number"},
            },
            "required": ["storyline_id", "text"],
        }

    async def execute(self, context: ToolContext, storyline_id: str = "", **kwargs) -> ToolResult:
        def work(caller: service.Caller) -> Any:
            payload = {
                "subject_kind": kwargs.get("subject_kind"),
                "subject_id": kwargs.get("subject_id"),
                "text": kwargs.get("text"),
                "parent_id": kwargs.get("parent_id"),
                "pin": kwargs.get("pin"),
                "time_start_ms": _seconds(kwargs.get("time_start_s")),
                "time_end_ms": _seconds(kwargs.get("time_end_s")),
            }
            return service.add_comment(caller, storyline_id, payload)

        return await self.run(context, work)

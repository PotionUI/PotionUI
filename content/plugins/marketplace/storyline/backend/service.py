from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from . import core_bridge, events, model, repo, sources, validation
from .errors import agent_not_allowed, conflict, forbidden, invalid, not_found

MAX_FRAMES_PER_BLOCK = 16
MIN_CANDIDATES = 2
MAX_CANDIDATES = 4
ACTIVITY_LIMIT = 200


@dataclass(frozen=True)
class Caller:
    user: Any
    user_id: str
    is_admin: bool
    actor_kind: str
    actor_label: str

    @property
    def is_agent(self) -> bool:
        return self.actor_kind == "agent"

    @property
    def actor(self) -> Dict[str, str]:
        return model.actor_json(self.actor_kind, self.actor_label)


def caller_from_user(user: Any) -> Caller:
    grant = getattr(user, "key", None)
    account = getattr(user, "account_type", None)
    admin = str(getattr(account, "value", account)) == "admin"
    if grant is not None:
        label = (getattr(grant, "name", "") or "").strip() or "Agent"
        return Caller(user, user.id, admin, "agent", label)
    return Caller(user, user.id, admin, "user", getattr(user, "username", "") or "You")


def caller_for_agent(user: Any, label: Optional[str] = None) -> Caller:
    return Caller(user, user.id, False, "agent", (label or "").strip() or "Agent")


def _open(caller: Caller, storyline_id: str, write: bool = True) -> model.Board:
    snapshot = model.load(storyline_id)
    if snapshot is None:
        raise not_found("Storyline not found")
    owner = snapshot.storyline["owner_user_id"]
    if owner != caller.user_id and not (caller.is_admin and not write):
        raise not_found("Storyline not found")
    return model.Board(snapshot)


def _storyline_of(table: str, row_id: str, label: str) -> str:
    found = repo.get(table, row_id)
    if found is None:
        raise not_found(f"{label} not found")
    return found["storyline_id"]


def _block_board(caller: Caller, block_id: str, write: bool = True) -> tuple:
    board = _open(caller, _storyline_of("storyline_blocks", block_id, "Block"), write)
    return board, board.block_by_id[block_id]


def _frame_board(caller: Caller, frame_id: str, write: bool = True) -> tuple:
    board = _open(caller, _storyline_of("storyline_frames", frame_id, "Frame"), write)
    return board, board.frame_by_id[frame_id]


def _clip_board(caller: Caller, clip_id: str, write: bool = True) -> tuple:
    board = _open(caller, _storyline_of("storyline_clips", clip_id, "Clip"), write)
    return board, board.clip_by_id[clip_id]


def comment_board(caller: Caller, comment_id: str, write: bool = True) -> tuple:
    board = _open(caller, _storyline_of("storyline_comments", comment_id, "Comment"), write)
    return board, board.comment_by_id[comment_id]


def _fresh(storyline_id: str) -> model.Board:
    snapshot = model.load(storyline_id)
    return model.Board(snapshot)


def _done(
    caller: Caller,
    board: model.Board,
    verb: str,
    summary: str,
    subject_kind: Optional[str] = None,
    subject_id: Optional[str] = None,
    agent_blocks: Optional[Iterable[str]] = None,
) -> model.Board:
    storyline = board.storyline
    repo.insert(
        "storyline_activity",
        {
            "id": repo.new_id(),
            "storyline_id": storyline["id"],
            "actor_kind": caller.actor_kind,
            "actor_label": caller.actor_label,
            "verb": verb,
            "summary": summary,
            "subject_kind": subject_kind,
            "subject_id": subject_id,
            "created_at": repo.now_iso(),
        },
    )
    repo.update("storylines", storyline["id"], {"updated_at": repo.now_iso()})
    fresh = _fresh(storyline["id"])
    events.storyline_updated(storyline["owner_user_id"], storyline["id"], caller.actor)
    if agent_blocks is not None and caller.is_agent:
        events.NOTIFIER.agent_updated(
            storyline["id"], storyline["owner_user_id"], storyline["title"], list(agent_blocks), len(fresh.waiting())
        )
    return fresh


def _quote(value: str) -> str:
    return f"“{value}”"


def _renumber(storyline_id: str, ordered_ids: List[str], current: Dict[str, Dict[str, Any]]) -> None:
    for index, block_id in enumerate(ordered_ids):
        if current[block_id]["position"] != index:
            repo.update("storyline_blocks", block_id, {"position": index})


def _contiguous(positions: List[int]) -> bool:
    ordered = sorted(positions)
    return all(second - first == 1 for first, second in zip(ordered, ordered[1:]))


def _check_clips_after(board: model.Board, ordered_ids: List[str]) -> None:
    index = {block_id: position for position, block_id in enumerate(ordered_ids)}
    for clip in board.clips:
        if not _contiguous([index[block_id] for block_id in clip["block_ids"] if block_id in index]):
            raise conflict("clip_not_contiguous", f"This would split the clip {_quote(board.clip_title(clip))}")


def list_storylines(caller: Caller) -> Dict[str, Any]:
    rows = repo.rows("SELECT id FROM storylines WHERE owner_user_id = ? ORDER BY updated_at DESC, id DESC", (caller.user_id,))
    return {"storylines": [_fresh(item["id"]).summary_json() for item in rows]}


def get_storyline(caller: Caller, storyline_id: str) -> Dict[str, Any]:
    return _open(caller, storyline_id, write=False).storyline_json()


def create_storyline(
    caller: Caller,
    title: Any,
    brief: Any = None,
    aspect: Any = None,
    blocks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    clean_title = validation.title(title)
    clean_brief = validation.text(brief, "brief", validation.BRIEF_LIMIT, allow_empty=True)
    ratio, width, height = validation.aspect(aspect)
    prepared = [_prepare_block(item) for item in (blocks or [])]
    now = repo.now_iso()
    storyline_id = repo.new_id()
    repo.insert(
        "storylines",
        {
            "id": storyline_id,
            "owner_user_id": caller.user_id,
            "title": clean_title,
            "brief": clean_brief,
            "aspect": ratio,
            "width": width,
            "height": height,
            "created_by_kind": caller.actor_kind,
            "created_by_label": caller.actor_label,
            "created_at": now,
            "updated_at": now,
        },
    )
    board = _fresh(storyline_id)
    for index, item in enumerate(prepared):
        block_id = _insert_block(storyline_id, item, index)
        for frame in item["frames"]:
            _insert_frame(caller, storyline_id, block_id, frame)
    board = _done(caller, board, "storyline.created", f"{caller.actor_label} created {_quote(clean_title)}", "storyline", storyline_id)
    return board.storyline_json()


def update_storyline(caller: Caller, storyline_id: str, changes: Dict[str, Any]) -> Dict[str, Any]:
    board = _open(caller, storyline_id)
    values: Dict[str, Any] = {}
    if "title" in changes:
        values["title"] = validation.title(changes["title"])
    if "brief" in changes:
        values["brief"] = validation.text(changes["brief"], "brief", validation.BRIEF_LIMIT, allow_empty=True)
    if "aspect" in changes:
        ratio, width, height = validation.aspect(changes["aspect"])
        values.update({"aspect": ratio, "width": width, "height": height})
    repo.update("storylines", storyline_id, values)
    board = _done(
        caller, board, "storyline.updated", f"{caller.actor_label} edited {_quote(values.get('title', board.storyline['title']))}", "storyline", storyline_id
    )
    return board.storyline_json()


def delete_storyline(caller: Caller, storyline_id: str) -> None:
    board = _open(caller, storyline_id)
    storyline_id = board.storyline["id"]
    for table in (
        "storyline_activity",
        "storyline_comments",
        "storyline_revisions",
        "storyline_clips",
        "storyline_frames",
        "storyline_blocks",
    ):
        repo.execute(f"DELETE FROM {table} WHERE storyline_id = ?", (storyline_id,))
    repo.execute("DELETE FROM storylines WHERE id = ?", (storyline_id,))
    events.storyline_updated(board.storyline["owner_user_id"], storyline_id, caller.actor)


def _prepare_block(item: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise invalid("each block must be an object", "blocks")
    frames = item.get("frames") or []
    if not isinstance(frames, list):
        raise invalid("must be a list", "frames")
    return {
        "title": validation.title(item.get("title")),
        "intent": validation.text(item.get("intent"), "intent", validation.TEXT_LIMIT, allow_empty=True),
        "duration_ms": validation.duration_ms(item["duration_ms"]) if item.get("duration_ms") is not None else validation.DEFAULT_DURATION_MS,
        "frames": [_prepare_frame(frame) for frame in frames],
    }


def _prepare_frame(item: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise invalid("each frame must be an object", "frames")
    return {
        "role": validation.role(item.get("role", "main")),
        "label": validation.text(item.get("label"), "label", validation.LABEL_LIMIT, allow_empty=True),
        "source": item.get("source"),
    }


def _insert_block(storyline_id: str, item: Dict[str, Any], position: int) -> str:
    now = repo.now_iso()
    block_id = repo.new_id()
    repo.insert(
        "storyline_blocks",
        {
            "id": block_id,
            "storyline_id": storyline_id,
            "position": position,
            "title": item["title"],
            "intent": item["intent"],
            "duration_ms": item["duration_ms"],
            "approved_at": None,
            "approved_by": None,
            "created_at": now,
            "updated_at": now,
        },
    )
    return block_id


def add_block(caller: Caller, storyline_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    board = _open(caller, storyline_id)
    item = _prepare_block(payload)
    ordered = [block["id"] for block in board.blocks]
    requested = payload.get("position")
    index = len(ordered) if requested is None else min(validation.position(requested), len(ordered))
    if index < len(ordered):
        _check_clips_after(board, ordered[:index] + ["__new__"] + ordered[index:])
    block_id = _insert_block(storyline_id, item, len(ordered))
    ordered.insert(index, block_id)
    current = {**board.block_by_id, block_id: {"position": len(ordered) - 1}}
    _renumber(storyline_id, ordered, current)
    for frame in item["frames"]:
        _insert_frame(caller, storyline_id, block_id, frame)
    fresh = _done(caller, board, "block.added", f"{caller.actor_label} added {_quote(item['title'])}", "block", block_id)
    return fresh.block_json(fresh.block_by_id[block_id])


def update_block(caller: Caller, block_id: str, changes: Dict[str, Any]) -> Dict[str, Any]:
    board, block = _block_board(caller, block_id)
    values: Dict[str, Any] = {}
    if "title" in changes:
        values["title"] = validation.title(changes["title"])
    if "intent" in changes:
        values["intent"] = validation.text(changes["intent"], "intent", validation.TEXT_LIMIT, allow_empty=True)
    if "duration_ms" in changes:
        values["duration_ms"] = validation.duration_ms(changes["duration_ms"])
    target = None
    if changes.get("position") is not None:
        ordered = [item["id"] for item in board.blocks if item["id"] != block_id]
        target = min(validation.position(changes["position"]), len(ordered))
        ordered.insert(target, block_id)
        _check_clips_after(board, ordered)
    if values:
        repo.update("storyline_blocks", block_id, {**values, "updated_at": repo.now_iso()})
    if target is not None:
        _renumber(board.storyline["id"], ordered, board.block_by_id)
    fresh = _done(
        caller, board, "block.updated", f"{caller.actor_label} edited {_quote(values.get('title', block['title']))}", "block", block_id
    )
    return fresh.block_json(fresh.block_by_id[block_id])


def _purge_subject(kind: str, subject_ids: List[str]) -> None:
    if not subject_ids:
        return
    marks = repo.in_marks(subject_ids)
    repo.execute(f"DELETE FROM storyline_revisions WHERE subject_kind = ? AND subject_id IN ({marks})", [kind, *subject_ids])
    repo.execute(f"DELETE FROM storyline_comments WHERE subject_kind = ? AND subject_id IN ({marks})", [kind, *subject_ids])


def remove_block(caller: Caller, block_id: str) -> None:
    board, block = _block_board(caller, block_id)
    frame_ids = [item["id"] for item in board.frames_by_block.get(block_id, [])]
    _purge_subject("frame", frame_ids)
    _purge_subject("block", [block_id])
    repo.execute("DELETE FROM storyline_frames WHERE block_id = ?", (block_id,))
    repo.execute("DELETE FROM storyline_blocks WHERE id = ?", (block_id,))
    clip = board.clip_by_block.get(block_id)
    if clip is not None:
        remaining = [item for item in clip["block_ids"] if item != block_id]
        if remaining:
            repo.update("storyline_clips", clip["id"], {"block_ids": remaining})
        else:
            _purge_subject("clip", [clip["id"]])
            repo.execute("DELETE FROM storyline_clips WHERE id = ?", (clip["id"],))
    ordered = [item["id"] for item in board.blocks if item["id"] != block_id]
    _renumber(board.storyline["id"], ordered, board.block_by_id)
    _done(caller, board, "block.removed", f"{caller.actor_label} removed {_quote(block['title'])}", "block", block_id)


def reorder_blocks(caller: Caller, storyline_id: str, block_ids: Any) -> Dict[str, Any]:
    board = _open(caller, storyline_id)
    existing = [item["id"] for item in board.blocks]
    if not isinstance(block_ids, list) or sorted(block_ids) != sorted(existing) or len(set(block_ids)) != len(block_ids):
        raise invalid("must list every block of the storyline exactly once", "block_ids")
    _check_clips_after(board, block_ids)
    _renumber(storyline_id, block_ids, board.block_by_id)
    fresh = _done(caller, board, "blocks.reordered", f"{caller.actor_label} reordered the blocks", "storyline", storyline_id)
    return fresh.storyline_json()


def approve_block(caller: Caller, block_id: str, approve: bool) -> Dict[str, Any]:
    if caller.is_agent:
        raise agent_not_allowed("approve blocks" if approve else "remove an approval")
    board, block = _block_board(caller, block_id)
    repo.update(
        "storyline_blocks",
        block_id,
        {
            "approved_at": repo.now_iso() if approve else None,
            "approved_by": caller.user_id if approve else None,
            "updated_at": repo.now_iso(),
        },
    )
    verb = "approved" if approve else "removed the approval of"
    fresh = _done(
        caller, board, "block.approved" if approve else "block.unapproved", f"{caller.actor_label} {verb} {_quote(block['title'])}", "block", block_id
    )
    return fresh.block_json(fresh.block_by_id[block_id])


def _insert_revision(
    caller: Caller,
    storyline_id: str,
    kind: str,
    subject_id: str,
    resolved: sources.ResolvedSource,
    message: Optional[str],
    addresses: List[str],
    candidate_group: Optional[str] = None,
) -> Dict[str, Any]:
    return repo.insert_revision(
        {
            "id": repo.new_id(),
            "storyline_id": storyline_id,
            "subject_kind": kind,
            "subject_id": subject_id,
            "output_id": resolved.output_id,
            "library_item_id": resolved.library_item_id,
            "generation_id": resolved.generation_id,
            "media_type": resolved.media_type,
            "width": resolved.width,
            "height": resolved.height,
            "duration_ms": resolved.duration_ms,
            "url": resolved.url,
            "thumbnail_url": resolved.thumbnail_url,
            "seed": resolved.seed,
            "state": resolved.state,
            "candidate_group": candidate_group,
            "candidate_state": "pending" if candidate_group else None,
            "message": message,
            "addresses": addresses,
            "created_by_kind": caller.actor_kind,
            "created_by_label": caller.actor_label,
            "created_at": repo.now_iso(),
        }
    )


def _insert_frame(caller: Caller, storyline_id: str, block_id: str, item: Dict[str, Any]) -> str:
    resolved = sources.resolve(caller.user, item["source"], "image")
    siblings = repo.rows("SELECT id FROM storyline_frames WHERE block_id = ?", (block_id,))
    if len(siblings) >= MAX_FRAMES_PER_BLOCK:
        raise conflict("too_many_frames", f"A block holds at most {MAX_FRAMES_PER_BLOCK} frames")
    frame_id = repo.new_id()
    repo.insert(
        "storyline_frames",
        {
            "id": frame_id,
            "storyline_id": storyline_id,
            "block_id": block_id,
            "position": len(siblings),
            "role": item["role"],
            "label": item["label"],
            "current_revision_id": None,
        },
    )
    revision = _insert_revision(caller, storyline_id, "frame", frame_id, resolved, None, [])
    repo.update("storyline_frames", frame_id, {"current_revision_id": revision["id"]})
    return frame_id


def add_frame(caller: Caller, block_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    board, block = _block_board(caller, block_id)
    item = _prepare_frame(payload)
    frame_id = _insert_frame(caller, board.storyline["id"], block_id, item)
    fresh = _done(
        caller, board, "frame.added", f"{caller.actor_label} added a frame to {_quote(block['title'])}", "frame", frame_id,
        agent_blocks=[block_id],
    )
    return fresh.frame_json(fresh.frame_by_id[frame_id])


def update_frame(caller: Caller, frame_id: str, changes: Dict[str, Any]) -> Dict[str, Any]:
    board, frame = _frame_board(caller, frame_id)
    values: Dict[str, Any] = {}
    if "role" in changes:
        values["role"] = validation.role(changes["role"])
    if "label" in changes:
        values["label"] = validation.text(changes["label"], "label", validation.LABEL_LIMIT, allow_empty=True)
    repo.update("storyline_frames", frame_id, values)
    if changes.get("position") is not None:
        siblings = [item["id"] for item in board.frames_by_block[frame["block_id"]] if item["id"] != frame_id]
        siblings.insert(min(validation.position(changes["position"]), len(siblings)), frame_id)
        for index, sibling in enumerate(siblings):
            repo.update("storyline_frames", sibling, {"position": index})
    block = board.block_by_id[frame["block_id"]]
    fresh = _done(
        caller, board, "frame.updated", f"{caller.actor_label} edited a frame of {_quote(block['title'])}", "frame", frame_id
    )
    return fresh.frame_json(fresh.frame_by_id[frame_id])


def remove_frame(caller: Caller, frame_id: str) -> None:
    board, frame = _frame_board(caller, frame_id)
    _purge_subject("frame", [frame_id])
    repo.execute("DELETE FROM storyline_frames WHERE id = ?", (frame_id,))
    siblings = [item["id"] for item in board.frames_by_block[frame["block_id"]] if item["id"] != frame_id]
    for index, sibling in enumerate(siblings):
        repo.update("storyline_frames", sibling, {"position": index})
    block = board.block_by_id[frame["block_id"]]
    _done(caller, board, "frame.removed", f"{caller.actor_label} removed a frame of {_quote(block['title'])}", "block", block["id"])


def _clean_message(value: Any) -> Optional[str]:
    cleaned = validation.text(value, "message", validation.MESSAGE_LIMIT, allow_empty=True)
    return cleaned or None


def _apply_addresses(board: model.Board, comment_ids: Any, allowed: set) -> List[str]:
    if comment_ids is None:
        return []
    if not isinstance(comment_ids, list) or not all(isinstance(item, str) for item in comment_ids):
        raise invalid("must be a list of comment ids", "addresses")
    accepted: List[str] = []
    for comment_id in dict.fromkeys(comment_ids):
        comment = board.comment_by_id.get(comment_id)
        if comment is None or comment["parent_id"] or (comment["subject_kind"], comment["subject_id"]) not in allowed:
            raise invalid(f"comment {comment_id} is not one of this subject's comments", "addresses")
        accepted.append(comment_id)
    return accepted


def _mark_addressed(board: model.Board, comment_ids: List[str], revision_id: str) -> None:
    for comment_id in comment_ids:
        if board.comment_by_id[comment_id]["status"] == "open":
            repo.update("storyline_comments", comment_id, {"status": "addressed", "addressed_revision_id": revision_id})


def _frame_scope(board: model.Board, frame: Dict[str, Any]) -> set:
    return {("frame", frame["id"]), ("block", frame["block_id"])}


def _dismiss_open_candidates(board: model.Board, frame_id: str, keep: str) -> None:
    for item in board.revisions_of("frame", frame_id):
        if item["id"] != keep and item["candidate_group"] and item["candidate_state"] == "pending":
            repo.update("storyline_revisions", item["id"], {"candidate_state": "dismissed"})


def add_frame_revision(caller: Caller, frame_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    board, frame = _frame_board(caller, frame_id)
    resolved = sources.resolve(caller.user, payload.get("source"), "image")
    message = _clean_message(payload.get("message"))
    addresses = _apply_addresses(board, payload.get("addresses"), _frame_scope(board, frame))
    revision = _insert_revision(caller, board.storyline["id"], "frame", frame_id, resolved, message, addresses)
    if resolved.state != "failed":
        repo.update("storyline_frames", frame_id, {"current_revision_id": revision["id"]})
        _dismiss_open_candidates(board, frame_id, revision["id"])
    _mark_addressed(board, addresses, revision["id"])
    block = board.block_by_id[frame["block_id"]]
    fresh = _done(
        caller, board, "frame.revised", f"{caller.actor_label} posted revision {revision['number']} of a frame in {_quote(block['title'])}",
        "frame", frame_id, agent_blocks=[block["id"]] if resolved.state == "ready" else None,
    )
    return fresh.revision_json(fresh.revision_by_id[revision["id"]])


def _owned_revision(board: model.Board, kind: str, subject_id: str, revision_id: Any) -> Dict[str, Any]:
    revision = board.revision_by_id.get(revision_id) if isinstance(revision_id, str) else None
    if revision is None or revision["subject_kind"] != kind or revision["subject_id"] != subject_id:
        raise not_found("Revision not found")
    return revision


def set_frame_current(caller: Caller, frame_id: str, revision_id: Any) -> Dict[str, Any]:
    board, frame = _frame_board(caller, frame_id)
    revision = _owned_revision(board, "frame", frame_id, revision_id)
    if revision["state"] != "ready" or revision["candidate_state"] in ("pending", "dismissed", "rejected"):
        raise conflict("revision_not_usable", "Only a finished revision that is not an open candidate can be made current")
    repo.update("storyline_frames", frame_id, {"current_revision_id": revision["id"]})
    _dismiss_open_candidates(board, frame_id, revision["id"])
    block = board.block_by_id[frame["block_id"]]
    fresh = _done(
        caller, board, "frame.switched", f"{caller.actor_label} switched a frame of {_quote(block['title'])} to revision {revision['number']}",
        "frame", frame_id,
    )
    return fresh.frame_json(fresh.frame_by_id[frame_id])


def add_candidates(caller: Caller, frame_id: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    board, frame = _frame_board(caller, frame_id)
    items = payload.get("sources")
    if not isinstance(items, list) or not MIN_CANDIDATES <= len(items) <= MAX_CANDIDATES:
        raise invalid(f"needs {MIN_CANDIDATES} to {MAX_CANDIDATES} sources", "sources")
    resolved = [sources.resolve(caller.user, item, "image") for item in items]
    message = _clean_message(payload.get("message"))
    group = repo.new_id()
    created = [
        _insert_revision(caller, board.storyline["id"], "frame", frame_id, item, message, [], candidate_group=group)
        for item in resolved
    ]
    block = board.block_by_id[frame["block_id"]]
    fresh = _done(
        caller, board, "frame.candidates", f"{caller.actor_label} offered {len(created)} candidates for a frame of {_quote(block['title'])}",
        "frame", frame_id, agent_blocks=[block["id"]],
    )
    return [fresh.revision_json(fresh.revision_by_id[item["id"]]) for item in created]


def pick_candidate(caller: Caller, frame_id: str, revision_id: Any) -> Dict[str, Any]:
    if caller.is_agent:
        raise agent_not_allowed("pick a candidate")
    board, frame = _frame_board(caller, frame_id)
    revision = _owned_revision(board, "frame", frame_id, revision_id)
    if not revision["candidate_group"] or revision["candidate_state"] != "pending":
        raise conflict("not_a_candidate", "This revision is not an open candidate")
    if revision["state"] != "ready":
        raise conflict("revision_not_ready", "This candidate is not finished yet")
    repo.update("storyline_revisions", revision["id"], {"candidate_state": "picked"})
    _dismiss_open_candidates(board, frame_id, revision["id"])
    repo.update("storyline_frames", frame_id, {"current_revision_id": revision["id"]})
    block = board.block_by_id[frame["block_id"]]
    fresh = _done(
        caller, board, "frame.picked", f"{caller.actor_label} picked a candidate for a frame of {_quote(block['title'])}", "frame", frame_id
    )
    return fresh.frame_json(fresh.frame_by_id[frame_id])


def reject_candidates(caller: Caller, frame_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if caller.is_agent:
        raise agent_not_allowed("reject candidates")
    board, frame = _frame_board(caller, frame_id)
    group = payload.get("candidate_group")
    if group is not None and not isinstance(group, str):
        raise invalid("must be a string", "candidate_group")
    reason = validation.text(payload.get("reason"), "reason", validation.TEXT_LIMIT, allow_empty=True)
    targets = [
        item
        for item in board.revisions_of("frame", frame_id)
        if item["candidate_group"] and item["candidate_state"] == "pending" and (group is None or item["candidate_group"] == group)
    ]
    if not targets:
        raise conflict("not_a_candidate", "There are no open candidates to reject")
    for item in targets:
        repo.update("storyline_revisions", item["id"], {"candidate_state": "rejected", "rejected_reason": reason or None})
    if reason:
        repo.insert(
            "storyline_comments",
            {
                "id": repo.new_id(),
                "storyline_id": board.storyline["id"],
                "subject_kind": "frame",
                "subject_id": frame_id,
                "revision_id": max(targets, key=lambda item: item["number"])["id"],
                "parent_id": None,
                "pin": None,
                "time_start_ms": None,
                "time_end_ms": None,
                "text": reason,
                "status": "open",
                "addressed_revision_id": None,
                "author_kind": caller.actor_kind,
                "author_label": caller.actor_label,
                "author_user_id": caller.user_id,
                "created_at": repo.now_iso(),
                "resolved_at": None,
                "resolved_by": None,
            },
        )
    block = board.block_by_id[frame["block_id"]]
    count = len(targets)
    fresh = _done(
        caller, board, "frame.rejected",
        f"{caller.actor_label} rejected {count} {'candidate' if count == 1 else 'candidates'} for {_quote(block['title'])}",
        "frame", frame_id,
    )
    return fresh.frame_json(fresh.frame_by_id[frame_id])


def _clip_blocks(board: model.Board, block_ids: Any, ignore_clip: Optional[str] = None) -> List[str]:
    if not isinstance(block_ids, list) or not block_ids or not all(isinstance(item, str) for item in block_ids):
        raise invalid("must be a non-empty list of block ids", "block_ids")
    if len(set(block_ids)) != len(block_ids):
        raise invalid("must not repeat a block", "block_ids")
    unknown = [item for item in block_ids if item not in board.block_by_id]
    if unknown:
        raise invalid("contains a block that is not in this storyline", "block_ids")
    ordered = sorted(block_ids, key=lambda item: board.block_by_id[item]["position"])
    if not _contiguous([board.block_by_id[item]["position"] for item in ordered]):
        raise conflict("clip_not_contiguous", "A clip must cover blocks that follow each other")
    for item in ordered:
        other = board.clip_by_block.get(item)
        if other is not None and other["id"] != ignore_clip:
            raise conflict("clip_overlap", f"{_quote(board.block_by_id[item]['title'])} is already in another clip")
    return ordered


def create_clip(caller: Caller, storyline_id: str, payload: Dict[str, Any], approved_only: bool = False) -> Dict[str, Any]:
    board = _open(caller, storyline_id)
    ordered = _clip_blocks(board, payload.get("block_ids"))
    if approved_only:
        waiting = [board.block_by_id[item]["title"] for item in ordered if not board.block_by_id[item]["approved_at"]]
        if waiting:
            raise conflict("blocks_not_approved", "Only approved blocks can be grouped; waiting for approval: " + ", ".join(_quote(item) for item in waiting))
    clip_title = validation.text(payload.get("title"), "title", validation.TITLE_LIMIT, allow_empty=True)
    clip_id = repo.new_id()
    repo.insert(
        "storyline_clips",
        {
            "id": clip_id,
            "storyline_id": storyline_id,
            "title": clip_title,
            "block_ids": ordered,
            "current_revision_id": None,
            "approved_at": None,
            "approved_by": None,
            "created_at": repo.now_iso(),
        },
    )
    fresh = _done(caller, board, "clip.created", f"{caller.actor_label} grouped {len(ordered)} {'block' if len(ordered) == 1 else 'blocks'} into a clip", "clip", clip_id, agent_blocks=ordered)
    return fresh.clip_json(fresh.clip_by_id[clip_id])


def update_clip(caller: Caller, clip_id: str, changes: Dict[str, Any]) -> Dict[str, Any]:
    board, clip = _clip_board(caller, clip_id)
    values: Dict[str, Any] = {}
    if "title" in changes:
        values["title"] = validation.text(changes["title"], "title", validation.TITLE_LIMIT, allow_empty=True)
    if "block_ids" in changes:
        values["block_ids"] = _clip_blocks(board, changes["block_ids"], ignore_clip=clip_id)
    repo.update("storyline_clips", clip_id, values)
    fresh = _done(caller, board, "clip.updated", f"{caller.actor_label} edited a clip", "clip", clip_id)
    return fresh.clip_json(fresh.clip_by_id[clip_id])


def remove_clip(caller: Caller, clip_id: str) -> None:
    board, clip = _clip_board(caller, clip_id)
    _purge_subject("clip", [clip_id])
    repo.execute("DELETE FROM storyline_clips WHERE id = ?", (clip_id,))
    _done(caller, board, "clip.removed", f"{caller.actor_label} removed {_quote(board.clip_title(clip))}", "storyline", board.storyline["id"])


def add_clip_revision(caller: Caller, clip_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    board, clip = _clip_board(caller, clip_id)
    resolved = sources.resolve(caller.user, payload.get("source"), "video")
    message = _clean_message(payload.get("message"))
    addresses = _apply_addresses(board, payload.get("addresses"), {("clip", clip_id)})
    revision = _insert_revision(caller, board.storyline["id"], "clip", clip_id, resolved, message, addresses)
    if resolved.state != "failed":
        repo.update("storyline_clips", clip_id, {"current_revision_id": revision["id"]})
    _mark_addressed(board, addresses, revision["id"])
    fresh = _done(
        caller, board, "clip.revised", f"{caller.actor_label} posted revision {revision['number']} of {_quote(board.clip_title(clip))}",
        "clip", clip_id, agent_blocks=clip["block_ids"] if resolved.state == "ready" else None,
    )
    return fresh.revision_json(fresh.revision_by_id[revision["id"]])


def set_clip_current(caller: Caller, clip_id: str, revision_id: Any) -> Dict[str, Any]:
    board, clip = _clip_board(caller, clip_id)
    revision = _owned_revision(board, "clip", clip_id, revision_id)
    if revision["state"] != "ready":
        raise conflict("revision_not_usable", "Only a finished revision can be made current")
    repo.update("storyline_clips", clip_id, {"current_revision_id": revision["id"]})
    fresh = _done(
        caller, board, "clip.switched", f"{caller.actor_label} switched {_quote(board.clip_title(clip))} to revision {revision['number']}", "clip", clip_id
    )
    return fresh.clip_json(fresh.clip_by_id[clip_id])


def approve_clip(caller: Caller, clip_id: str, approve: bool) -> Dict[str, Any]:
    if caller.is_agent:
        raise agent_not_allowed("approve clips" if approve else "remove an approval")
    board, clip = _clip_board(caller, clip_id)
    current = board.clip_revision(clip)
    if approve and (current is None or current["state"] != "ready"):
        raise conflict("no_ready_revision", "There is no finished take to approve yet")
    repo.update(
        "storyline_clips", clip_id,
        {"approved_at": repo.now_iso() if approve else None, "approved_by": caller.user_id if approve else None},
    )
    verb = "approved" if approve else "removed the approval of"
    fresh = _done(
        caller, board, "clip.approved" if approve else "clip.unapproved", f"{caller.actor_label} {verb} {_quote(board.clip_title(clip))}", "clip", clip_id
    )
    return fresh.clip_json(fresh.clip_by_id[clip_id])


def _subject_context(board: model.Board, kind: str, subject_id: str) -> Dict[str, Any]:
    if kind == "block":
        found = board.block_by_id.get(subject_id)
        label = found["title"] if found else None
    elif kind == "frame":
        found = board.frame_by_id.get(subject_id)
        label = board.block_by_id[found["block_id"]]["title"] if found else None
    else:
        found = board.clip_by_id.get(subject_id)
        label = board.clip_title(found) if found else None
    if found is None:
        raise not_found(f"{kind.capitalize()} not found")
    return {"row": found, "label": label}


def add_comment(caller: Caller, storyline_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    board = _open(caller, storyline_id)
    body = validation.text(payload.get("text"), "text", validation.TEXT_LIMIT)
    parent_id = payload.get("parent_id")
    kind, subject_id = payload.get("subject_kind"), payload.get("subject_id")
    if parent_id is not None:
        parent = board.comment_by_id.get(parent_id) if isinstance(parent_id, str) else None
        if parent is None or parent["parent_id"]:
            raise invalid("must be a comment of this storyline that is not itself a reply", "parent_id")
        if kind not in (None, parent["subject_kind"]) or subject_id not in (None, parent["subject_id"]):
            raise invalid("a reply stays on the subject of its comment", "subject_id")
        kind, subject_id = parent["subject_kind"], parent["subject_id"]
    if kind not in validation.SUBJECT_KINDS:
        raise invalid(f"must be one of {', '.join(validation.SUBJECT_KINDS)}", "subject_kind")
    if not isinstance(subject_id, str):
        raise invalid("must be an id", "subject_id")
    context = _subject_context(board, kind, subject_id)
    replying = parent_id is not None
    pin = validation.pin(None if replying else payload.get("pin"))
    start, end = validation.time_range(
        None if replying else payload.get("time_start_ms"), None if replying else payload.get("time_end_ms")
    )
    if pin is not None and kind == "block":
        raise invalid("a block has no picture to pin on", "pin")
    if start is not None and kind != "clip":
        raise invalid("only a clip takes a time range", "time_start_ms")
    revision_id = payload.get("revision_id")
    if replying:
        revision_id = None
    elif revision_id is not None:
        _owned_revision(board, kind, subject_id, revision_id)
    elif kind in ("frame", "clip"):
        revision_id = context["row"]["current_revision_id"]
    comment_id = repo.new_id()
    repo.insert(
        "storyline_comments",
        {
            "id": comment_id,
            "storyline_id": storyline_id,
            "subject_kind": kind,
            "subject_id": subject_id,
            "revision_id": revision_id,
            "parent_id": parent_id,
            "pin": pin,
            "time_start_ms": start,
            "time_end_ms": end,
            "text": body,
            "status": "open",
            "addressed_revision_id": None,
            "author_kind": caller.actor_kind,
            "author_label": caller.actor_label,
            "author_user_id": caller.user_id,
            "created_at": repo.now_iso(),
            "resolved_at": None,
            "resolved_by": None,
        },
    )
    verb = "replied on" if parent_id else "commented on"
    fresh = _done(caller, board, "comment.added", f"{caller.actor_label} {verb} {_quote(context['label'])}", kind, subject_id)
    return fresh.comment_json(fresh.comment_by_id[comment_id])


def _own_comment(caller: Caller, comment: Dict[str, Any]) -> None:
    if comment["author_kind"] != caller.actor_kind or comment["author_user_id"] != caller.user_id:
        raise forbidden("Only the author can change this comment")


def edit_comment(caller: Caller, comment_id: str, text: Any) -> Dict[str, Any]:
    board, comment = comment_board(caller, comment_id)
    _own_comment(caller, comment)
    repo.update("storyline_comments", comment_id, {"text": validation.text(text, "text", validation.TEXT_LIMIT)})
    fresh = _done(caller, board, "comment.edited", f"{caller.actor_label} edited a comment", comment["subject_kind"], comment["subject_id"])
    return fresh.comment_json(fresh.comment_by_id[comment_id])


def delete_comment(caller: Caller, comment_id: str) -> None:
    board, comment = comment_board(caller, comment_id)
    _own_comment(caller, comment)
    repo.execute("DELETE FROM storyline_comments WHERE id = ? OR parent_id = ?", (comment_id, comment_id))
    _done(caller, board, "comment.deleted", f"{caller.actor_label} deleted a comment", comment["subject_kind"], comment["subject_id"])


def resolve_comment(caller: Caller, comment_id: str, resolve: bool) -> Dict[str, Any]:
    if caller.is_agent:
        raise agent_not_allowed("resolve comments" if resolve else "reopen comments")
    board, comment = comment_board(caller, comment_id)
    if comment["parent_id"]:
        raise conflict("not_top_level", "Only the first comment of a thread is resolved")
    if resolve:
        values = {"status": "resolved", "resolved_at": repo.now_iso(), "resolved_by": caller.user_id}
    else:
        values = {"status": "open", "resolved_at": None, "resolved_by": None, "addressed_revision_id": None}
    repo.update("storyline_comments", comment_id, values)
    verb = "resolved" if resolve else "reopened"
    fresh = _done(
        caller, board, f"comment.{verb}", f"{caller.actor_label} {verb} a comment", comment["subject_kind"], comment["subject_id"]
    )
    return fresh.comment_json(fresh.comment_by_id[comment_id])


def activity(caller: Caller, storyline_id: str, limit: Any = None, before: Optional[str] = None) -> Dict[str, Any]:
    _open(caller, storyline_id, write=False)
    count = ACTIVITY_LIMIT if limit is None else max(1, min(int(limit), ACTIVITY_LIMIT))
    params: List[Any] = [storyline_id]
    clause = ""
    if before:
        anchor = repo.row("SELECT rowid AS position FROM storyline_activity WHERE id = ? AND storyline_id = ?", (before, storyline_id))
        if anchor is None:
            raise not_found("Activity not found")
        clause = " AND rowid < ?"
        params.append(anchor["position"])
    found = repo.rows(
        f"SELECT * FROM storyline_activity WHERE storyline_id = ?{clause} ORDER BY rowid DESC LIMIT ?", [*params, count]
    )
    return {
        "items": [
            {
                "id": item["id"],
                "actor": model.actor_json(item["actor_kind"], item["actor_label"]),
                "verb": item["verb"],
                "summary": item["summary"],
                "subject_kind": item["subject_kind"],
                "subject_id": item["subject_id"],
                "created_at": item["created_at"],
            }
            for item in found
        ]
    }


def crop_url(comment_id: str) -> str:
    return f"/api/plugins/storyline/comments/{comment_id}/crop"


def feedback(caller: Caller, storyline_id: str) -> Dict[str, Any]:
    board = _open(caller, storyline_id, write=False)
    block_order = {item["id"]: item["position"] for item in board.blocks}

    def sort_key(comment: Dict[str, Any]) -> tuple:
        kind, scope_id = board.scope(comment)
        return (kind == "clip", block_order.get(scope_id, 0), board.numbers.get(comment["id"], 0))

    items = []
    for comment in sorted((item for item in board.top_level if item["status"] == "open"), key=sort_key):
        kind, scope_id = board.scope(comment)
        block = board.block_by_id.get(scope_id) if kind == "block" else None
        frame = board.frame_by_id.get(comment["subject_id"]) if comment["subject_kind"] == "frame" else None
        revision = board.revision_by_id.get(comment["revision_id"]) if comment["revision_id"] else None
        croppable = comment["pin"] is not None and revision is not None and revision["media_type"] == "image" and revision["state"] == "ready"
        items.append(
            {
                "comment": board.comment_json(comment),
                "block_id": block["id"] if block else None,
                "block_title": block["title"] if block else None,
                "block_intent": block["intent"] if block else None,
                "frame_label": board.frame_label(frame) if frame else None,
                "crop_url": crop_url(comment["id"]) if croppable else None,
            }
        )
    pending = []
    for block in board.blocks:
        for frame in board.frames_by_block.get(block["id"], []):
            count = len(board.pending_candidates(frame["id"]))
            if count:
                pending.append({"frame_id": frame["id"], "block_title": block["title"], "count": count})
    rejected = []
    for block in board.blocks:
        for frame in board.frames_by_block.get(block["id"], []):
            revisions = board.revisions_of("frame", frame["id"])
            newest_agent = max((item["number"] for item in revisions if item["created_by_kind"] == "agent" and item["candidate_state"] != "rejected"), default=0)
            groups: Dict[str, List[Dict[str, Any]]] = {}
            for item in revisions:
                if item["candidate_state"] == "rejected":
                    groups.setdefault(item["candidate_group"], []).append(item)
            for members in groups.values():
                if max(item["number"] for item in members) < newest_agent:
                    continue
                rejected.append(
                    {
                        "frame_id": frame["id"],
                        "block_title": block["title"],
                        "count": len(members),
                        "reason": next((item["rejected_reason"] for item in members if item["rejected_reason"]), None),
                    }
                )
    return {"storyline_id": storyline_id, "items": items, "pending_candidates": pending, "rejected_candidates": rejected}


def _fix_current(table: str, subject_id: str, revision: Dict[str, Any], board: model.Board) -> None:
    holder = board.frame_by_id.get(subject_id) if table == "storyline_frames" else board.clip_by_id.get(subject_id)
    if holder is None or holder["current_revision_id"] != revision["id"]:
        return
    usable = [
        item
        for item in board.revisions_of(revision["subject_kind"], subject_id)
        if item["id"] != revision["id"] and item["state"] == "ready" and item["candidate_state"] not in ("pending", "dismissed", "rejected")
    ]
    fallback = max(usable, key=lambda item: item["number"])["id"] if usable else None
    repo.update(table, subject_id, {"current_revision_id": fallback})


def complete_pending(generation_id: str, status: str) -> int:
    pending = repo.rows("SELECT * FROM storyline_revisions WHERE generation_id = ? AND state = 'pending'", (generation_id,))
    settled = 0
    for revision in pending:
        storyline = repo.get("storylines", revision["storyline_id"])
        owner = core_bridge.get_user(storyline["owner_user_id"]) if storyline else None
        if storyline is None or owner is None:
            continue
        board = _fresh(storyline["id"])
        actor = caller_for_agent(owner, revision["created_by_label"]) if revision["created_by_kind"] == "agent" else caller_from_user(owner)
        values: Dict[str, Any] = {"state": "failed"}
        if status == "completed":
            try:
                resolved = sources.resolve(owner, {"generation_id": generation_id}, revision["media_type"])
            except Exception:
                resolved = None
            if resolved is not None and resolved.state == "ready":
                values = {
                    "state": "ready",
                    "output_id": resolved.output_id,
                    "width": resolved.width,
                    "height": resolved.height,
                    "duration_ms": resolved.duration_ms,
                    "url": resolved.url,
                    "thumbnail_url": resolved.thumbnail_url,
                    "seed": resolved.seed,
                }
        repo.update("storyline_revisions", revision["id"], values)
        if values["state"] == "failed":
            table = "storyline_frames" if revision["subject_kind"] == "frame" else "storyline_clips"
            _fix_current(table, revision["subject_id"], revision, board)
        ready = values["state"] == "ready"
        subject = "frame" if revision["subject_kind"] == "frame" else "clip"
        blocks: Optional[List[str]] = None
        if ready and revision["candidate_state"] not in ("dismissed", "rejected"):
            if subject == "frame":
                frame = board.frame_by_id.get(revision["subject_id"])
                blocks = [frame["block_id"]] if frame else []
            else:
                clip = board.clip_by_id.get(revision["subject_id"])
                blocks = list(clip["block_ids"]) if clip else []
        _done(
            actor, board, "revision.ready" if ready else "revision.failed",
            f"Revision {revision['number']} of a {subject} {'finished' if ready else 'failed'}",
            revision["subject_kind"], revision["subject_id"], agent_blocks=blocks,
        )
        settled += 1
    return settled

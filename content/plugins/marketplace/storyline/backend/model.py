from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import repo, validation

BLOCK_STATUSES = ("draft", "changes_requested", "approved", "in_clip", "clip_ready")


@dataclass
class Snapshot:
    storyline: Dict[str, Any]
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    frames: List[Dict[str, Any]] = field(default_factory=list)
    revisions: List[Dict[str, Any]] = field(default_factory=list)
    clips: List[Dict[str, Any]] = field(default_factory=list)
    comments: List[Dict[str, Any]] = field(default_factory=list)


def load(storyline_id: str) -> Optional[Snapshot]:
    storyline = repo.get("storylines", storyline_id)
    if storyline is None:
        return None
    return Snapshot(
        storyline=storyline,
        blocks=repo.rows("SELECT * FROM storyline_blocks WHERE storyline_id = ? ORDER BY position, id", (storyline_id,)),
        frames=repo.rows("SELECT * FROM storyline_frames WHERE storyline_id = ? ORDER BY position, id", (storyline_id,)),
        revisions=repo.rows(
            "SELECT * FROM storyline_revisions WHERE storyline_id = ? ORDER BY number, created_at, id", (storyline_id,)
        ),
        clips=repo.rows("SELECT * FROM storyline_clips WHERE storyline_id = ? ORDER BY created_at, id", (storyline_id,)),
        comments=repo.rows(
            "SELECT * FROM storyline_comments WHERE storyline_id = ? ORDER BY created_at, id", (storyline_id,)
        ),
    )


def actor_json(kind: str, label: str) -> Dict[str, str]:
    return {"kind": kind, "label": label}


class Board:
    def __init__(self, snapshot: Snapshot) -> None:
        self.snapshot = snapshot
        self.storyline = snapshot.storyline
        self.blocks = sorted(snapshot.blocks, key=lambda item: item["position"])
        self.block_by_id = {item["id"]: item for item in self.blocks}
        self.frames_by_block: Dict[str, List[Dict[str, Any]]] = {}
        for frame in sorted(snapshot.frames, key=lambda item: item["position"]):
            self.frames_by_block.setdefault(frame["block_id"], []).append(frame)
        self.frame_by_id = {item["id"]: item for item in snapshot.frames}
        self.revisions_by_subject: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for revision in snapshot.revisions:
            self.revisions_by_subject.setdefault((revision["subject_kind"], revision["subject_id"]), []).append(revision)
        self.revision_by_id = {item["id"]: item for item in snapshot.revisions}
        position = {item["id"]: item["position"] for item in self.blocks}
        self.clips = sorted(
            snapshot.clips,
            key=lambda item: min((position.get(block_id, 1 << 30) for block_id in item["block_ids"]), default=1 << 30),
        )
        self.clip_by_id = {item["id"]: item for item in self.clips}
        self.clip_by_block: Dict[str, Dict[str, Any]] = {}
        for clip in self.clips:
            for block_id in clip["block_ids"]:
                self.clip_by_block[block_id] = clip
        self.comment_by_id = {item["id"]: item for item in snapshot.comments}
        self.top_level = [item for item in snapshot.comments if not item["parent_id"]]
        self.replies: Dict[str, List[Dict[str, Any]]] = {}
        for item in snapshot.comments:
            if item["parent_id"]:
                self.replies.setdefault(item["parent_id"], []).append(item)
        self.numbers = self._number()

    def scope(self, comment: Dict[str, Any]) -> Tuple[str, Optional[str]]:
        kind = comment["subject_kind"]
        if kind == "clip":
            return "clip", comment["subject_id"]
        if kind == "frame":
            frame = self.frame_by_id.get(comment["subject_id"])
            return "block", frame["block_id"] if frame else None
        return "block", comment["subject_id"]

    def _number(self) -> Dict[str, int]:
        counters: Dict[Tuple[str, Optional[str]], int] = {}
        numbers: Dict[str, int] = {}
        for item in self.top_level:
            key = self.scope(item)
            counters[key] = counters.get(key, 0) + 1
            numbers[item["id"]] = counters[key]
        return numbers

    def revisions_of(self, kind: str, subject_id: str) -> List[Dict[str, Any]]:
        return self.revisions_by_subject.get((kind, subject_id), [])

    def block_comments(self, block_id: str) -> List[Dict[str, Any]]:
        frame_ids = {item["id"] for item in self.frames_by_block.get(block_id, [])}
        return [
            item
            for item in self.top_level
            if (item["subject_kind"] == "block" and item["subject_id"] == block_id)
            or (item["subject_kind"] == "frame" and item["subject_id"] in frame_ids)
        ]

    def clip_comments(self, clip_id: str) -> List[Dict[str, Any]]:
        return [item for item in self.top_level if item["subject_kind"] == "clip" and item["subject_id"] == clip_id]

    @staticmethod
    def count(comments: List[Dict[str, Any]], status: str) -> int:
        return sum(1 for item in comments if item["status"] == status)

    def clip_revision(self, clip: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self.revision_by_id.get(clip["current_revision_id"]) if clip["current_revision_id"] else None

    def block_status(self, block: Dict[str, Any]) -> str:
        comments = self.block_comments(block["id"])
        clip = self.clip_by_block.get(block["id"])
        if block["approved_at"]:
            if clip is None:
                return "approved"
            current = self.clip_revision(clip)
            live = [item for item in self.clip_comments(clip["id"]) if item["status"] in ("open", "addressed")]
            if current is not None and current["state"] == "ready" and (clip["approved_at"] or not live):
                return "clip_ready"
            return "in_clip"
        if any(item["status"] in ("open", "addressed") for item in comments):
            return "changes_requested"
        return "draft"

    def clip_status(self, clip: Dict[str, Any]) -> str:
        revisions = self.revisions_of("clip", clip["id"])
        if not revisions:
            return "queued"
        current = self.clip_revision(clip)
        latest = max(revisions, key=lambda item: item["number"])
        if (current is not None and current["state"] == "pending") or latest["state"] == "pending":
            return "generating"
        if current is None:
            return "queued"
        if clip["approved_at"]:
            return "approved"
        if any(item["status"] in ("open", "addressed") for item in self.clip_comments(clip["id"])):
            return "changes_requested"
        return "done"

    def clip_title(self, clip: Dict[str, Any]) -> str:
        if clip["title"]:
            return clip["title"]
        return f"Clip {self.clips.index(clip) + 1}"

    def clip_duration(self, clip: Dict[str, Any]) -> int:
        return sum(self.block_by_id[block_id]["duration_ms"] for block_id in clip["block_ids"] if block_id in self.block_by_id)

    def frame_label(self, frame: Dict[str, Any]) -> str:
        if frame["label"]:
            return frame["label"]
        siblings = self.frames_by_block.get(frame["block_id"], [])
        return validation.letter(siblings.index(frame))

    def pending_candidates(self, frame_id: str) -> List[Dict[str, Any]]:
        return [
            item
            for item in self.revisions_of("frame", frame_id)
            if item["candidate_group"] and item["candidate_state"] == "pending"
        ]

    def waiting(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for block in self.blocks:
            addressed = self.count(self.block_comments(block["id"]), "addressed")
            if addressed:
                items.append(
                    _waiting(
                        "comments", addressed, block_id=block["id"],
                        summary=f"{addressed} {'comment' if addressed == 1 else 'comments'} addressed on “{block['title']}”",
                    )
                )
            for frame in self.frames_by_block.get(block["id"], []):
                pending = len(self.pending_candidates(frame["id"]))
                if pending:
                    items.append(
                        _waiting(
                            "candidates", pending, block_id=block["id"], frame_id=frame["id"],
                            summary=f"{pending} {'candidate' if pending == 1 else 'candidates'} to pick for frame {self.frame_label(frame)} of “{block['title']}”",
                        )
                    )
        for clip in self.clips:
            addressed = self.count(self.clip_comments(clip["id"]), "addressed")
            if addressed:
                items.append(
                    _waiting(
                        "comments", addressed, clip_id=clip["id"],
                        summary=f"{addressed} {'comment' if addressed == 1 else 'comments'} addressed on “{self.clip_title(clip)}”",
                    )
                )
            if self.clip_status(clip) == "done":
                items.append(_waiting("clip_review", 1, clip_id=clip["id"], summary=f"“{self.clip_title(clip)}” is ready for review"))
        return items

    def revision_json(self, revision: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": revision["id"],
            "number": revision["number"],
            "state": revision["state"],
            "media_type": revision["media_type"],
            "output_id": revision["output_id"],
            "library_item_id": revision["library_item_id"],
            "generation_id": revision["generation_id"],
            "url": revision["url"],
            "thumbnail_url": revision["thumbnail_url"],
            "width": revision["width"],
            "height": revision["height"],
            "duration_ms": revision["duration_ms"],
            "seed": revision["seed"],
            "candidate_group": revision["candidate_group"],
            "candidate_state": revision["candidate_state"],
            "message": revision["message"],
            "addresses": list(revision["addresses"] or []),
            "created_by": actor_json(revision["created_by_kind"], revision["created_by_label"]),
            "created_at": revision["created_at"],
        }

    def frame_json(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        own = [item for item in self.top_level if item["subject_kind"] == "frame" and item["subject_id"] == frame["id"]]
        return {
            "id": frame["id"],
            "position": frame["position"],
            "role": frame["role"],
            "label": self.frame_label(frame),
            "current_revision_id": frame["current_revision_id"],
            "revisions": [self.revision_json(item) for item in self.revisions_of("frame", frame["id"])],
            "open_comments": self.count(own, "open"),
        }

    def block_json(self, block: Dict[str, Any]) -> Dict[str, Any]:
        comments = self.block_comments(block["id"])
        clip = self.clip_by_block.get(block["id"])
        return {
            "id": block["id"],
            "position": block["position"],
            "title": block["title"],
            "intent": block["intent"],
            "duration_ms": block["duration_ms"],
            "status": self.block_status(block),
            "approved_at": block["approved_at"],
            "frames": [self.frame_json(item) for item in self.frames_by_block.get(block["id"], [])],
            "open_comments": self.count(comments, "open"),
            "addressed_comments": self.count(comments, "addressed"),
            "clip_id": clip["id"] if clip else None,
        }

    def clip_json(self, clip: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": clip["id"],
            "title": self.clip_title(clip),
            "block_ids": list(clip["block_ids"]),
            "status": self.clip_status(clip),
            "current_revision_id": clip["current_revision_id"],
            "revisions": [self.revision_json(item) for item in self.revisions_of("clip", clip["id"])],
            "duration_ms": self.clip_duration(clip),
            "approved_at": clip["approved_at"],
            "open_comments": self.count(self.clip_comments(clip["id"]), "open"),
        }

    def comment_json(self, comment: Dict[str, Any]) -> Dict[str, Any]:
        revision = self.revision_by_id.get(comment["revision_id"]) if comment["revision_id"] else None
        addressed = self.revision_by_id.get(comment["addressed_revision_id"]) if comment["addressed_revision_id"] else None
        return {
            "id": comment["id"],
            "subject_kind": comment["subject_kind"],
            "subject_id": comment["subject_id"],
            "revision_id": comment["revision_id"],
            "revision_number": revision["number"] if revision else None,
            "parent_id": comment["parent_id"],
            "pin": comment["pin"],
            "time_start_ms": comment["time_start_ms"],
            "time_end_ms": comment["time_end_ms"],
            "text": comment["text"],
            "status": comment["status"],
            "addressed_revision_id": comment["addressed_revision_id"],
            "addressed_revision_number": addressed["number"] if addressed else None,
            "author": actor_json(comment["author_kind"], comment["author_label"]),
            "created_at": comment["created_at"],
            "resolved_at": comment["resolved_at"],
            "replies": [self.comment_json(item) for item in self.replies.get(comment["id"], [])],
            "number": self.numbers.get(comment["id"], 0),
        }

    def status_counts(self) -> Dict[str, int]:
        counts = {key: 0 for key in BLOCK_STATUSES}
        for block in self.blocks:
            counts[self.block_status(block)] += 1
        return counts

    def cover(self) -> Optional[str]:
        for block in self.blocks:
            for frame in self.frames_by_block.get(block["id"], []):
                current = self.revision_by_id.get(frame["current_revision_id"]) if frame["current_revision_id"] else None
                if current is not None and current["thumbnail_url"]:
                    return current["thumbnail_url"]
        return None

    def cover_thumbnails(self) -> List[str]:
        found: List[str] = []
        for block in self.blocks:
            for frame in self.frames_by_block.get(block["id"], []):
                current = self.revision_by_id.get(frame["current_revision_id"]) if frame["current_revision_id"] else None
                if current is not None and current["thumbnail_url"]:
                    found.append(current["thumbnail_url"])
        return found[:6]

    def working(self) -> bool:
        return any(item["state"] == "pending" for item in self.snapshot.revisions)

    def summary_json(self) -> Dict[str, Any]:
        storyline = self.storyline
        return {
            "id": storyline["id"],
            "title": storyline["title"],
            "aspect": storyline["aspect"],
            "block_count": len(self.blocks),
            "clip_count": len(self.clips),
            "duration_ms": sum(item["duration_ms"] for item in self.blocks),
            "status_counts": self.status_counts(),
            "waiting_count": len(self.waiting()),
            "cover_thumbnail_url": self.cover(),
            "cover_thumbnails": self.cover_thumbnails(),
            "working": self.working(),
            "created_by": actor_json(storyline["created_by_kind"], storyline["created_by_label"]),
            "updated_at": storyline["updated_at"],
        }

    def storyline_json(self) -> Dict[str, Any]:
        return {
            **self.summary_json(),
            "brief": self.storyline["brief"],
            "width": self.storyline["width"],
            "height": self.storyline["height"],
            "blocks": [self.block_json(item) for item in self.blocks],
            "clips": [self.clip_json(item) for item in self.clips],
            "comments": [self.comment_json(item) for item in self.top_level],
            "waiting": self.waiting(),
        }


def _waiting(kind: str, count: int, summary: str, block_id: Optional[str] = None, clip_id: Optional[str] = None, frame_id: Optional[str] = None) -> Dict[str, Any]:
    return {"kind": kind, "block_id": block_id, "clip_id": clip_id, "frame_id": frame_id, "count": count, "summary": summary}

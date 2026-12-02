from typing import Any, Dict, List, Optional

from backend import service
from backend.errors import StorylineError


def make(caller, title: str = "The last potion", blocks: int = 3, frames: bool = True) -> Dict[str, Any]:
    items = []
    for index in range(blocks):
        item: Dict[str, Any] = {"title": f"Scene {index + 1}", "intent": f"Intent {index + 1}", "duration_ms": 4000}
        if frames:
            item["frames"] = [{"role": "main", "label": "", "source": {"output_id": "img1"}}]
        items.append(item)
    return service.create_storyline(caller, title, "A short film", "16:9", items)


def frame_of(tree: Dict[str, Any], block: int = 0, frame: int = 0) -> Dict[str, Any]:
    return tree["blocks"][block]["frames"][frame]


def comment(caller, tree, kind: str, subject_id: str, text: str = "Fix this", **extra) -> Dict[str, Any]:
    return service.add_comment(caller, tree["id"], {"subject_kind": kind, "subject_id": subject_id, "text": text, **extra})


def approved_clip(user, tree: Dict[str, Any], indexes: Optional[List[int]] = None) -> Dict[str, Any]:
    chosen = indexes if indexes is not None else range(len(tree["blocks"]))
    ids = [tree["blocks"][index]["id"] for index in chosen]
    for block_id in ids:
        service.approve_block(user, block_id, True)
    return service.create_clip(user, tree["id"], {"block_ids": ids})


def raises(status, code):
    return _Raises(status, code)


class _Raises:
    def __init__(self, status, code):
        self.status, self.code = status, code

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        assert kind is StorylineError, f"expected StorylineError, got {kind}"
        assert (error.status, error.code) == (self.status, self.code)
        return True

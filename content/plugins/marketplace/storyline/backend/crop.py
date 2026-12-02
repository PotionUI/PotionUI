import io
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import core_bridge, service
from .errors import not_found

PADDING = 0.15
POINT_SPAN = 0.3
MAX_SIDE = 1024


def region(pin: Dict[str, Any]) -> Tuple[float, float, float, float]:
    if pin["kind"] == "box":
        x, y, w, h = pin["x"], pin["y"], pin["w"], pin["h"]
    else:
        x, y, w, h = pin["x"] - POINT_SPAN / 2, pin["y"] - POINT_SPAN / 2, POINT_SPAN, POINT_SPAN
    pad_w, pad_h = w * PADDING, h * PADDING
    left, top = max(0.0, x - pad_w), max(0.0, y - pad_h)
    right, bottom = min(1.0, x + w + pad_w), min(1.0, y + h + pad_h)
    return left, top, right, bottom


def media_ref(revision: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if revision["library_item_id"]:
        return {"kind": "library", "item_id": revision["library_item_id"]}
    if revision["output_id"] and revision["generation_id"]:
        return {"kind": "history", "generation_id": revision["generation_id"], "file_id": revision["output_id"]}
    return None


def crop_bytes(image_path: Path, pin: Dict[str, Any]) -> bytes:
    from PIL import Image

    with Image.open(image_path) as image:
        image.load()
        width, height = image.size
        left, top, right, bottom = region(pin)
        box = (int(left * width), int(top * height), max(int(left * width) + 1, int(round(right * width))), max(int(top * height) + 1, int(round(bottom * height))))
        cropped = image.crop(box)
        if cropped.mode not in ("RGB", "RGBA", "L", "LA"):
            cropped = cropped.convert("RGBA" if "A" in cropped.getbands() else "RGB")
        longest = max(cropped.size)
        if longest > MAX_SIDE:
            scale = MAX_SIDE / longest
            cropped = cropped.resize((max(1, int(cropped.width * scale)), max(1, int(cropped.height * scale))))
        buffer = io.BytesIO()
        cropped.save(buffer, format="PNG")
        return buffer.getvalue()


def comment_crop(caller: service.Caller, comment_id: str) -> bytes:
    board, comment = service.comment_board(caller, comment_id, write=False)
    revision = board.revision_by_id.get(comment["revision_id"]) if comment["revision_id"] else None
    if comment["pin"] is None or revision is None or revision["media_type"] != "image" or revision["state"] != "ready":
        raise not_found("This comment has nothing to crop")
    ref = media_ref(revision)
    if ref is None:
        raise not_found("This comment has nothing to crop")
    try:
        path = core_bridge.local_media_path(caller.user, ref)
        if path is not None and path.is_file():
            return crop_bytes(path, comment["pin"])
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "source"
            core_bridge.copy_media_file(caller.user, ref, target)
            return crop_bytes(target, comment["pin"])
    except core_bridge.MediaRefError:
        raise not_found("The picture is no longer available") from None

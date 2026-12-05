from pathlib import PurePath
from typing import FrozenSet, Optional

ACTIVE_CONTENT_EXTENSIONS: FrozenSet[str] = frozenset({
    ".svg", ".svgz", ".htm", ".html", ".shtml", ".xht", ".xhtml",
    ".xml", ".xsl", ".xslt", ".js", ".mjs", ".pdf",
})

_ACTIVE_TYPE_MARKERS = ("svg", "html", "xml", "javascript", "ecmascript", "pdf")

_HEAD_BYTES = 1024

_BOMS = (
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)


def _decoded_head(head: bytes) -> str:
    for bom, codec in _BOMS:
        if head.startswith(bom):
            return head[len(bom):].decode(codec, errors="ignore")
    if len(head) >= 2 and head[0] != 0 and head[1] == 0:
        return head.decode("utf-16-le", errors="ignore")
    if len(head) >= 2 and head[0] == 0 and head[1] != 0:
        return head.decode("utf-16-be", errors="ignore")
    return head.decode("utf-8", errors="ignore")


def has_active_extension(filename: Optional[str]) -> bool:
    if not filename:
        return False
    name = PurePath(filename.replace("\\", "/")).name.rstrip(". ")
    return PurePath(name).suffix.lower() in ACTIVE_CONTENT_EXTENSIONS


def has_active_content_type(content_type: Optional[str]) -> bool:
    if not content_type:
        return False
    declared = content_type.split(";", 1)[0].strip().lower()
    return any(marker in declared for marker in _ACTIVE_TYPE_MARKERS)


def has_active_bytes(data: bytes) -> bool:
    head = bytes(data[:_HEAD_BYTES])
    if b"%PDF-" in head:
        return True
    text = _decoded_head(head).lstrip("\x00﻿ \t\r\n\f\v")
    return text.startswith("<")


def is_active_content(filename: Optional[str], content_type: Optional[str], data: bytes) -> bool:
    return (
        has_active_extension(filename)
        or has_active_content_type(content_type)
        or has_active_bytes(data)
    )

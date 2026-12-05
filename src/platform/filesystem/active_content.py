import os
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Optional

ACTIVE_CONTENT_EXTENSIONS = frozenset(
    {
        ".svg", ".svgz", ".htm", ".html", ".shtml", ".xht", ".xhtml", ".xml", ".xsl", ".xslt",
        ".js", ".mjs", ".pdf",
    }
)

ACTIVE_MEDIA_TYPES = frozenset(
    {
        "image/svg+xml",
        "text/html",
        "application/xhtml+xml",
        "text/xml",
        "application/xml",
        "text/xsl",
        "application/xslt+xml",
    }
)

SCRIPT_AND_PDF_TYPE_MARKERS = ("javascript", "ecmascript", "pdf")

ACTIVE_CONTENT_POLICY = "sandbox; default-src 'none'"

ACTIVE_CONTENT_REFUSED = "SVG, HTML, XML, JavaScript and PDF files are not accepted"

_BLANKS = re.compile(rb"[ \t\r\n\f\v]*")

_UTF16_LE_BLANKS = re.compile(rb"(?:[ \t\r\n\f\v]\x00)*")

_UTF16_BE_BLANKS = re.compile(rb"(?:\x00[ \t\r\n\f\v])*")


def is_active_media_type(value: Optional[str]) -> bool:
    media_type = (value or "").split(";", 1)[0].strip().lower()
    return media_type in ACTIVE_MEDIA_TYPES or media_type.endswith("+xml")


def is_script_or_pdf_media_type(value: Optional[str]) -> bool:
    media_type = (value or "").split(";", 1)[0].strip().lower()
    return any(marker in media_type for marker in SCRIPT_AND_PDF_TYPE_MARKERS)


def starts_with_markup(content: bytes) -> bool:
    if content.startswith(b"\xff\xfe"):
        return _opens_with(content, 2, _UTF16_LE_BLANKS, b"<\x00")
    if content.startswith(b"\xfe\xff"):
        return _opens_with(content, 2, _UTF16_BE_BLANKS, b"\x00<")
    if content.startswith(b"\xef\xbb\xbf"):
        return _opens_with(content, 3, _BLANKS, b"<")
    if content[:1] != b"\x00" and content[1:2] == b"\x00":
        return _opens_with(content, 0, _UTF16_LE_BLANKS, b"<\x00")
    if content[:1] == b"\x00" and content[1:2] not in (b"", b"\x00"):
        return _opens_with(content, 0, _UTF16_BE_BLANKS, b"\x00<")
    return _opens_with(content, 0, _BLANKS, b"<")


def _opens_with(content: bytes, start: int, blanks: "re.Pattern[bytes]", opening: bytes) -> bool:
    start = blanks.match(content, start).end()
    return content[start:start + len(opening)] == opening


def has_active_extension(filename: Optional[str]) -> bool:
    raw = filename or ""
    suffixes = set()
    for name in {raw, raw.strip(), raw.strip().rstrip(". ")}:
        suffixes.add(os.path.splitext(name)[1])
        suffixes.add(PurePosixPath(name).suffix)
        suffixes.add(PureWindowsPath(name).suffix)
    return any(suffix.lower() in ACTIVE_CONTENT_EXTENSIONS for suffix in suffixes)


def is_active_upload(filename: Optional[str], content_type: Optional[str], content: bytes) -> bool:
    return (
        has_active_extension(filename)
        or is_active_media_type(content_type)
        or is_script_or_pdf_media_type(content_type)
        or starts_with_markup(content)
    )

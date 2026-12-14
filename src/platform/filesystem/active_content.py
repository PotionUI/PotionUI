import os
import re
from dataclasses import dataclass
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

_RENDERED_XML_TOP_LEVELS = frozenset({"application", "text", "image"})

SCRIPT_AND_PDF_TYPE_MARKERS = ("javascript", "ecmascript", "pdf")

ACTIVE_CONTENT_POLICY = "sandbox; default-src 'none'"

ACTIVE_CONTENT_REFUSED = "SVG, HTML, XML, JavaScript and PDF files are not accepted"

_BLANKS = re.compile(rb"[ \t\r\n\f\v]*")

_UTF16_LE_BLANKS = re.compile(rb"(?:[ \t\r\n\f\v]\x00)*")

_UTF16_BE_BLANKS = re.compile(rb"(?:\x00[ \t\r\n\f\v])*")


def is_active_media_type(value: Optional[str]) -> bool:
    media_type = (value or "").split(";", 1)[0].strip().lower()
    if media_type in ACTIVE_MEDIA_TYPES:
        return True
    top_level = media_type.split("/", 1)[0]
    return media_type.endswith("+xml") and top_level in _RENDERED_XML_TOP_LEVELS


def is_script_or_pdf_media_type(value: Optional[str]) -> bool:
    media_type = (value or "").split(";", 1)[0].strip().lower()
    return any(marker in media_type for marker in SCRIPT_AND_PDF_TYPE_MARKERS)


def is_script_media_type(value: Optional[str]) -> bool:
    media_type = (value or "").split(";", 1)[0].strip().lower()
    return "javascript" in media_type or "ecmascript" in media_type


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
    stream_free = raw.split("::", 1)[0].split(":$", 1)[0]
    suffixes = set()
    for name in {raw, raw.strip(), raw.strip().rstrip(". "), stream_free, stream_free.strip().rstrip(". ")}:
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
        or b"%PDF-" in content[:1024]
    )


SVG_MEDIA_TYPE = "image/svg+xml"

VECTOR_MEDIA_TYPE = "vector"


@dataclass(frozen=True)
class AdmittedUpload:
    content: bytes
    content_type: Optional[str]
    is_vector: bool = False


def _base_suffix(filename: Optional[str]) -> str:
    name = (filename or "").strip().rstrip(". ")
    name = name.split("::", 1)[0].split(":$", 1)[0]
    return os.path.splitext(PureWindowsPath(name).name)[1].lower()


def is_svg_upload(filename: Optional[str], content_type: Optional[str]) -> bool:
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    return _base_suffix(filename) == ".svg" or media_type == SVG_MEDIA_TYPE


def admit_upload(filename: Optional[str], content_type: Optional[str], content: bytes) -> AdmittedUpload:
    if is_svg_upload(filename, content_type):
        return AdmittedUpload(sanitize_svg_bytes(content), SVG_MEDIA_TYPE, is_vector=True)
    if is_active_upload(filename, content_type, content):
        raise ValueError(ACTIVE_CONTENT_REFUSED)
    return AdmittedUpload(content, content_type)


def sanitize_svg_bytes(content: bytes) -> bytes:
    from src.platform.filesystem.vector_formats import InvalidSvgError, sanitize_svg

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError("Invalid SVG: not UTF-8 text") from e
    try:
        return sanitize_svg(text).encode("utf-8")
    except InvalidSvgError as e:
        raise ValueError(f"Invalid SVG: {e}") from e

import io

import pytest
from PIL import Image

from src.platform.filesystem.active_content import (
    admit_upload,
    has_active_extension,
    is_active_media_type,
    is_active_upload,
    is_script_or_pdf_media_type,
    starts_with_markup,
)

SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("filename", [
    "evil.svg", "EVIL.SVG", "evil.svgz", "page.html", "page.HTM", "page.xhtml", "data.xml", "style.xsl",
    "dir/evil.svg", "evil.svg.", " evil.svg ", " .svg", "dir\\evil.svg", "evil.svg. . ",
    "evil.svg\\", "x:.svg", "app.js", "APP.MJS", "doc.pdf", "doc.pdf.",
])
def test_an_active_extension_is_refused_whatever_the_declared_type_and_bytes(filename):
    assert has_active_extension(filename)
    assert is_active_upload(filename, "image/png", _png())


@pytest.mark.parametrize("content_type", [
    "image/svg+xml", "IMAGE/SVG+XML", "image/svg+xml; charset=utf-8", "text/html", "application/xhtml+xml",
    "text/xml", "application/xml", "application/atom+xml", "application/pdf", "text/javascript",
    "application/javascript; charset=utf-8", "application/ecmascript",
])
def test_an_active_declared_type_is_refused_whatever_the_name_and_bytes(content_type):
    assert is_active_upload("photo.png", content_type, _png())


@pytest.mark.parametrize("content", [
    SVG,
    b'<?xml version="1.0"?>' + SVG,
    BOM.encode("utf-8") + SVG,
    b"\n\t  \r\n" + SVG,
    b"<!DOCTYPE html><html><script>alert(1)</script></html>",
    (BOM + "<svg/>").encode("utf-16-le"),
    (BOM + " \n<svg/>").encode("utf-16-be"),
    "<svg/>".encode("utf-16-be"),
    "<svg/>".encode("utf-16-le"),
    " \n<svg/>".encode("utf-16-le"),
    pytest.param(b" " * 70000 + SVG, id="70000-blanks"),
])
def test_markup_bytes_are_refused_under_a_raster_name_and_type(content):
    assert starts_with_markup(content)
    assert is_active_upload("photo.png", "image/png", content)


@pytest.mark.parametrize("content", [
    bytes.fromhex("0000003c") + b"ftypisom" + bytes.fromhex("00000200") + b"isomiso2avc1mp41",
    bytes.fromhex("0000001c") + b"ftypqt  ",
    bytes.fromhex("1f8b0800"),
    b"RIFF" + bytes(4) + b"WEBPVP8 ",
])
def test_binary_media_headers_are_not_markup(content):
    assert not starts_with_markup(content)


@pytest.mark.parametrize("filename,content_type", [
    ("photo.png", "image/png"), ("photo.jpg", "image/jpeg"), ("clip.mp4", "video/mp4"), ("song.mp3", "audio/mpeg"),
    (None, "image/png"), ("photo", None), (".svg.png", "image/png"),
])
def test_ordinary_media_is_accepted(filename, content_type):
    assert not is_active_upload(filename, content_type, _png())


def test_empty_content_is_not_markup():
    assert not starts_with_markup(b"")
    assert not starts_with_markup(b"   \n")


@pytest.mark.parametrize("value,expected", [
    ("image/svg+xml", True), ("text/html; charset=utf-8", True), ("application/rss+xml", True),
    ("image/png", False), ("application/json", False), ("text/plain", False), (None, False), ("", False),
])
def test_active_media_types(value, expected):
    assert is_active_media_type(value) is expected


@pytest.mark.parametrize("value,expected", [
    ("application/pdf", True), ("APPLICATION/X-PDF", True), ("text/javascript; charset=utf-8", True),
    ("application/ecmascript", True), ("image/png", False), ("application/json", False), (None, False),
])
def test_script_or_pdf_media_types(value, expected):
    assert is_script_or_pdf_media_type(value) is expected


@pytest.mark.parametrize("value", ["model/vnd.collada+xml", "model/x3d+xml"])
def test_a_non_document_xml_type_is_not_active(value):
    assert is_active_media_type(value) is False


@pytest.mark.parametrize("name", ["a.svg::$DATA", "a.html:$DATA", "a.js::$DATA "])
def test_an_alternate_data_stream_name_keeps_its_active_extension(name):
    assert has_active_extension(name) is True


SVG_BYTES = b'<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><script>x</script><rect/></svg>'


@pytest.mark.parametrize("name,declared", [("a.svg", "image/png"), ("a.png", "image/svg+xml"), ("A.SVG", None)])
def test_an_svg_upload_is_admitted_sanitized(name, declared):
    admitted = admit_upload(name, declared, SVG_BYTES)

    assert admitted.is_vector is True
    assert admitted.content_type == "image/svg+xml"
    assert b"script" not in admitted.content and b"<rect" in admitted.content


@pytest.mark.parametrize("name,declared,content", [
    ("a.png", "image/png", SVG_BYTES),
    ("a.svg", "image/svg+xml", b"<html/>"),
    ("a.svg", "image/svg+xml", b"\xff\xfe<\x00"),
    ("a.svgz", "image/png", b"\x1f\x8b"),
])
def test_an_upload_that_is_not_a_sanitizable_svg_is_refused(name, declared, content):
    with pytest.raises(ValueError):
        admit_upload(name, declared, content)


def test_a_raster_upload_is_admitted_unchanged():
    data = b"\x89PNG\r\n\x1a\n"
    admitted = admit_upload("a.png", "image/png", data)

    assert (admitted.content, admitted.content_type, admitted.is_vector) == (data, "image/png", False)

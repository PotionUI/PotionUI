import io

import pytest
from PIL import Image

from src.platform.filesystem.active_content import (
    has_active_bytes,
    has_active_content_type,
    has_active_extension,
    is_active_content,
)


def _encoded(fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buffer, format=fmt)
    return buffer.getvalue()


SVG = b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"></svg>'
MP4 = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 32


@pytest.mark.parametrize("name", [
    "a.svg", "a.SVGZ", "a.htm", "a.html", "a.shtml", "a.xht", "a.xhtml",
    "a.xml", "a.xsl", "a.xslt", "a.js", "a.mjs", "a.pdf", "dir/a.Svg",
    "a.svg.", "a.svg ", "C:\\x\\a.html",
])
def test_active_extension_is_refused(name):
    assert has_active_extension(name)
    assert is_active_content(name, "image/png", _encoded("PNG"))


@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.webp", "a.mp4", "a.svg.png", "", None, "noext"])
def test_media_extension_is_allowed(name):
    assert not has_active_extension(name)


@pytest.mark.parametrize("declared", [
    "image/svg+xml", "IMAGE/SVG+XML; charset=utf-8", "text/html", "application/xhtml+xml",
    "text/xml", "application/xml", "application/rss+xml", "application/javascript",
    "text/javascript", "application/ecmascript", "application/pdf",
])
def test_active_declared_type_is_refused(declared):
    assert has_active_content_type(declared)
    assert is_active_content("a.png", declared, _encoded("PNG"))


@pytest.mark.parametrize("declared", ["image/png", "image/jpeg", "image/webp", "video/mp4", "audio/mpeg", "", None])
def test_media_declared_type_is_allowed(declared):
    assert not has_active_content_type(declared)


@pytest.mark.parametrize("data", [
    SVG,
    b"\xef\xbb\xbf" + SVG,
    b"  \r\n\t" + SVG,
    b"\xef\xbb\xbf \n" + SVG,
    b"<?xml version='1.0'?>" + SVG,
    b"<!DOCTYPE html><script>alert(1)</script>",
    b"\xff\xfe" + SVG.decode().encode("utf-16-le"),
    b"\xfe\xff" + SVG.decode().encode("utf-16-be"),
    SVG.decode().encode("utf-16-le"),
    SVG.decode().encode("utf-16-be"),
    b"\xff\xfe\x00\x00" + SVG.decode().encode("utf-32-le"),
    b"%PDF-1.7\n1 0 obj",
    b"\n\n%PDF-1.4",
])
def test_markup_or_pdf_bytes_are_refused_whatever_the_name_and_type(data):
    assert has_active_bytes(data)
    assert is_active_content("photo.png", "image/png", data)


def test_svg_renamed_png_and_declared_png_is_refused():
    assert is_active_content("photo.png", "image/png", SVG)


@pytest.mark.parametrize("name,declared,data", [
    ("a.png", "image/png", _encoded("PNG")),
    ("a.jpg", "image/jpeg", _encoded("JPEG")),
    ("a.webp", "image/webp", _encoded("WEBP")),
    ("a.mp4", "video/mp4", MP4),
    ("a.glb", "model/gltf-binary", b"glTF\x02\x00\x00\x00" + b"\x00" * 32),
    ("a.wav", "audio/wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32),
    ("a.mp3", "audio/mpeg", b"ID3\x03\x00" + b"\x00" * 32),
    ("a.gif", "image/gif", b"GIF89a" + b"\x00" * 32),
    ("a.bin", "image/png", b""),
])
def test_real_media_passes(name, declared, data):
    assert not is_active_content(name, declared, data)

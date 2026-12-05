import pytest
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.testclient import TestClient

from src.bootstrap.middleware import register_middleware

SVG = b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)">' + b" " * 2000 + b"</svg>"


@pytest.fixture
def client(tmp_path):
    app = FastAPI()
    stored = tmp_path / "0.svg"
    stored.write_bytes(SVG)

    @app.get("/api/media/generations/{generation_id}/0.svg")
    def generation_svg(generation_id: str):
        return Response(SVG, media_type="image/svg+xml", headers={"Content-Disposition": 'inline; filename="0.svg"'})

    @app.get("/api/media/files/{file_id}")
    def file_svg(file_id: str):
        return FileResponse(stored, media_type="image/svg+xml")

    @app.get("/api/media/uploads/{name}")
    def upload_stream(name: str):
        return StreamingResponse(iter([SVG]), media_type="image/svg+xml")

    @app.get("/api/media/uploads/{name}/script")
    def upload_js(name: str):
        return Response(b"alert(1)", media_type="application/javascript")

    @app.get("/api/media/uploads/{name}/pdf")
    def upload_pdf(name: str):
        return Response(b"%PDF-1.4", media_type="application/pdf")

    @app.get("/api/media/uploads/{name}/png")
    def upload_png(name: str):
        return Response(b"\x89PNG", media_type="image/png")

    @app.get("/api/inspirations/page")
    def api_html():
        return Response("<html></html>", media_type="text/html; charset=utf-8")

    @app.get("/api/data")
    def api_json():
        return JSONResponse({"ok": True})

    @app.get("/api/data/script")
    def api_js():
        return Response(b"alert(1)", media_type="application/javascript")

    @app.get("/static/logo.svg")
    def static_svg():
        return Response(SVG, media_type="image/svg+xml")

    @app.get("/index")
    def spa():
        return Response("<html></html>", media_type="text/html")

    register_middleware(app)
    return TestClient(app)


def _active(response):
    assert response.headers["content-disposition"].startswith("attachment")
    assert response.headers["content-security-policy"] == "sandbox; default-src 'none'"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_generation_svg_is_forced_to_a_sandboxed_attachment_and_never_cached(client):
    response = client.get("/api/media/generations/g1/0.svg", headers={"Accept-Encoding": "gzip"})

    _active(response)
    assert 'filename="0.svg"' in response.headers["content-disposition"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-type"].startswith("image/svg+xml")


def test_file_and_streamed_svg_are_hardened_too(client):
    _active(client.get("/api/media/files/f1"))
    _active(client.get("/api/media/uploads/a.svg"))


def test_javascript_and_pdf_under_media_are_attachments(client):
    _active(client.get("/api/media/uploads/a/script"))
    _active(client.get("/api/media/uploads/a/pdf"))


def test_html_under_api_is_an_attachment(client):
    response = client.get("/api/inspirations/page")

    assert response.headers["content-disposition"] == "attachment"
    assert response.headers["content-security-policy"] == "sandbox; default-src 'none'"


def test_javascript_outside_media_is_not_forced_to_an_attachment(client):
    response = client.get("/api/data/script")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-disposition" not in response.headers


def test_plain_media_and_json_only_get_the_passive_headers(client):
    png = client.get("/api/media/uploads/a/png")
    assert png.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in png.headers
    assert "content-disposition" not in png.headers

    data = client.get("/api/data")
    assert data.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in data.headers


@pytest.mark.parametrize("path", ["/static/logo.svg", "/index"])
def test_paths_outside_api_are_untouched(client, path):
    response = client.get(path)

    for header in (
        "x-content-type-options", "content-security-policy", "content-disposition",
        "cache-control",
    ):
        assert header not in response.headers

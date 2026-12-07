import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import JSONResponse, Response, StreamingResponse

from src.bootstrap.middleware import ApiContentHeadersMiddleware
from src.platform.filesystem.active_content import ACTIVE_CONTENT_POLICY

SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/api/svg-inline")
    def svg_inline():
        return Response(SVG, media_type="image/svg+xml", headers={"Content-Disposition": 'inline; filename="a.svg"'})

    @app.get("/api/svg-bare")
    def svg_bare():
        return Response(SVG, media_type="image/svg+xml")

    @app.get("/api/svg-stream")
    def svg_stream():
        return StreamingResponse(iter([SVG]), media_type="image/svg+xml")

    @app.get("/api/html")
    def html():
        return Response(b"<html><script>alert(1)</script></html>", media_type="text/html")

    @app.get("/api/xml-utf8")
    def xml_utf8():
        return Response(b"<a/>", media_type="application/xml; charset=utf-8",
                        headers={"Content-Disposition": "inline; filename*=UTF-8''a%20b.xml"})

    @app.get("/api/xml-form-data")
    def xml_form_data():
        return Response(b"<a/>", media_type="text/xml", headers={"Content-Disposition": 'form-data; name="a"'})

    @app.get("/api/png")
    def png():
        return Response(b"\x89PNG", media_type="image/png", headers={"Content-Disposition": 'inline; filename="a.png"'})

    @app.get("/api/json")
    def json():
        return JSONResponse({"ok": True})

    @app.get("/api/media/files/doc")
    def media_pdf():
        return Response(b"%PDF-1.7", media_type="application/pdf", headers={"Content-Disposition": 'inline; filename="a.pdf"'})

    @app.get("/api/media/files/app")
    def media_js():
        return Response(b"alert(1)", media_type="text/javascript")

    @app.get("/api/media/files/png")
    def media_png():
        return Response(b"\x89PNG", media_type="image/png", headers={"Content-Disposition": 'inline; filename="a.png"'})

    @app.get("/api/plugins/demo/assets/app.js")
    def plugin_asset_js():
        return Response(b"export default 1", media_type="application/javascript")

    @app.get("/api/plugins/demo/assets/manual.pdf")
    def plugin_asset_pdf():
        return Response(b"%PDF-1.7", media_type="application/pdf")

    @app.get("/api/plugins/demo/assets/page.html")
    def plugin_asset_html():
        return Response(b"<html><script>alert(1)</script></html>", media_type="text/html")

    @app.get("/api/plugins/demo/assets/icon.svg")
    def plugin_asset_svg():
        return Response(b"<svg/>", media_type="image/svg+xml")

    @app.get("/api/plugins/demo/report")
    def plugin_pdf():
        return Response(b"%PDF-1.7", media_type="application/pdf", headers={"Content-Disposition": 'inline; filename="r.pdf"'})

    @app.get("/api/plugins/demo/script")
    def plugin_script():
        return Response(b"alert(1)", media_type="text/javascript")

    @app.get("/api/model-xml")
    def model_xml():
        return Response(b"<COLLADA/>", media_type="model/vnd.collada+xml")

    @app.get("/static/icon.svg")
    def static_svg():
        return Response(SVG, media_type="image/svg+xml")

    app.add_middleware(ApiContentHeadersMiddleware)
    return app


@pytest.fixture
def client():
    with TestClient(_app()) as test_client:
        yield test_client


@pytest.mark.parametrize("path,disposition", [
    ("/api/svg-inline", 'attachment; filename="a.svg"'),
    ("/api/svg-bare", "attachment"),
    ("/api/svg-stream", "attachment"),
    ("/api/html", "attachment"),
    ("/api/xml-utf8", "attachment; filename*=UTF-8''a%20b.xml"),
    ("/api/xml-form-data", "attachment"),
])
def test_active_content_under_the_api_is_a_sandboxed_attachment(client, path, disposition):
    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["content-disposition"] == disposition
    assert response.headers["content-security-policy"] == ACTIVE_CONTENT_POLICY
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("path", ["/api/png", "/api/json"])
def test_other_api_responses_only_gain_nosniff(client, path):
    response = client.get(path)

    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in response.headers


def test_a_raster_response_keeps_its_inline_disposition(client):
    assert client.get("/api/png").headers["content-disposition"] == 'inline; filename="a.png"'


def test_paths_outside_the_api_are_untouched(client):
    response = client.get("/static/icon.svg")

    assert "x-content-type-options" not in response.headers
    assert "content-security-policy" not in response.headers
    assert "content-disposition" not in response.headers


def test_the_middleware_is_registered_on_the_app():
    from src.bootstrap.middleware import register_middleware

    app = FastAPI()
    register_middleware(app)

    assert ApiContentHeadersMiddleware in [entry.cls for entry in app.user_middleware]


def test_a_response_start_without_headers_gains_nosniff():
    from src.bootstrap.middleware import harden_api_response_headers

    message = {"type": "http.response.start", "status": 204}
    harden_api_response_headers(message)

    assert (b"x-content-type-options", b"nosniff") in message["headers"]


@pytest.mark.parametrize("path,disposition", [
    ("/api/media/files/doc", 'attachment; filename="a.pdf"'),
    ("/api/media/files/app", "attachment"),
    ("/api/plugins/demo/report", 'attachment; filename="r.pdf"'),
    ("/api/plugins/demo/script", "attachment"),
    ("/api/plugins/demo/assets/manual.pdf", "attachment"),
    ("/api/plugins/demo/assets/page.html", "attachment"),
    ("/api/plugins/demo/assets/icon.svg", "attachment"),
])
def test_a_script_or_pdf_api_response_is_a_sandboxed_attachment(client, path, disposition):
    response = client.get(path)

    assert response.headers["content-disposition"] == disposition
    assert response.headers["content-security-policy"] == ACTIVE_CONTENT_POLICY


def test_a_media_response_is_same_site_by_default(client):
    response = client.get("/api/media/files/doc")

    assert response.headers["cross-origin-resource-policy"] == "same-site"


def test_a_raster_media_response_stays_inline(client):
    response = client.get("/api/media/files/png")

    assert response.headers["cross-origin-resource-policy"] == "same-site"
    assert response.headers["content-disposition"] == 'inline; filename="a.png"'
    assert "content-security-policy" not in response.headers


@pytest.mark.parametrize("value,expected", [
    ("same-origin", "same-origin"),
    ("CROSS-ORIGIN", "cross-origin"),
    ("nonsense", "same-site"),
])
def test_the_media_resource_policy_is_configurable(monkeypatch, value, expected):
    monkeypatch.setenv("MEDIA_CROSS_ORIGIN_RESOURCE_POLICY", value)
    with TestClient(_app()) as test_client:
        response = test_client.get("/api/media/files/png")

    assert response.headers["cross-origin-resource-policy"] == expected


@pytest.mark.parametrize("path", ["/api/plugins/demo/assets/app.js", "/api/json", "/api/svg-bare"])
def test_responses_outside_media_have_no_resource_policy(client, path):
    assert "cross-origin-resource-policy" not in client.get(path).headers


def test_a_plugin_bundle_script_is_served_inline(client):
    response = client.get("/api/plugins/demo/assets/app.js")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-disposition" not in response.headers
    assert "content-security-policy" not in response.headers


def test_a_plugin_registered_xml_model_format_is_not_treated_as_a_document(client):
    response = client.get("/api/model-xml")

    assert "content-disposition" not in response.headers
    assert "content-security-policy" not in response.headers

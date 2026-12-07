import io
import types
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.bootstrap.middleware import ApiContentHeadersMiddleware
from src.features.generation.file_repository import FileRepository
from src.features.generation.history_facade import GenerationHistoryFacade
from src.features.generation.repository import GenerationRepository
from src.features.generation.routes import GenerationController, build_router as build_generation_router
from src.features.media import ImageProcessor, MediaStore, MediaTypeResolver
from src.features.library import operations as library_operations
from src.features.media.access import MediaAccess
from src.features.media.records import Upload
from src.features.media.routes import MediaController, build_router as build_media_router
from src.platform.filesystem.active_content import ACTIVE_CONTENT_POLICY
from src.platform.filesystem.storage_driver import LocalFileStorageDriver
from src.platform.security.current_user import get_current_active_user, require_media_viewer
from src.platform.security.user import AccountType, User

from tests.features.library.test_operations import LibraryTestBase

SVG = (
    b'<?xml version="1.0"?>\n'
    b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
    b'<script>alert(1)</script><rect width="10" height="10"/></svg>'
)


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, format="PNG")
    return buffer.getvalue()


class _NoopPlugins:
    def execute_hook(self, hook_name, initial_data=None, **kwargs):
        return types.SimpleNamespace(data=dict(initial_data or {}), blocked=False), []


class _NoLocalPath(LocalFileStorageDriver):
    def local_path(self, key):
        return None


class _Container:
    pass


class ActiveContentBase(LibraryTestBase):
    driver_cls = LocalFileStorageDriver

    def setUp(self):
        super().setUp()
        self.admin_id = self.create_test_user("admin_user", "admin", "admin@example.com")
        self.storage_driver = self.driver_cls(str(self.storage_dir))
        self.file_store.storage_driver = self.storage_driver
        generation_repo = GenerationRepository()
        file_repo = FileRepository()
        media_store = MediaStore(
            file_resolver=self.file_resolver,
            image_processor=ImageProcessor(),
            media_type_resolver=MediaTypeResolver(),
            file_repository=file_repo,
            generation_repository=generation_repo,
            settings=None,
            file_service=self.file_store,
            plugin_registry=_NoopPlugins(),
            upload_repository=self.upload_repo,
            storage_driver=self.storage_driver,
        )
        facade = GenerationHistoryFacade(
            generation_repo=generation_repo,
            file_service=self.file_store,
            plugin_registry=_NoopPlugins(),
            run_report_repository=Mock(),
        )
        container = _Container()
        container.media_controller = MediaController(media_store, MediaAccess(
            generation_repository=generation_repo,
            file_repository=file_repo,
            upload_repository=self.upload_repo,
            model_repository=Mock(model_ids_for_file=Mock(return_value=[])),
        ))
        container._generation_controller = GenerationController(Mock(), facade, self.file_store, Mock())
        app = FastAPI()
        app.include_router(build_media_router(container))
        app.include_router(build_generation_router(container))
        app.add_middleware(ApiContentHeadersMiddleware)

        self.as_user = User(id=self.user_id, username="testuser", email="t@example.com",
                            password_hash="h", account_type=AccountType.USER)
        self.as_admin = User(id=self.admin_id, username="admin", email="a@example.com",
                             password_hash="h", account_type=AccountType.ADMIN)
        self.current = self.as_user

        async def _current():
            return self.current

        app.dependency_overrides[get_current_active_user] = _current
        app.dependency_overrides[require_media_viewer] = _current
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        super().tearDown()

    def _assert_sandboxed_attachment(self, response):
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("image/svg+xml"))
        self.assertTrue(response.headers["content-disposition"].startswith("attachment"))
        self.assertEqual(response.headers["content-security-policy"], ACTIVE_CONTENT_POLICY)
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    def _generation_svg(self):
        response = self.client.post("/api/generations/upload", files=[("files", ("drawing.svg", SVG, "image/svg+xml"))])
        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        return data["generation_id"], data["files"][0]

    def _library_svg(self):
        response = self.client.post("/api/media/upload", files={"file": ("drawing.svg", SVG, "image/svg+xml")})
        self.assertEqual(response.status_code, 200)
        return response.json()["data"]["filename"]

    def _stored_text(self, key):
        return self.storage_driver.get_bytes(key).decode("utf-8")


class TestActiveContentUploads(ActiveContentBase):

    def test_generation_upload_stores_a_named_or_declared_svg_sanitized_as_a_vector(self):
        for name, declared in (("drawing.svg", "image/svg+xml"), ("drawing.SVG", "image/png"),
                               ("photo.png", "image/svg+xml")):
            with self.subTest(name=name, declared=declared):
                response = self.client.post("/api/generations/upload", files=[("files", (name, SVG, declared))])
                self.assertEqual(response.status_code, 200)
                stored = response.json()["data"]["files"][0]
                self.assertEqual(stored["file_type"], "VECTOR")
                self.assertTrue(stored["file_path"].endswith(".svg"))
                self.assertEqual((stored["width"], stored["height"]), (10, 10))
                text = self._stored_text(stored["file_path"])
                self.assertNotIn("script", text)
                self.assertIn("<rect", text)

    def test_generation_upload_refuses_markup_it_was_not_told_is_svg(self):
        for name, declared in (("photo.png", "image/png"), ("page.html", "image/png")):
            with self.subTest(name=name, declared=declared):
                response = self.client.post("/api/generations/upload", files=[("files", (name, SVG, declared))])
                self.assertEqual(response.status_code, 400)

    def test_generation_upload_refuses_an_svg_the_sanitizer_refuses(self):
        response = self.client.post("/api/generations/upload", files=[
            ("files", ("drawing.svg", b"<html><body/></html>", "image/svg+xml")),
        ])

        self.assertEqual(response.status_code, 400)

    def test_generation_upload_keeps_the_admitted_files_of_a_mixed_batch(self):
        response = self.client.post("/api/generations/upload", files=[
            ("files", ("photo.png", _png(), "image/png")),
            ("files", ("page.html", b"<html><script>alert(1)</script></html>", "image/png")),
            ("files", ("drawing.svg", SVG, "image/svg+xml")),
        ])

        self.assertEqual(response.status_code, 200)
        files = response.json()["data"]["files"]
        self.assertEqual([f["file_type"] for f in files], ["IMAGE", "VECTOR"])

    def test_library_upload_stores_a_named_or_declared_svg_sanitized_as_a_vector(self):
        for name, declared in (("drawing.svg", "image/svg+xml"), ("drawing.svg", "image/png"),
                               ("photo.png", "image/svg+xml")):
            with self.subTest(name=name, declared=declared):
                response = self.client.post("/api/media/upload", files={"file": (name, SVG, declared)})
                self.assertEqual(response.status_code, 200)
                data = response.json()["data"]
                self.assertTrue(data["filename"].endswith(".svg"))
                self.assertEqual((data["width"], data["height"]), (10, 10))
                self.assertNotIn("script", self._stored_text(f"uploads/{data['filename']}"))
                upload = self.upload_repo.get_by_filename(data["filename"], self.user_id)
                self.assertEqual(upload.media_type, "vector")
                self.assertEqual(upload.mime_type, "image/svg+xml")

    def test_library_upload_refuses_markup_it_was_not_told_is_svg_or_cannot_sanitize(self):
        for name, data, declared in (("photo.png", SVG, "image/png"), ("page.html", SVG, "image/png"),
                                     ("drawing.svg", b"<html/>", "image/svg+xml"),
                                     ("drawing.svgz", SVG, "image/png")):
            with self.subTest(name=name, declared=declared):
                response = self.client.post("/api/media/upload", files={"file": (name, data, declared)})
                self.assertEqual(response.status_code, 400)
                self.assertNotIn("<script>", response.text)

    def test_uploads_refuse_javascript_and_pdf_by_name_or_declared_type(self):
        for name, declared in (("app.js", "image/png"), ("app.mjs", "image/png"), ("doc.pdf", "image/png"),
                               ("photo.png", "application/pdf"), ("photo.png", "text/javascript")):
            with self.subTest(name=name, declared=declared):
                library = self.client.post("/api/media/upload", files={"file": (name, _png(), declared)})
                generation = self.client.post("/api/generations/upload", files=[("files", (name, _png(), declared))])
                self.assertEqual(library.status_code, 400)
                self.assertEqual(generation.status_code, 400)

    def test_a_served_upload_is_same_site_by_default(self):
        filename = self.client.post(
            "/api/media/upload", files={"file": ("photo.png", _png(), "image/png")}
        ).json()["data"]["filename"]

        response = self.client.get(f"/api/media/uploads/{filename}")

        self.assertEqual(response.headers["cross-origin-resource-policy"], "same-site")

    def test_library_upload_still_accepts_a_png(self):
        response = self.client.post("/api/media/upload", files={"file": ("photo.png", _png(), "image/png")})

        self.assertEqual(response.status_code, 200)

    def test_a_stored_svg_is_served_to_an_admin_as_a_sandboxed_attachment(self):
        generation_id, stored = self._generation_svg()
        filename = stored["file_path"].split("/")[-1]
        self.current = self.as_admin

        self._assert_sandboxed_attachment(self.client.get(f"/api/media/generations/{generation_id}/{filename}"))
        self._assert_sandboxed_attachment(self.client.get(f"/api/media/files/{stored['id']}"))

    def test_a_stored_library_svg_is_served_as_a_sandboxed_attachment(self):
        filename = self._library_svg()
        self.current = self.as_admin

        self._assert_sandboxed_attachment(self.client.get(f"/api/media/uploads/{filename}"))

    def test_a_legacy_unsanitized_svg_stored_as_an_image_is_listed_and_served_sandboxed(self):
        filename = "legacy.svg"
        self.storage_driver.put_bytes(f"uploads/{filename}", SVG)
        self.upload_repo.create(Upload(
            user_id=self.user_id, filename=filename, original_filename="old.svg",
            media_type="image", mime_type="image/svg+xml", file_size=len(SVG),
        ))

        result = library_operations.list_items(self.collaborators, self.user_id)

        self.assertEqual([item.filename for item in result.items], [filename])
        self._assert_sandboxed_attachment(self.client.get(f"/api/media/uploads/{filename}"))


class TestActiveContentWithoutLocalPath(ActiveContentBase):
    driver_cls = _NoLocalPath

    def test_a_stored_library_svg_is_served_as_a_sandboxed_attachment_from_remote_storage(self):
        filename = self._library_svg()
        self.current = self.as_admin

        self._assert_sandboxed_attachment(self.client.get(f"/api/media/uploads/{filename}"))


class TestActiveContentCaching(ActiveContentBase):

    def test_a_stored_svg_is_not_cached_and_does_not_revalidate_an_older_copy(self):
        generation_id, stored = self._generation_svg()
        filename = stored["file_path"].split("/")[-1]
        self.current = self.as_admin
        url = f"/api/media/generations/{generation_id}/{filename}"

        response = self.client.get(url)
        revalidated = self.client.get(url, headers={"If-None-Match": f'"{generation_id}-{filename}"'})

        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertTrue(response.headers["etag"].endswith('-attachment"'))
        self._assert_sandboxed_attachment(revalidated)

    def test_a_raster_generation_file_keeps_its_cache_policy(self):
        response = self.client.post("/api/generations/upload", files=[("files", ("photo.png", _png(), "image/png"))])
        data = response.json()["data"]
        filename = data["files"][0]["file_path"].split("/")[-1]

        served = self.client.get(f"/api/media/generations/{data['generation_id']}/{filename}")

        self.assertEqual(served.headers["cache-control"], "private, max-age=3600")
        self.assertEqual(served.headers["etag"], f'"{data["generation_id"]}-{filename}"')

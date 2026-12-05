import io
from unittest.mock import Mock

import pytest
from PIL import Image

from src.features.generation.file_repository import FileRepository
from src.features.generation.repository import GenerationRepository
from src.features.media.file_resolver import FilePathResolver
from src.features.media.image_processor import ImageProcessor
from src.features.media.media_types import MediaTypeResolver
from src.features.media.store import MediaStore
from src.features.media.upload_repository import UploadRepository
from src.platform.filesystem.file_store import FileStore
from src.platform.filesystem.storage_driver import LocalFileStorageDriver
from src.platform.plugins import PluginRegistry
from src.platform.settings.settings import Settings
from src.platform.util.ids import generate_ulid
from tests.fixtures.seed import seed_user

SVG = b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"></svg>'


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def user_id(mock_db):
    return seed_user(mock_db, generate_ulid(), username="active_content_tester")


@pytest.fixture
def storage_dir(tmp_path):
    return tmp_path / "storage"


@pytest.fixture
def store(mock_db, storage_dir):
    media_types = Mock(spec=MediaTypeResolver)
    media_types.is_valid_media_type.side_effect = MediaTypeResolver().is_valid_media_type
    media_types.is_image.return_value = False
    media_types.is_video.return_value = False
    media_types.is_audio.return_value = False
    plugin_registry = Mock(spec=PluginRegistry)
    context = Mock()
    context.data = {}
    plugin_registry.execute_hook.return_value = (context, [])
    return MediaStore(
        file_resolver=Mock(spec=FilePathResolver),
        image_processor=Mock(spec=ImageProcessor),
        media_type_resolver=media_types,
        file_repository=Mock(spec=FileRepository),
        generation_repository=Mock(spec=GenerationRepository),
        settings=Mock(spec=Settings),
        file_service=Mock(spec=FileStore),
        plugin_registry=plugin_registry,
        upload_repository=UploadRepository(),
        storage_driver=LocalFileStorageDriver(str(storage_dir)),
    )


def _stored(storage_dir):
    uploads = storage_dir / "uploads"
    return [p for p in uploads.iterdir()] if uploads.exists() else []


@pytest.mark.asyncio
@pytest.mark.parametrize("filename,content_type,data", [
    ("evil.svg", "image/svg+xml", SVG),
    ("evil.svg", "image/png", _png()),
    ("evil.png", "image/png", SVG),
    ("evil.png", "image/svg+xml", _png()),
    ("evil.png", "image/png", b"\xef\xbb\xbf  \n" + SVG),
    ("evil.png", "image/png", SVG.decode().encode("utf-16")),
    ("evil.html", "image/png", _png()),
    ("evil.png", "image/png", b"%PDF-1.4 payload"),
])
async def test_active_content_is_refused_and_nothing_is_stored(store, user_id, storage_dir, filename, content_type, data):
    with pytest.raises(ValueError):
        await store.upload_media(data, filename, content_type, user_id=user_id)

    assert _stored(storage_dir) == []
    assert store.upload_repo.count_for_user(user_id) == 0


@pytest.mark.asyncio
async def test_a_real_png_is_still_stored(store, user_id, storage_dir):
    result = await store.upload_media(_png(), "photo.png", "image/png", user_id=user_id)

    assert result.filename.endswith(".png")
    assert len(_stored(storage_dir)) == 1

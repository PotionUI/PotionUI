import io
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from PIL import Image

from src.features.generation.exceptions import UploadFailedException
from src.features.generation.history_facade import GenerationHistoryFacade

SVG = b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"></svg>'


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buffer, format="PNG")
    return buffer.getvalue()


class TestUploadGenerationsActiveContent:
    def setup_method(self):
        self.repo = Mock()
        plugins = Mock()
        context = Mock()
        context.data = {"blocked": False}
        plugins.execute_hook.return_value = (context, [])
        created = Mock()
        created.to_dict.return_value = {}
        self.repo.add_file.return_value = created
        self.plugins = plugins

    def _facade(self, tmp_path):
        file_service = Mock()
        file_service.get_full_path.side_effect = lambda rel: str(tmp_path / rel)
        return GenerationHistoryFacade(
            generation_repo=self.repo,
            file_service=file_service,
            plugin_registry=self.plugins,
            run_report_repository=Mock(),
        )

    @staticmethod
    def _upload(filename, content_type, content):
        upload = MagicMock()
        upload.filename = filename
        upload.content_type = content_type
        upload.read = AsyncMock(return_value=content)
        return upload

    @pytest.mark.asyncio
    @pytest.mark.parametrize("filename,content_type,content", [
        ("evil.svg", "image/svg+xml", SVG),
        ("evil.svg", "image/png", _png()),
        ("evil.png", "image/png", SVG),
        ("evil.png", "image/png", b"\xef\xbb\xbf\n" + SVG),
        ("evil.png", "image/png", SVG.decode().encode("utf-16-le")),
        ("evil.html", "image/png", _png()),
    ])
    async def test_active_content_is_refused(self, tmp_path, filename, content_type, content):
        with pytest.raises(UploadFailedException):
            await self._facade(tmp_path).upload_generations(
                [self._upload(filename, content_type, content)], [], "user-1"
            )

        self.repo.add_file.assert_not_called()
        self.repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_active_file_is_dropped_but_a_real_png_beside_it_is_kept(self, tmp_path):
        result = await self._facade(tmp_path).upload_generations(
            [
                self._upload("evil.svg", "image/svg+xml", SVG),
                self._upload("photo.png", "image/png", _png()),
            ],
            [],
            "user-1",
        )

        assert len(result["files"]) == 1
        assert self.repo.add_file.call_count == 1
        assert self.repo.add_file.call_args[0][1].file_path.endswith(".png")

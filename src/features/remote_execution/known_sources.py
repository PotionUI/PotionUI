from __future__ import annotations

from typing import Any, Iterator, Optional

from src.features.models.recommendations import Recommendation, size_text_agrees
from src.features.presets.mode_fields import field_recommendations, model_fields


class KnownDownloadSources:
    def __init__(self, preset_loader: Any) -> None:
        self._presets = preset_loader

    def url_for(self, sha256: Optional[str], size_bytes: Optional[int]) -> Optional[str]:
        if not sha256:
            return None
        wanted = sha256.lower()
        for rec in self._recommendations():
            if rec.link and rec.sha256 == wanted and self._size_agrees(rec, size_bytes):
                return rec.link
        return None

    def _recommendations(self) -> Iterator[Recommendation]:
        for preset in self._presets.all():
            for mode in (preset.modes or {}).values():
                for spec in model_fields(mode).values():
                    yield from field_recommendations(spec)

    @staticmethod
    def _size_agrees(rec: Recommendation, size_bytes: Optional[int]) -> bool:
        if size_bytes is None:
            return True
        if rec.size_bytes is not None:
            return rec.size_bytes == size_bytes
        return size_text_agrees(rec.size, size_bytes)

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import aiohttp

from src.features.downloads.utils import extract_filename_from_url
from src.features.model_packages.records import LINK_KIND, MODE_KIND, MODEL_KIND, ModelPackage, normalize_item
from src.features.recipes.variants import choose_variant
from src.platform.http.tls import aiohttp_connector
from src.platform.observability.logger import logger
from src.platform.runtime.gpu_profile import build_gpu_profile

GPU_CLASSES_GB = (24, 48)
_ADA_CAPABILITY = (8, 9)
_LINK_TTL_SECONDS = 3600.0
_LINK_FAILURE_TTL_SECONDS = 60.0

FileKey = Tuple[str, str]
FileSize = Tuple[FileKey, Optional[int]]
UsedBy = Callable[[str], List[Dict[str, Any]]]


def _default_session() -> Any:
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8, connect=5), connector=aiohttp_connector())


def _class_key(vram_gb: int) -> str:
    return str(vram_gb)


def _tally(files: List[FileSize]) -> Dict[str, Any]:
    unique: Dict[FileKey, Optional[int]] = {}
    for key, size in files:
        if key not in unique or (unique[key] is None and size is not None):
            unique[key] = size
    known = [size for size in unique.values() if size is not None]
    return {
        "size_bytes": sum(known) if known else None,
        "files": len(unique),
        "complete": len(known) == len(unique),
    }


class PackageSizeManager:
    def __init__(
        self,
        mode_planner: Any,
        model_repository: Any,
        used_by: UsedBy,
        session_factory: Callable[[], Any] = _default_session,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._planner = mode_planner
        self._models = model_repository
        self._used_by = used_by
        self._session_factory = session_factory
        self._clock = clock
        self._links: Dict[str, Tuple[float, Optional[int]]] = {}

    async def sizes(self, packages: List[ModelPackage]) -> Dict[str, Dict[str, Any]]:
        urls = list(dict.fromkeys(
            item["url"] for package in packages for item in package.items if item.get("kind") == LINK_KIND
        ))
        link_sizes = await self._link_sizes(urls)
        result: Dict[str, Dict[str, Any]] = {}
        for package in packages:
            result[package.id] = await asyncio.to_thread(self._package_sizes, package, link_sizes)
        return result

    async def summary(self, package: ModelPackage) -> Dict[str, Any]:
        sizes = (await self.sizes([package]))[package.id]
        return {**sizes, "used_by": self._used_by(package.id)}

    def _package_sizes(self, package: ModelPackage, link_sizes: Dict[str, Optional[int]]) -> Dict[str, Any]:
        classes = {_class_key(vram): [] for vram in GPU_CLASSES_GB}
        items: List[Dict[str, Any]] = []
        for item in package.items:
            per_class = self._item_files(item, link_sizes)
            for key, files in per_class.items():
                classes[key].extend(files)
            items.append(self._item_view(per_class))
        by_gpu = {key: _tally(files) for key, files in classes.items()}
        largest = max(by_gpu.values(), key=lambda entry: entry["size_bytes"] or 0)
        return {
            "size_bytes": largest["size_bytes"],
            "files": largest["files"],
            "complete": all(entry["complete"] for entry in by_gpu.values()),
            "by_gpu": by_gpu,
            "item_sizes": items,
        }

    @staticmethod
    def _item_view(per_class: Dict[str, List[FileSize]]) -> Dict[str, Any]:
        by_gpu = {key: _tally(files) for key, files in per_class.items()}
        largest = max(by_gpu.values(), key=lambda entry: entry["size_bytes"] or 0)
        return {
            "size_bytes": largest["size_bytes"],
            "files": largest["files"],
            "complete": all(entry["complete"] for entry in by_gpu.values()),
            "by_gpu": {key: entry["size_bytes"] for key, entry in by_gpu.items()},
        }

    def _item_files(self, item: Dict[str, Any], link_sizes: Dict[str, Optional[int]]) -> Dict[str, List[FileSize]]:
        kind = item.get("kind")
        if kind == MODE_KIND:
            return {_class_key(vram): self._mode_files(item, vram) for vram in GPU_CLASSES_GB}
        if kind == MODEL_KIND:
            files = [self._model_file(item)]
        elif kind == LINK_KIND:
            files = [self._link_file(item, link_sizes)]
        else:
            files = []
        return {_class_key(vram): list(files) for vram in GPU_CLASSES_GB}

    def _mode_files(self, item: Dict[str, Any], vram_gb: int) -> List[FileSize]:
        modes = normalize_item(item)["modes"]
        try:
            plan = self._planner.slot_plan(item["preset_id"], modes)
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Sizing preset '{item.get('preset_id')}' failed: {exc}")
            return []
        if plan is None:
            return []
        gpu = build_gpu_profile(_ADA_CAPABILITY, float(vram_gb))
        slot_ids: List[str] = []
        for mode_id in modes:
            mode = plan.modes.get(mode_id)
            if mode is None:
                continue
            slot_ids.extend(mode.slot_ids)
            for group in mode.any_of:
                downloadable = [slot_id for slot_id in group if not plan.slots[slot_id].manual]
                if downloadable:
                    slot_ids.append(downloadable[0])
        files: List[FileSize] = []
        for slot_id in dict.fromkeys(slot_ids):
            slot = plan.slots[slot_id]
            if slot.manual:
                continue
            resolved = slot.artifact.resolve(choose_variant(slot.artifact, gpu).variant_id)
            files.append(((resolved.model_type or "", resolved.filename.lower()), resolved.size_bytes))
        return files

    def _model_file(self, item: Dict[str, Any]) -> FileSize:
        model_id = item["model_id"]
        try:
            model = self._models.get_by_id(model_id, include_providers=False, include_tags=False)
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Sizing model '{model_id}' failed: {exc}")
            model = None
        if model is None:
            return (("model", model_id), None)
        size = getattr(model, "file_size", None)
        key = (getattr(model, "model_type", None) or "", (getattr(model, "filename", None) or model_id).lower())
        return (key, size if isinstance(size, int) and size > 0 else None)

    @staticmethod
    def _link_file(item: Dict[str, Any], link_sizes: Dict[str, Optional[int]]) -> FileSize:
        url = item["url"]
        name = item.get("filename") or extract_filename_from_url(url)
        key = (item.get("model_type") or "", name.lower()) if name else ("url", url)
        return (key, link_sizes.get(url))

    async def _link_sizes(self, urls: List[str]) -> Dict[str, Optional[int]]:
        if not urls:
            return {}
        now = self._clock()
        sizes: Dict[str, Optional[int]] = {}
        pending: List[str] = []
        for url in urls:
            cached = self._links.get(url)
            if cached is not None and cached[0] > now:
                sizes[url] = cached[1]
            else:
                pending.append(url)
        if pending:
            async with self._session_factory() as session:
                found = await asyncio.gather(*(self._head_size(session, url) for url in pending))
            expiry_base = self._clock()
            for url, size in zip(pending, found):
                ttl = _LINK_TTL_SECONDS if size is not None else _LINK_FAILURE_TTL_SECONDS
                self._links[url] = (expiry_base + ttl, size)
                sizes[url] = size
        return sizes

    @staticmethod
    async def _head_size(session: Any, url: str) -> Optional[int]:
        try:
            async with session.head(url, allow_redirects=True) as response:
                if response.status >= 400:
                    return None
                raw = response.headers.get("Content-Length")
                size = int(raw) if raw else 0
                return size if size > 0 else None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Reading the size of {url} failed: {exc}")
            return None

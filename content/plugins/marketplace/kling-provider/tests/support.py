from pathlib import Path
from typing import List

from PIL import Image

from src.plugin_api.cloud import CloudHttp, CloudRequest, LocalMedia
from src.plugin_api.cloud_testing import FakeClock

from backend.config import KlingConfig
from backend.provider import KlingProvider

from .fixtures import KEY


def build(fixture, **config):
    settings = {"id": "kling-1", "name": "Kling", "api_key": KEY, "base_url": fixture.api_url, **config}
    cfg = KlingConfig(**settings)
    http = CloudHttp(
        KlingProvider.api_base_url(cfg),
        auth_headers=KlingProvider.auth_headers(cfg),
        timeout_s=10,
        clock=FakeClock(),
        allow_private_targets=True,
    )
    return KlingProvider(cfg, http), http


async def spec_of(provider, model_id):
    return next(spec for spec in await provider.discover() if spec.provider_model_id == model_id)


async def request_for(provider, model_id="kling-4.0", task="txt2video", **fields):
    fields.setdefault("prompt", "a lighthouse at dusk")
    return CloudRequest(model=await spec_of(provider, model_id), task=task, client_reference="gen-1", **fields)


def pictures(tmp_path: Path, count: int, size=(400, 320), suffix=".png") -> List[LocalMedia]:
    media = []
    for index in range(count):
        path = tmp_path / f"pic-{size[0]}x{size[1]}-{index}{suffix}"
        Image.new("RGB", size, (index * 20 % 255, 80, 160)).save(path)
        media.append(LocalMedia(path, "image/png" if suffix == ".png" else "image/jpeg", path.stat().st_size))
    return media


def submits(fixture):
    return [r for r in fixture.requests if r["method"] == "POST"]


def polls(fixture):
    return [r for r in fixture.requests if r["path"] == "/tasks"]


async def drive(provider, job, limit=10):
    status = None
    for _ in range(limit):
        status = await provider.poll(job)
        if status.state in ("succeeded", "failed", "cancelled", "expired"):
            return status
    return status

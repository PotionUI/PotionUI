import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, List, Mapping, Optional, Set, Tuple

from src.plugin_api.cloud import (
    CloudBackendConfig,
    CloudError,
    CloudHealth,
    CloudJob,
    CloudHttp,
    CloudModelSpec,
    CloudProvider,
    CloudRequest,
    CloudStatus,
    load_catalog_file,
    valid_specs,
)

from .catalog import CATALOG_FILE, catalog_specs
from .config import DEFAULT_BASE_URL, KlingConfig
from .errors import UNREADABLE_MESSAGE, BRAND, body_code, body_message, error_for_code
from .mapping import build_request
from .result import QUEUED_POLL_SECONDS, created_id, parse_task

PROBE_WINDOW_MS = 30 * 24 * 3600 * 1000
TIMEOUT_MESSAGE = "Kling did not finish in time. It may still finish this job and bill it."
STOPPED_MESSAGE = "Stopped waiting. Kling may still finish this job and bill it."
REDACTED = "[redacted]"

DATA_NOTICE = (
    "Your prompts, any pictures you add and the settings you choose are sent to Kling AI (klingai.com), which runs "
    "the Kling models, from servers in Singapore. Kling keeps a finished video or picture for 30 days; PotionUI "
    "downloads it straight away and does not rely on Kling to keep it. No user name, email or user id is sent."
)


class KlingProvider(CloudProvider):
    key: ClassVar[str] = "kling"
    label: ClassVar[str] = "Kling AI"
    config_class: ClassVar[type[CloudBackendConfig]] = KlingConfig
    data_notice: ClassVar[str] = DATA_NOTICE
    error_brand: ClassVar[str] = BRAND
    credits_hint: ClassVar[str] = "An administrator can add credit or a resource pack in the Kling AI developer console."
    default_base_url: ClassVar[str] = DEFAULT_BASE_URL
    auth_header: ClassVar[Tuple[str, str]] = ("Authorization", "Bearer ")
    catalog_file: ClassVar[Path] = CATALOG_FILE
    max_poll_s: ClassVar[float] = 20.0
    timeout_message: ClassVar[str] = TIMEOUT_MESSAGE

    def __init__(self, config: CloudBackendConfig, http: CloudHttp) -> None:
        super().__init__(config, http)
        self._abandoned: Set[str] = set()

    def _clean(self, error: CloudError) -> CloudError:
        error.detail = self._redact(error.detail)
        error.user_message = self._redact(error.user_message)
        error.args = (error.user_message,)
        return error

    def _redact(self, text: str) -> str:
        key = self.config.api_key
        return text.replace(key, REDACTED) if key else text

    def map_error(self, status: int, headers: Mapping[str, str], body: Any) -> Optional[CloudError]:
        code = body_code(body)
        if code is not None:
            error = error_for_code(code, body_message(body), status, headers, self.credits_hint)
            if error is not None:
                return self._clean(error)
        error = super().map_error(status, headers, body)
        if error is not None:
            error.detail = f"HTTP {status}: {body_message(body)}"
        return error

    def _data(self, payload: Any) -> Any:
        if not isinstance(payload, dict) or "code" not in payload:
            raise CloudError("failed", UNREADABLE_MESSAGE, detail="answer is not a Kling response")
        code = body_code(payload)
        if code is not None:
            error = error_for_code(code, body_message(payload), 200, {}, self.credits_hint)
            raise self._clean(error)
        return payload.get("data")

    async def discover(self) -> List[CloudModelSpec]:
        return valid_specs(catalog_specs(load_catalog_file(self.catalog_file)), "KLING")

    async def submit(self, request: CloudRequest) -> CloudJob:
        path, body = await asyncio.to_thread(build_request, request)
        payload = await self.http.request_json("POST", path, json=body, timeout_s=float(self.config.timeout_seconds))
        job_id = created_id(self._data(payload))
        kind = str(request.model.raw.get("kind") or "video")
        return CloudJob(job_id=job_id, handle={"kind": kind}, poll_after_s=QUEUED_POLL_SECONDS[kind])

    async def poll(self, job: CloudJob) -> CloudStatus:
        if job.job_id in self._abandoned:
            self._abandoned.discard(job.job_id)
            return CloudStatus(state="cancelled", message=STOPPED_MESSAGE)
        payload = await self.http.request_json("GET", "/tasks", params={"task_ids": job.job_id})
        try:
            status = parse_task(self.http, self._data(payload), job.job_id, str(job.handle.get("kind") or "video"))
        except CloudError as error:
            raise self._clean(error) from None
        if status.message:
            status = replace(status, message=self._redact(status.message))
        if status.state in ("succeeded", "failed", "expired"):
            self._abandoned.discard(job.job_id)
        return status

    async def cancel(self, job: CloudJob) -> bool:
        self._abandoned.add(job.job_id)
        return False

    async def probe(self) -> CloudHealth:
        now = int(time.time() * 1000)
        payload = await self.http.request_json(
            "GET", "/account/costs", params={"start_time": now - PROBE_WINDOW_MS, "end_time": now},
        )
        self._data(payload)
        return CloudHealth(ok=True)

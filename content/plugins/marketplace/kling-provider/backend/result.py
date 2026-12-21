from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath
from typing import Any, List, Mapping, Optional
from urllib.parse import urlsplit

from src.plugin_api.cloud import CloudArtifact, CloudCost, CloudError, CloudResult, CloudStatus

from .errors import UNREADABLE_MESSAGE

VIDEO = "video"
IMAGE = "image"
VIDEO_MEDIA_TYPE = "video/mp4"
IMAGE_MEDIA_TYPES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}
DEFAULT_IMAGE_TYPE = "image/png"
QUEUED_POLL_SECONDS = {VIDEO: 10.0, IMAGE: 3.0}
RUNNING_POLL_SECONDS = {VIDEO: 15.0, IMAGE: 5.0}
MODERATION_WORDS = ("risk control", "content security", "sensitive", "moderat", "policy", "violat", "prohibited", "unsafe")
REFUSED_MESSAGE = "Kling's content filter refused this prompt or picture. Try a different prompt or picture."
FAILED_MESSAGE = "Kling reported no reason"


def task_from(data: Any, job_id: str) -> Optional[Mapping[str, Any]]:
    items = data if isinstance(data, list) else [data]
    tasks = [item for item in items if isinstance(item, dict)]
    for task in tasks:
        if str(task.get("id")) == job_id:
            return task
    return None


def created_id(data: Any) -> str:
    task = data[0] if isinstance(data, list) and data else data
    job_id = task.get("id") if isinstance(task, dict) else None
    if isinstance(job_id, int) and not isinstance(job_id, bool):
        job_id = str(job_id)
    if not isinstance(job_id, str) or not job_id:
        raise CloudError("failed", "Kling did not accept the job.", detail="no task id in the answer")
    return job_id


def _image_type(url: str) -> str:
    suffix = PurePosixPath(urlsplit(url).path).suffix.lstrip(".").lower()
    return IMAGE_MEDIA_TYPES.get(suffix, DEFAULT_IMAGE_TYPE)


def artifacts_of(http: Any, task: Mapping[str, Any], kind: str) -> List[CloudArtifact]:
    found: List[CloudArtifact] = []
    for output in task.get("outputs") or []:
        url = output.get("url") if isinstance(output, dict) else None
        wanted = isinstance(output, dict) and str(output.get("type") or kind).lower() == kind
        if not wanted or not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        media_type = VIDEO_MEDIA_TYPE if kind == VIDEO else _image_type(url)
        found.append(CloudArtifact(modality=kind, index=len(found), url=http.resolve(url), media_type=media_type))
    return found


def cost_of(task: Mapping[str, Any]) -> Optional[CloudCost]:
    total = Decimal(0)
    found = False
    for line in task.get("billing") or []:
        if not isinstance(line, dict) or line.get("charge_type") != "cash" or str(line.get("currency") or "").upper() != "USD":
            continue
        try:
            amount = Decimal(str(line.get("amount")))
        except (InvalidOperation, ValueError):
            continue
        if amount.is_finite() and amount >= 0:
            total += amount
            found = True
    if not found:
        return None
    return CloudCost(amount_usd=total, source="provider", detail={"basis": "billing", "charge_type": "cash"})


def failure_message(task: Mapping[str, Any]) -> str:
    return str(task.get("message") or "").strip()[:500] or FAILED_MESSAGE


def parse_task(http: Any, data: Any, job_id: str, kind: str) -> CloudStatus:
    task = task_from(data, job_id)
    if task is None:
        return CloudStatus(state="expired", message=f"Kling no longer knows task {job_id}")
    status = str(task.get("status") or "").strip().lower()
    if status == "succeeded":
        artifacts = artifacts_of(http, task, kind)
        if not artifacts:
            raise CloudError("failed", UNREADABLE_MESSAGE, detail=f"task {job_id} succeeded without a {kind} url")
        return CloudStatus(
            state="succeeded", progress=1.0,
            result=CloudResult(artifacts=tuple(artifacts), cost=cost_of(task), provider_job_id=job_id),
        )
    if status == "failed":
        message = failure_message(task)
        if any(word in message.lower() for word in MODERATION_WORDS):
            raise CloudError("refused", REFUSED_MESSAGE, detail=f"task {job_id} failed: {message}")
        return CloudStatus(state="failed", message=f"Kling reported a failure: {message}")
    if status == "processing":
        return CloudStatus(state="running", poll_after_s=RUNNING_POLL_SECONDS[kind])
    return CloudStatus(state="queued", poll_after_s=QUEUED_POLL_SECONDS[kind])

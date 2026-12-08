from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

from src.features.generation.finished_feed import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    MAX_WAIT_SECONDS,
    FeedBusy,
    FeedCursor,
    FeedCursorError,
)
from src.platform.security.api_scopes import ApiScope, key_scope
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import User

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer


def build_router(container: "AppContainer") -> APIRouter:
    router = APIRouter(prefix="/api/generations", tags=["Generation"])

    @router.get(
        "/finished",
        summary="Poll your finished generations",
        description=(
            "Your generations that finished after a cursor, oldest first. Call without after to get a cursor for "
            "now; call with it to get what finished since, optionally holding the request open for up to wait "
            "seconds. Each response carries the cursor to send next. push=true marks the request as coming from "
            "a push bridge and is refused with 403 push_disabled unless push is on for you."
        ),
        dependencies=[key_scope(ApiScope.READ)],
    )
    async def finished(
        request: Request,
        after: Optional[str] = Query(None),
        wait: float = Query(0, ge=0, le=MAX_WAIT_SECONDS),
        limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
        push: bool = Query(False),
        current_user: User = Depends(get_current_active_user),
    ):
        feed = container.finished_feed
        if push and not feed.push_effective(current_user.id):
            return JSONResponse(
                status_code=403,
                content={"detail": "Push to agent sessions is turned off.", "code": "push_disabled"},
            )
        if after is None:
            cursor = await feed.now_cursor(current_user.id)
            return {"items": [], "cursor": cursor.encode()}
        try:
            start = FeedCursor.decode(after)
        except FeedCursorError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc), "code": "invalid_cursor"})
        try:
            items, cursor = await feed.poll(current_user.id, start, wait, limit, request.is_disconnected)
        except FeedBusy:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many waits are open for this account.", "code": "too_many_waits"},
                headers={"Retry-After": "5"},
            )
        return {"items": items, "cursor": cursor.encode()}

    return router

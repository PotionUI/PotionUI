import functools
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response, WebSocket, WebSocketDisconnect

from . import PLUGIN_ID, PLUGIN_VERSION, core_bridge, crop, events, service
from .core_bridge import ApiScope, User, get_current_active_user
from .errors import StorylineError

logger = logging.getLogger("plugins.storyline")

PREFIX = "/api/plugins/storyline"
SOCKET_PATH = "/ws/plugins/storyline"

router = APIRouter(
    prefix=PREFIX,
    tags=["storyline"],
    dependencies=[core_bridge.key_access(read=ApiScope.READ, write=[ApiScope.MCP, ApiScope.CONTENT])],
)
ws_router = APIRouter()

Payload = Dict[str, Any]


def guarded(handler):
    @functools.wraps(handler)
    def wrapper(*args, **kwargs):
        try:
            return handler(*args, **kwargs)
        except StorylineError as error:
            raise HTTPException(
                status_code=error.status, detail={"success": False, "error": error.code, "message": error.message}
            ) from None

    return wrapper


def caller(user: User = Depends(get_current_active_user)) -> service.Caller:
    return service.caller_from_user(user)


def route(method: str, path: str, **options):
    def decorate(handler):
        return getattr(router, method)(path, **options)(guarded(handler))

    return decorate


@route("get", "/health")
def health(who: service.Caller = Depends(caller)) -> Dict[str, Any]:
    return {"status": "ok", "plugin": PLUGIN_ID, "version": PLUGIN_VERSION}


@route("get", "/storylines")
def list_storylines(who: service.Caller = Depends(caller)):
    return service.list_storylines(who)


@route("post", "/storylines")
def create_storyline(payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.create_storyline(who, payload.get("title"), payload.get("brief"), payload.get("aspect"))


@route("get", "/storylines/{storyline_id}")
def get_storyline(storyline_id: str, who: service.Caller = Depends(caller)):
    return service.get_storyline(who, storyline_id)


@route("patch", "/storylines/{storyline_id}")
def update_storyline(storyline_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.update_storyline(who, storyline_id, payload)


@route("delete", "/storylines/{storyline_id}", status_code=204)
def delete_storyline(storyline_id: str, who: service.Caller = Depends(caller)):
    service.delete_storyline(who, storyline_id)
    return Response(status_code=204)


@route("post", "/storylines/{storyline_id}/blocks")
def add_block(storyline_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.add_block(who, storyline_id, payload)


@route("post", "/storylines/{storyline_id}/blocks/reorder")
def reorder_blocks(storyline_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.reorder_blocks(who, storyline_id, payload.get("block_ids"))


@route("patch", "/blocks/{block_id}")
def update_block(block_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.update_block(who, block_id, payload)


@route("delete", "/blocks/{block_id}", status_code=204)
def remove_block(block_id: str, who: service.Caller = Depends(caller)):
    service.remove_block(who, block_id)
    return Response(status_code=204)


@route("post", "/blocks/{block_id}/approve")
def approve_block(block_id: str, who: service.Caller = Depends(caller)):
    return service.approve_block(who, block_id, True)


@route("post", "/blocks/{block_id}/unapprove")
def unapprove_block(block_id: str, who: service.Caller = Depends(caller)):
    return service.approve_block(who, block_id, False)


@route("post", "/blocks/{block_id}/frames")
def add_frame(block_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.add_frame(who, block_id, payload)


@route("patch", "/frames/{frame_id}")
def update_frame(frame_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.update_frame(who, frame_id, payload)


@route("delete", "/frames/{frame_id}", status_code=204)
def remove_frame(frame_id: str, who: service.Caller = Depends(caller)):
    service.remove_frame(who, frame_id)
    return Response(status_code=204)


@route("post", "/frames/{frame_id}/revisions")
def add_frame_revision(frame_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.add_frame_revision(who, frame_id, payload)


@route("post", "/frames/{frame_id}/current")
def set_frame_current(frame_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.set_frame_current(who, frame_id, payload.get("revision_id"))


@route("post", "/frames/{frame_id}/candidates")
def add_candidates(frame_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.add_candidates(who, frame_id, payload)


@route("post", "/frames/{frame_id}/candidates/pick")
def pick_candidate(frame_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.pick_candidate(who, frame_id, payload.get("revision_id"))


@route("post", "/frames/{frame_id}/candidates/reject")
def reject_candidates(frame_id: str, payload: Payload = Body(default_factory=dict), who: service.Caller = Depends(caller)):
    return service.reject_candidates(who, frame_id, payload)


@route("post", "/storylines/{storyline_id}/clips")
def create_clip(storyline_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.create_clip(who, storyline_id, payload)


@route("patch", "/clips/{clip_id}")
def update_clip(clip_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.update_clip(who, clip_id, payload)


@route("delete", "/clips/{clip_id}", status_code=204)
def remove_clip(clip_id: str, who: service.Caller = Depends(caller)):
    service.remove_clip(who, clip_id)
    return Response(status_code=204)


@route("post", "/clips/{clip_id}/revisions")
def add_clip_revision(clip_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.add_clip_revision(who, clip_id, payload)


@route("post", "/clips/{clip_id}/current")
def set_clip_current(clip_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.set_clip_current(who, clip_id, payload.get("revision_id"))


@route("post", "/clips/{clip_id}/approve")
def approve_clip(clip_id: str, who: service.Caller = Depends(caller)):
    return service.approve_clip(who, clip_id, True)


@route("post", "/clips/{clip_id}/unapprove")
def unapprove_clip(clip_id: str, who: service.Caller = Depends(caller)):
    return service.approve_clip(who, clip_id, False)


@route("post", "/storylines/{storyline_id}/comments")
def add_comment(storyline_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.add_comment(who, storyline_id, payload)


@route("patch", "/comments/{comment_id}")
def edit_comment(comment_id: str, payload: Payload = Body(...), who: service.Caller = Depends(caller)):
    return service.edit_comment(who, comment_id, payload.get("text"))


@route("delete", "/comments/{comment_id}", status_code=204)
def delete_comment(comment_id: str, who: service.Caller = Depends(caller)):
    service.delete_comment(who, comment_id)
    return Response(status_code=204)


@route("post", "/comments/{comment_id}/resolve")
def resolve_comment(comment_id: str, who: service.Caller = Depends(caller)):
    return service.resolve_comment(who, comment_id, True)


@route("post", "/comments/{comment_id}/reopen")
def reopen_comment(comment_id: str, who: service.Caller = Depends(caller)):
    return service.resolve_comment(who, comment_id, False)


@route("get", "/comments/{comment_id}/crop", response_class=Response)
def comment_crop(comment_id: str, who: service.Caller = Depends(caller)):
    return Response(content=crop.comment_crop(who, comment_id), media_type="image/png")


@route("get", "/storylines/{storyline_id}/activity")
def activity(
    storyline_id: str,
    limit: Optional[int] = Query(None, ge=1, le=service.ACTIVITY_LIMIT),
    before: Optional[str] = Query(None),
    who: service.Caller = Depends(caller),
):
    return service.activity(who, storyline_id, limit, before)


@route("get", "/storylines/{storyline_id}/feedback")
def feedback(storyline_id: str, who: service.Caller = Depends(caller)):
    return service.feedback(who, storyline_id)


@ws_router.websocket(SOCKET_PATH, dependencies=[core_bridge.key_scope(ApiScope.READ)])
async def storyline_socket(websocket: WebSocket) -> None:
    user, error = await core_bridge.authenticate_websocket(websocket)
    if user is None:
        await websocket.accept()
        await websocket.close(code=4001, reason=error or "Authentication failed")
        return
    await websocket.accept()
    events.HUB.add(user.id, websocket)
    try:
        while True:
            if await websocket.receive_text() == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.debug("[STORYLINE] Socket closed", exc_info=True)
    finally:
        events.HUB.remove(user.id, websocket)

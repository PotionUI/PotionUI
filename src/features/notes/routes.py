import asyncio
from typing import TYPE_CHECKING, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from src.features.notes.dto import (
    CreateNoteRequest,
    MessageRequest,
    NoteTagItem,
    PatchNoteRequest,
    ReadManyRequest,
)
from src.features.notes.errors import (
    GenerationNotFound,
    LibraryItemNotFound,
    NoteInvalid,
    NoteLimitReached,
    NoteNotFound,
    NoteTagUnknown,
    OutputNotFound,
)
from src.features.notes.manager import NoteManager
from src.platform.http.base_controller import APIResponse, BaseController
from src.platform.security.api_scopes import ApiScope, key_access
from src.platform.security.current_user import get_current_active_user

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer


def _failure(status_code: int, error: str, message: str, **extra) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"success": False, "error": error, "message": message, **extra},
    )


class NoteController(BaseController):
    def __init__(self, manager: NoteManager):
        super().__init__()
        self.manager = manager

    def _guarded(self, call):
        try:
            return call()
        except NoteNotFound:
            raise _failure(404, "note_not_found", "Note not found")
        except OutputNotFound:
            raise _failure(404, "output_not_found", "Output not found")
        except GenerationNotFound:
            raise _failure(404, "generation_not_found", "Generation not found")
        except LibraryItemNotFound:
            raise _failure(404, "library_item_not_found", "Library item not found")
        except NoteTagUnknown as e:
            raise _failure(422, "note_tag_unknown", str(e), keys=e.keys)
        except NoteInvalid as e:
            raise _failure(422, "note_invalid", str(e), field=e.field, reason=e.reason)
        except NoteLimitReached as e:
            raise _failure(409, "note_limit", str(e), limit=e.limit)

    async def _ok(self, call) -> APIResponse:
        return self.success_response(data=await asyncio.to_thread(self._guarded, call))


def build_router(container: "AppContainer") -> APIRouter:
    controller = container.note_controller
    manager = controller.manager
    router = APIRouter(tags=["Notes"], dependencies=[key_access(read=ApiScope.READ, write=ApiScope.CONTENT)])

    @router.get("/api/generations/{generation_id}/notes", response_model=APIResponse, summary="List the notes on a generation's outputs")
    async def generation_notes(
        generation_id: str,
        status: Optional[str] = Query(None, pattern="^(open|resolved)$"),
        tag: Optional[str] = None,
        current_user=Depends(get_current_active_user),
    ):
        return await controller._ok(lambda: manager.for_generation(current_user.id, generation_id, status, tag))

    @router.get("/api/outputs/{output_id}/notes", response_model=APIResponse, summary="List the notes on one output")
    async def output_notes(
        output_id: str,
        status: Optional[str] = Query(None, pattern="^(open|resolved)$"),
        tag: Optional[str] = None,
        current_user=Depends(get_current_active_user),
    ):
        return await controller._ok(lambda: manager.for_output(current_user.id, output_id, status, tag))

    @router.post("/api/outputs/{output_id}/notes", response_model=APIResponse, summary="Add a note to an output")
    async def create_output_note(output_id: str, request: CreateNoteRequest, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.create_for_output(current_user.id, output_id, request.payload()))

    @router.get("/api/library/items/{item_id}/notes", response_model=APIResponse, summary="List the notes on a library item")
    async def library_notes(
        item_id: str,
        status: Optional[str] = Query(None, pattern="^(open|resolved)$"),
        tag: Optional[str] = None,
        current_user=Depends(get_current_active_user),
    ):
        return await controller._ok(lambda: manager.for_library_item(current_user.id, item_id, status, tag))

    @router.post("/api/library/items/{item_id}/notes", response_model=APIResponse, summary="Add a note to a library item")
    async def create_library_note(item_id: str, request: CreateNoteRequest, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.create_for_library_item(current_user.id, item_id, request.payload()))

    @router.get("/api/notes", response_model=APIResponse, summary="List notes, newest activity first")
    async def inbox(
        source: Optional[str] = Query(None, pattern="^(history|library)$"),
        status: Optional[str] = Query(None, pattern="^(open|resolved)$"),
        preset: Optional[str] = None,
        mode: Optional[str] = None,
        tag: Optional[str] = None,
        generation_id: Optional[str] = None,
        has_unread: Optional[bool] = None,
        limit: int = Query(50, ge=1, le=200),
        cursor: Optional[str] = None,
        current_user=Depends(get_current_active_user),
    ):
        return await controller._ok(lambda: manager.inbox(
            current_user.id, source, status, preset, mode, tag, generation_id, has_unread, limit, cursor
        ))

    @router.get("/api/notes/tags", response_model=APIResponse, summary="List the note tags")
    async def list_tags(current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.tags(current_user.id))

    @router.put("/api/notes/tags", response_model=APIResponse, summary="Replace the note tags")
    async def replace_tags(request: List[NoteTagItem], current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.replace_tags(current_user.id, [item.model_dump() for item in request]))

    @router.post("/api/notes/read", response_model=APIResponse, summary="Mark several notes read")
    async def read_many(request: ReadManyRequest, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.mark_read_many(current_user.id, request.note_ids))

    @router.get("/api/notes/{note_id}", response_model=APIResponse, summary="Get one note with its thread")
    async def get_note(note_id: str, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.get(current_user.id, note_id))

    @router.patch("/api/notes/{note_id}", response_model=APIResponse, summary="Edit a note, or resolve or reopen it")
    async def patch_note(note_id: str, request: PatchNoteRequest, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.patch(current_user.id, note_id, request.payload()))

    @router.delete("/api/notes/{note_id}", response_model=APIResponse, summary="Delete a note")
    async def delete_note(note_id: str, current_user=Depends(get_current_active_user)):
        def run():
            manager.delete(current_user.id, note_id)
            return {"deleted": True}
        return await controller._ok(run)

    @router.post("/api/notes/{note_id}/messages", response_model=APIResponse, summary="Reply in a note's thread")
    async def add_message(note_id: str, request: MessageRequest, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.add_message(
            current_user.id, note_id, request.text, request.follow_up_generation_id
        ))

    @router.post("/api/notes/{note_id}/read", response_model=APIResponse, summary="Mark a note's thread read")
    async def read_note(note_id: str, current_user=Depends(get_current_active_user)):
        return await controller._ok(lambda: manager.mark_read(current_user.id, note_id))

    return router

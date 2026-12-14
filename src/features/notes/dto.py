from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class CreateNoteRequest(BaseModel):
    text: Optional[str] = None
    tags: Optional[List[str]] = None
    pin: Optional[Dict[str, Any]] = None
    time: Optional[Dict[str, Any]] = None

    def payload(self) -> Dict[str, Any]:
        return self.model_dump(exclude_unset=True)


class PatchNoteRequest(BaseModel):
    text: Optional[str] = None
    tags: Optional[List[str]] = None
    pin: Optional[Dict[str, Any]] = None
    time: Optional[Dict[str, Any]] = None
    status: Optional[str] = None

    def payload(self) -> Dict[str, Any]:
        return self.model_dump(exclude_unset=True)


class MessageRequest(BaseModel):
    text: Optional[str] = None
    follow_up_generation_id: Optional[str] = None


class ReadManyRequest(BaseModel):
    note_ids: List[str]


class NoteTagItem(BaseModel):
    key: Optional[str] = None
    label: str
    scope: Optional[str] = None

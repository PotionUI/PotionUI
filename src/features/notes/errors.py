from typing import Optional


class NoteError(Exception):
    pass


class NoteNotFound(NoteError):
    pass


class OutputNotFound(NoteError):
    pass


class LibraryItemNotFound(NoteError):
    pass


class NoteInvalid(NoteError):
    def __init__(self, field: str, reason: str, message: Optional[str] = None):
        super().__init__(message or f"{field}: {reason}")
        self.field = field
        self.reason = reason


class NoteTagUnknown(NoteError):
    def __init__(self, keys):
        super().__init__(f"Unknown note tags: {', '.join(keys)}")
        self.keys = list(keys)


class NoteLimitReached(NoteError):
    def __init__(self, limit: int):
        super().__init__(f"An output can hold at most {limit} notes.")
        self.limit = limit


class GenerationNotFound(NoteError):
    pass

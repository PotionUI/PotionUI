"""
Generation domain exceptions.

These exceptions represent business logic errors that can occur
during generation history operations. They allow controllers to map
domain errors to appropriate HTTP responses.
"""


class GenerationException(Exception):
    """Base exception for generation operations."""
    pass


class DuplicateIdempotencyKey(GenerationException):
    pass


class IdempotencyKeyConflict(GenerationException):
    pass


class AdminAuthorityRequired(GenerationException):
    pass


class PresetProcessingError(GenerationException):
    pass


class GenerationNotFoundException(GenerationException):
    """Generation not found in the database."""
    pass


class GenerationDeleteFailedException(GenerationException):
    """Failed to delete generation."""
    pass


class UploadFailedException(GenerationException):
    """Failed to upload files."""
    pass


class InvalidTagException(GenerationException):
    """Invalid tag specified."""
    pass


class InvalidDateFilterException(GenerationException):
    """Invalid date filter format or range."""
    pass


class InvalidGenerationSourceException(GenerationException):
    """A `<field>__origin` submission references a source generation that
    does not exist or does not belong to the submitting user.

    Deliberately not `ValueError` - the controller maps this to a 404, the
    same existence-concealing status `ModelNotFoundException` /
    `ModelAccessDeniedException` get, never a 403 that would confirm the
    referenced id exists."""
    pass


class GenerationBundleImportError(GenerationException):
    """An uploaded generation export bundle is malformed, oversized, or not
    a PotionUI generation envelope. The controller maps this to a 400."""
    pass


class ModeIsEditorError(GenerationException):
    code = "mode_is_editor"
    status_code = 422

    def __init__(self, mode: str):
        super().__init__(
            f"'{mode}' is a mode of the image editor and cannot be started from here. "
            f"Pick a mode of the preset's own Generate page, or run it from the editor."
        )
        self.mode = mode


class BackendPinError(GenerationException):
    def __init__(self, code: str, status_code: int, message: str):
        super().__init__(message)
        self.code = code
        self.status_code = status_code

    @classmethod
    def forbidden(cls) -> "BackendPinError":
        return cls(
            "backend_pin_forbidden",
            403,
            "Choosing a backend is not enabled for your account. Ask an administrator to allow it.",
        )

    @classmethod
    def not_found(cls, pickable_names=None) -> "BackendPinError":
        message = "The selected backend is not available."
        if pickable_names:
            message = f"{message} Pickable backends: {', '.join(pickable_names)}."
        return cls("backend_not_found", 404, message)

    @classmethod
    def ambiguous(cls, name: str) -> "BackendPinError":
        return cls(
            "backend_pin_ambiguous",
            422,
            f"Several backends are named '{name}'. Use the backend id instead.",
        )

    @classmethod
    def unusable(cls, message: str) -> "BackendPinError":
        return cls("backend_pin_unusable", 409, message)

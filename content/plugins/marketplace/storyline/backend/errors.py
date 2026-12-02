from typing import Optional


class StorylineError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def not_found(what: str = "Not found") -> StorylineError:
    return StorylineError(404, "not_found", what)


def invalid(message: str, field: Optional[str] = None) -> StorylineError:
    return StorylineError(422, "validation_error", f"{field}: {message}" if field else message)


def conflict(code: str, message: str) -> StorylineError:
    return StorylineError(409, code, message)


def forbidden(message: str = "You cannot do this") -> StorylineError:
    return StorylineError(403, "forbidden", message)


def agent_not_allowed(action: str) -> StorylineError:
    return StorylineError(403, "agent_not_allowed", f"Only the person reviewing can {action}; an agent cannot")

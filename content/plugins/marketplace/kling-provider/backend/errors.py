from typing import Any, Mapping, Optional

from src.plugin_api.cloud import CloudError, default_error_mapper

BRAND = "Kling"
CONSOLE = "the Kling AI developer console"
UNREADABLE_MESSAGE = "Kling sent an answer that could not be read."

CODE_STATUS = {
    1000: 401, 1001: 401, 1002: 401, 1003: 401, 1004: 401,
    1100: 403, 1101: 402, 1102: 402, 1103: 403,
    1200: 400, 1201: 400, 1202: 404, 1203: 404,
    1300: 403, 1301: 403, 1302: 429, 1303: 429, 1304: 403, 1305: 403,
    5000: 503, 5001: 503, 5002: 503,
}
CODE_MESSAGES = {
    1100: f"Kling reports a problem with this account. An administrator should check it in {CONSOLE}.",
    1101: f"The Kling account has unpaid charges. An administrator can settle them in {CONSOLE}.",
    1102: f"The Kling resource pack is used up or has expired. An administrator can buy another in {CONSOLE}.",
    1103: f"This API key may not use this model. An administrator can check the key's access in {CONSOLE}.",
    1300: "Kling's policy blocked this request. Try a different prompt or picture.",
    1301: "Kling's content filter refused this prompt or picture. Try a different prompt or picture.",
    1304: f"Kling does not accept requests from this server's address. An administrator must allow it in {CONSOLE}.",
    1305: f"Kling does not accept requests from this server's address. An administrator must add it to the key's IP allowlist in {CONSOLE}.",
}
DETAIL_LIMIT = 300


def body_code(body: Any) -> Optional[int]:
    code = body.get("code") if isinstance(body, Mapping) else None
    if isinstance(code, bool) or not isinstance(code, int) or code == 0:
        return None
    return code


def body_message(body: Any) -> str:
    if isinstance(body, Mapping):
        message = body.get("message") or body.get("msg") or body.get("error")
        if message:
            return str(message)[:DETAIL_LIMIT]
    return str(body)[:DETAIL_LIMIT]


def error_for_code(code: int, message: str, http_status: int, headers: Mapping[str, str], credits_hint: str) -> Optional[CloudError]:
    status = CODE_STATUS.get(code)
    if status is None:
        if http_status >= 400:
            return None
        return CloudError("failed", "Kling could not complete the request.", detail=f"HTTP {http_status}, code {code}: {message}"[:DETAIL_LIMIT])
    error = default_error_mapper(status, headers, {"message": message}, BRAND, credits_hint)
    if error is None:
        return None
    if code in CODE_MESSAGES:
        error.user_message = CODE_MESSAGES[code]
        error.args = (error.user_message,)
    error.detail = f"HTTP {http_status}, code {code}: {message}"[:DETAIL_LIMIT]
    return error

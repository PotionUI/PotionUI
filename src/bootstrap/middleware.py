"""HTTP middleware stack for the FastAPI app.

`register_middleware(app)` adds the middleware in a load-bearing order:
Starlette applies them outermost-last, so the registration sequence here
determines the request path. Request metadata is logged either way; DEBUG mode
only raises it from DEBUG to INFO and adds a redacted JSON request body.
"""

import json
import logging
import os
import re
import time
import uuid
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.gzip import GZipResponder

from src.platform.filesystem.active_content import (
    ACTIVE_CONTENT_POLICY,
    is_active_media_type,
    is_script_media_type,
    is_script_or_pdf_media_type,
)
from src.platform.security.current_user import get_auth
from src.platform.security.principal import KEY_PREFIX
from src.platform.security.media_session import (
    media_cookie_headers,
    media_cookie_name,
    partitioned_media_cookie_name,
)
from src.platform.security.redaction import SECRET_MASK, is_secret_key, redact_mapping
from src.platform.security.session_renewal import renewed_token

# Get DEBUG mode from environment variable
DEBUG_MODE = os.getenv('DEBUG', 'false').lower() in ('true', '1', 'yes')


_COMPRESSIBLE_EXACT = frozenset({
    "application/json",
    "application/javascript",
    "application/x-javascript",
    "application/ecmascript",
    "image/svg+xml",
})


def _is_compressible(headers: Headers) -> bool:
    if "content-encoding" in headers or "content-range" in headers:
        return False
    media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type == "text/event-stream":
        return False
    return (
        media_type.startswith("text/")
        or media_type.endswith("+json")
        or media_type in _COMPRESSIBLE_EXACT
    )


class _SelectiveGZipResponder(GZipResponder):
    async def send_with_gzip(self, message):
        if message["type"] == "http.response.start" and not _is_compressible(Headers(raw=message["headers"])):
            self.content_encoding_set = True
            self.initial_message = message
            return
        await super().send_with_gzip(message)


class CompressibleGZipMiddleware:
    def __init__(self, app, minimum_size: int = 1000, compresslevel: int = 6):
        self.app = app
        self.minimum_size = minimum_size
        self.compresslevel = compresslevel

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and "gzip" in Headers(scope=scope).get("Accept-Encoding", ""):
            responder = _SelectiveGZipResponder(self.app, self.minimum_size, compresslevel=self.compresslevel)
            await responder(scope, receive, send)
            return
        await self.app(scope, receive, send)


REFRESHED_TOKEN_HEADER = "X-Refreshed-Token"


class SessionRenewalMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        authorization = Headers(scope=scope).get("authorization", "")
        if authorization[:7].lower() != "bearer " or not authorization[7:].strip():
            await self.app(scope, receive, send)
            return
        token = authorization[7:].strip()
        if token.startswith(KEY_PREFIX):
            await self.app(scope, receive, send)
            return

        async def send_renewed(message):
            if message["type"] == "http.response.start" and message["status"] < 400:
                self._attach_renewal(scope, token, message)
            await send(message)

        await self.app(scope, receive, send_renewed)

    @staticmethod
    def _attach_renewal(scope, token, message) -> None:
        cookie_prefixes = (f"{media_cookie_name()}=", f"{partitioned_media_cookie_name()}=")
        headers = MutableHeaders(scope=message)
        if any(value.startswith(cookie_prefixes) for value in headers.getlist("set-cookie")):
            return
        try:
            codec = get_auth().tokens
        except RuntimeError:
            return
        fresh = renewed_token(codec, token)
        if fresh is None:
            return
        headers[REFRESHED_TOKEN_HEADER] = fresh
        for cookie in media_cookie_headers(Request(scope), fresh):
            headers.append("set-cookie", cookie)


_API_PREFIX = "/api/"

_MEDIA_PREFIX = "/api/media/"

# A plugin's frontend bundle is loaded by `import()` from this route, so its
# scripts stay inline. Every other script or PDF under /api/ is a download.
_PLUGIN_ASSETS = re.compile(r"^/api/plugins/[^/]+/assets/")

_CORP_ENV = "MEDIA_CROSS_ORIGIN_RESOURCE_POLICY"
_CORP_VALUES = ("same-origin", "same-site", "cross-origin")
_CORP_DEFAULT = "same-site"


def media_resource_policy() -> str:
    value = os.environ.get(_CORP_ENV, "").strip().lower()
    return value if value in _CORP_VALUES else _CORP_DEFAULT


class ApiContentHeadersMiddleware:
    def __init__(self, app):
        self.app = app
        self.resource_policy = media_resource_policy()

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope["type"] == "http" else ""
        if not path.startswith(_API_PREFIX):
            await self.app(scope, receive, send)
            return

        async def send_hardened(message):
            if message["type"] == "http.response.start":
                harden_api_response_headers(message, path, self.resource_policy)
            await send(message)

        await self.app(scope, receive, send_hardened)


def harden_api_response_headers(message, path: str = "", resource_policy: str = _CORP_DEFAULT) -> None:
    message.setdefault("headers", [])
    headers = MutableHeaders(scope=message)
    headers["x-content-type-options"] = "nosniff"
    if path.startswith(_MEDIA_PREFIX):
        headers["cross-origin-resource-policy"] = resource_policy
    content_type = headers.get("content-type")
    script_or_pdf = is_script_or_pdf_media_type(content_type)
    if script_or_pdf and _PLUGIN_ASSETS.match(path) and is_script_media_type(content_type):
        script_or_pdf = False
    if not (is_active_media_type(content_type) or script_or_pdf):
        return
    headers["content-security-policy"] = ACTIVE_CONTENT_POLICY
    kind, _, parameters = headers.get("content-disposition", "").partition(";")
    keep = kind.strip().lower() in ("inline", "attachment") and parameters.strip()
    headers["content-disposition"] = f"attachment;{parameters}" if keep else "attachment"


# Hard cap on how much of a request body we log, in characters.
_MAX_LOGGED_BODY = 2048

_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})

# Every body on these routes is a credential in some shape - a form login, a
# JSON password change, a token exchange - so none of them is ever logged.
_CREDENTIAL_ROUTE_PREFIX = "/api/auth"


def _redact_query_string(query_params) -> str:
    """The query string with credential-shaped values masked.

    `multi_items()` rather than the mapping view: a repeated key must be masked
    in every occurrence, not just the last one that wins.
    """
    return urlencode([
        (key, SECRET_MASK if is_secret_key(key) and value else value)
        for key, value in query_params.multi_items()
    ])


def _body_skip_reason(path: str, content_type: str) -> str | None:
    """Why this body must not be logged, or None if a redacted copy may be.

    Only structured JSON can be masked key by key. A form-encoded or multipart
    body is a flat blob in which `password=` is indistinguishable from any other
    field, so it is described rather than echoed.
    """
    if path == _CREDENTIAL_ROUTE_PREFIX or path.startswith(_CREDENTIAL_ROUTE_PREFIX + "/"):
        return "credential route"
    media_type = content_type.split(";", 1)[0].strip().lower()
    if not media_type:
        return "no content type"
    if media_type == "application/json" or media_type.endswith("+json"):
        return None
    return media_type


# Create request/response logging middleware
class LoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.logger = logging.getLogger("api.requests")

    def _log_metadata(self, message: str) -> None:
        self.logger.log(logging.INFO if DEBUG_MODE else logging.DEBUG, message)

    async def _log_body(self, request: Request, request_id: str) -> None:
        reason = _body_skip_reason(request.url.path, request.headers.get("content-type", ""))
        if reason is not None:
            self.logger.info(f"Request Body [{request_id}]: <redacted: {reason}>")
            return

        try:
            body = await request.body()
        except Exception as e:
            self.logger.warning(f"Failed to read request body [{request_id}]: {str(e)}")
            return
        if not body:
            return

        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # The content type promised JSON and it isn't; nothing here can be
            # masked by key, so describe it instead of echoing it.
            self.logger.info(f"Request Body [{request_id}]: <redacted: malformed JSON>")
            return

        redacted = json.dumps(redact_mapping(parsed))
        if len(redacted) > _MAX_LOGGED_BODY:
            redacted = redacted[:_MAX_LOGGED_BODY] + "... (truncated)"
        self.logger.info(f"Request Body [{request_id}]: {redacted}")

    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        request_id = str(uuid.uuid4())
        request_method = request.method
        request_path = request.url.path
        client_host = request.client.host if request.client else "unknown"
        content_type = request.headers.get("content-type", "-")
        content_length = request.headers.get("content-length", "-")

        self._log_metadata(
            f"Request [{request_id}]: {request_method} {request_path} from {client_host}"
            f" - query={_redact_query_string(request.query_params)}"
            f" content-type={content_type} content-length={content_length}"
        )

        if DEBUG_MODE and request_method in _BODY_METHODS:
            await self._log_body(request, request_id)

        # Process request
        try:
            response = await call_next(request)

            # Calculate processing time
            process_time = time.time() - start_time

            self._log_metadata(
                f"Response [{request_id}]: {response.status_code} - Completed in {process_time:.4f}s"
            )

            return response
        except Exception as e:
            # ALWAYS log exceptions regardless of DEBUG mode
            process_time = time.time() - start_time
            self.logger.error(
                f"Error [{request_id}]: {request_method} {request_path} - {str(e)}"
                f" - Failed after {process_time:.4f}s"
            )
            raise


def register_middleware(app: FastAPI) -> None:
    """Add the middleware stack to `app`, preserving the original order."""
    # Add middleware for better performance and concurrency
    app.add_middleware(CompressibleGZipMiddleware, minimum_size=1000)

    # Add CORS middleware for frontend
    _default_origins = ["http://localhost:3005", "http://127.0.0.1:3005", "http://localhost:26731", "http://127.0.0.1:26731"]
    _allowed_origins = os.environ.get("ALLOWED_ORIGINS", "").split(",") if os.environ.get("ALLOWED_ORIGINS") else _default_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REFRESHED_TOKEN_HEADER],
    )
    app.add_middleware(SessionRenewalMiddleware)
    app.add_middleware(ApiContentHeadersMiddleware)

    # Add logging middleware
    app.add_middleware(LoggingMiddleware)

"""Request boundaries for the local HTMX dashboard."""

import base64
import hmac
import re

from fastapi import Request
from fastapi.responses import PlainTextResponse

LOOPBACK = {"localhost", "127.0.0.1", "::1"}
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


async def check_request(request: Request, call_next):
    settings = request.app.state.storage.settings
    authority = request.headers.get("host", "").lower()
    parsed = re.fullmatch(r"([a-z0-9.-]+|\[[0-9a-f:]+\])(?::[0-9]{1,5})?", authority)
    host = parsed[1].strip("[]") if parsed else ""
    if not host or host not in LOOPBACK.union(settings.dashboard_hosts):
        return PlainTextResponse("Untrusted dashboard host", status_code=400)

    local = host in LOOPBACK and request.client and request.client.host in LOOPBACK
    if not local and request.url.scheme != "https":
        return PlainTextResponse("Remote dashboard access requires HTTPS", 403)

    password = settings.dashboard_password
    if password and password.get_secret_value():
        expected = base64.b64encode(("memory:" + password.get_secret_value()).encode())
        supplied = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(b"Basic " + expected, supplied):
            return PlainTextResponse(
                "Authentication required", 401, headers={"WWW-Authenticate": 'Basic realm="Memory"'}
            )
    elif not local:
        return PlainTextResponse("Remote dashboard access requires authentication", 403)

    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        # HTMX's custom header forces cross-origin scripts to preflight.
        origin = request.headers.get("origin")
        if (
            request.headers.get("hx-request") != "true"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or (origin is not None and origin != f"{request.url.scheme}://{authority}")
        ):
            return PlainTextResponse("Untrusted mutation request", 403)
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    response.headers["Cache-Control"] = "no-store"
    return response

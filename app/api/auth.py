from hashlib import sha256
from hmac import compare_digest
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadData, URLSafeTimedSerializer

router = APIRouter(prefix="/chat/session", include_in_schema=False)
bearer = HTTPBearer(auto_error=False)
BearerCredentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
SESSION_COOKIE = "confluence_rag_chat_session"
SESSION_PATH = "/api/v1/chat"
SESSION_MAX_AGE = 12 * 60 * 60


def _session_signer(request: Request, key: str) -> URLSafeTimedSerializer:
    secret = request.app.state.settings.session_secret
    salt = "confluence-rag-web-session-v1"
    if secret is not None:
        # При смене API-ключа старые сессии его владельца перестают действовать.
        salt += "-" + sha256(key.encode("ascii")).hexdigest()
        key = secret.get_secret_value()
    return URLSafeTimedSerializer(
        key, salt=salt, signer_kwargs={"digest_method": sha256, "key_derivation": "hmac"},
    )


def _secure_cookie(request: Request) -> bool:
    return request.app.state.settings.app_env == "production" or request.url.scheme == "https"


def _unauthorized(request: Request) -> HTTPException:
    request.state.error_code = "unauthorized"
    return HTTPException(
        401, detail={"code": "unauthorized", "message": "Требуется действующий API-ключ."},
        headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
    )


def require_api_key(request: Request, credentials: BearerCredentials) -> str:
    if credentials and credentials.credentials.isascii():
        for owner, key in request.app.state.settings.chat_api_keys.items():
            if compare_digest(credentials.credentials, key.get_secret_value()):
                return owner
    raise _unauthorized(request)


def require_chat_owner(request: Request, credentials: BearerCredentials) -> str:
    if "authorization" in request.headers:
        return require_api_key(request, credentials)
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        for owner, key in request.app.state.settings.chat_api_keys.items():
            try:
                signer = _session_signer(request, key.get_secret_value())
                if signer.loads(token, max_age=SESSION_MAX_AGE) == owner:
                    return owner
            except BadData:
                continue
    raise _unauthorized(request)


@router.post("", status_code=204, response_class=Response)
def start_web_session(request: Request, owner: Annotated[str, Depends(require_api_key)]) -> Response:
    key = request.app.state.settings.chat_api_keys[owner].get_secret_value()
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.set_cookie(
        SESSION_COOKIE, _session_signer(request, key).dumps(owner), path=SESSION_PATH,
        httponly=True, samesite="strict", secure=_secure_cookie(request),
    )
    return response


@router.delete("", status_code=204, response_class=Response)
def end_web_session(request: Request) -> Response:
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(
        SESSION_COOKIE, path=SESSION_PATH, httponly=True, samesite="strict", secure=_secure_cookie(request),
    )
    return response

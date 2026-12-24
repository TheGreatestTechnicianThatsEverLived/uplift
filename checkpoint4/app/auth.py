from datetime import datetime, timedelta, timezone
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings
from app.schemas import LoginRequest, TokenResponse


ALGORITHM = "HS256"
ISSUER = "retailhero-uplift"
bearer = HTTPBearer(auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def issue_token(credentials: LoginRequest, settings: Settings) -> TokenResponse:
    username_matches = compare_digest(credentials.username.encode(), settings.api_username.encode())
    password_matches = compare_digest(
        credentials.password.get_secret_value().encode(), settings.api_password.get_secret_value().encode()
    )
    if not (username_matches and password_matches):
        raise unauthorized("Invalid credentials")

    now = datetime.now(timezone.utc)
    lifetime = timedelta(minutes=settings.jwt_ttl_minutes)
    token = jwt.encode(
        {"sub": settings.api_username, "iss": ISSUER, "iat": now, "exp": now + lifetime},
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    return TokenResponse(access_token=token, expires_in=int(lifetime.total_seconds()))


def require_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    if credentials is None:
        raise unauthorized("Bearer token required")
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            options={"require": ["sub", "exp", "iat", "iss"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized("Invalid or expired token") from exc
    if claims["sub"] != settings.api_username:
        raise unauthorized("Unknown user")
    return claims["sub"]

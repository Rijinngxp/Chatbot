"""Who is calling the API: resolves the "Authorization: Bearer <token>" header to a logged-in account."""
from typing import Annotated

from fastapi import Depends, Header, HTTPException

from .config import get_settings
from .users import get_session


def bearer_token(authorization: str | None) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def current_user(authorization: Annotated[str | None, Header()] = None) -> dict | None:
    """The logged-in {"email", "user_id"}; None when login is disabled (ENABLE_AUTH=false). 401 otherwise."""
    if not get_settings().enable_auth:
        return None
    user = get_session(bearer_token(authorization))
    if not user:
        raise HTTPException(401, "Please log in.", headers={"WWW-Authenticate": "Bearer"})
    return user


CurrentUser = Annotated[dict | None, Depends(current_user)]
require_login = Depends(current_user)  # for routers whose endpoints don't need the user itself

"""Log in, create an account, log out. Accounts live in backend/data/users.json (shared with the Streamlit app)."""
import asyncio
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException

from ..auth import CurrentUser, bearer_token
from ..config import get_settings
from ..schemas import AuthRequest, AuthResponse, UserInfo
from ..users import AuthError, create_account, create_session, end_session, login

router = APIRouter(prefix="/api/auth", tags=["auth"])


async def _start_session(user: dict) -> AuthResponse:
    token = await asyncio.to_thread(create_session, user, get_settings().session_days)
    return AuthResponse(token=token, user=UserInfo(email=user["email"]))


@router.post("/signup", response_model=AuthResponse, summary="Create an account and log in")
async def signup(req: AuthRequest) -> AuthResponse:
    try:
        user = await asyncio.to_thread(create_account, req.email, req.password)
    except AuthError as exc:
        raise HTTPException(400, str(exc)) from exc
    return await _start_session(user)


@router.post("/login", response_model=AuthResponse, summary="Log in with email and password")
async def log_in(req: AuthRequest) -> AuthResponse:
    try:
        user = await asyncio.to_thread(login, req.email, req.password)  # PBKDF2 is slow on purpose
    except AuthError as exc:
        raise HTTPException(401, str(exc)) from exc
    return await _start_session(user)


@router.post("/logout", summary="Log out: the session token stops working immediately")
async def log_out(authorization: Annotated[str | None, Header()] = None) -> dict:
    token = bearer_token(authorization)
    if token:
        await asyncio.to_thread(end_session, token)
    return {"ok": True}


@router.get("/me", response_model=UserInfo, summary="The logged-in account")
async def me(user: CurrentUser) -> UserInfo:
    return UserInfo(email=user["email"] if user else "guest")

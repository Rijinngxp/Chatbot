"""Inspect or erase what the assistant remembers about a user (Supermemory)."""
import logging
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException

from .. import memory
from ..auth import CurrentUser
from ..config import get_settings
from ..schemas import ID_PATTERN, ForgetResponse, MemoryResponse

router = APIRouter(prefix="/api/memory", tags=["memory"])
log = logging.getLogger("chatbot")

# With login on (ENABLE_AUTH=true) memory belongs to the logged-in account. With login off, the browser's
# anonymous id (X-User-Id) is used instead — anyone who knows it can read or erase that memory.
BrowserId = Annotated[str | None, Header(alias="X-User-Id", pattern=ID_PATTERN)]


def _owner(user: dict | None, browser_id: str | None) -> str:
    if user:
        return user["user_id"]
    if browser_id:
        return browser_id
    raise HTTPException(400, "Missing X-User-Id header")


def _require_memory() -> None:
    if not get_settings().memory_available:
        raise HTTPException(400, "Memory is disabled (ENABLE_MEMORY / SUPERMEMORY_API_KEY)")


@router.get("", response_model=MemoryResponse, summary="Everything the assistant remembers about this user")
async def get_memory(user: CurrentUser, browser_id: BrowserId = None) -> MemoryResponse:
    _require_memory()
    try:
        return MemoryResponse(memories=await memory.profile(_owner(user, browser_id)))
    except Exception as exc:
        log.exception("reading memory failed")
        raise HTTPException(502, f"Supermemory error: {exc}") from exc


@router.delete("", response_model=ForgetResponse, summary="Forget everything about this user")
async def forget_memory(user: CurrentUser, browser_id: BrowserId = None) -> ForgetResponse:
    _require_memory()
    try:
        return ForgetResponse(deleted_memories=await memory.forget(_owner(user, browser_id)))
    except Exception as exc:
        log.exception("forgetting memory failed")
        raise HTTPException(502, f"Supermemory error: {exc}") from exc

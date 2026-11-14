"""Simple email + password accounts stored in a JSON file (USERS_FILE, default backend/data/users.json).

Passwords are never stored: each account keeps a random salt and a PBKDF2-SHA256 hash. Every account gets a
permanent user id, which scopes that person's long-term memory (their own Supermemory namespace).

A JSON file suits a demo or a small team on one server; use a real database for anything bigger.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import BACKEND_DIR

USERS_FILE = Path(os.environ.get("USERS_FILE") or BACKEND_DIR / "data" / "users.json")
PBKDF2_ITERATIONS = 310_000
MIN_PASSWORD_LENGTH = 8
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_lock = threading.Lock()


class AuthError(ValueError):
    """A sign-up or login problem that can be shown to the user."""


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ITERATIONS).hex()


def _load() -> dict:
    if not USERS_FILE.exists():
        return {}
    return json.loads(USERS_FILE.read_text(encoding="utf-8") or "{}")


def _save(users: dict) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, indent=2), encoding="utf-8")
    tmp.replace(USERS_FILE)  # atomic: a crash mid-write never leaves a half-written file


def create_account(email: str, password: str) -> dict:
    """Register a new account. Returns {"email", "user_id"}."""
    email = email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    with _lock:
        users = _load()
        if email in users:
            raise AuthError("An account with this email already exists. Log in instead.")
        salt = secrets.token_hex(16)
        users[email] = {
            "user_id": uuid.uuid4().hex,
            "salt": salt,
            "password_hash": _hash(password, salt),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _save(users)
    return {"email": email, "user_id": users[email]["user_id"]}


def login(email: str, password: str) -> dict:
    """Check the credentials. Returns {"email", "user_id"}."""
    email = email.strip().lower()
    with _lock:
        user = _load().get(email)
    # Same message for unknown email and wrong password, so emails can't be probed.
    if not user or not hmac.compare_digest(user["password_hash"], _hash(password, user["salt"])):
        raise AuthError("Incorrect email or password.")
    return {"email": email, "user_id": user["user_id"]}

"""Login opcional de un único usuario administrador.

El usuario se guarda en la colección `users` de Mongo con PBKDF2-SHA256. Si
Mongo no está disponible (desarrollo/tests), se usa un almacén en memoria con
las mismas credenciales para que el login no bloquee el resto de la app.
"""

import base64
import hashlib
import logging
import secrets
import time
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from ..config import settings
from ..db import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

_ITERATIONS = 210_000
_MEM_USERS: dict[str, dict[str, Any]] = {}
_MEM_SESSIONS: dict[str, dict[str, Any]] = {}


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class UserOut(BaseModel):
    username: str
    role: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii")


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return f"pbkdf2_sha256${_ITERATIONS}${_b64(salt)}${_b64(digest)}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_b64, digest_b64 = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(digest_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
        return secrets.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _seed_memory_admin() -> None:
    username = settings.AUTH_ADMIN_USER
    if username in _MEM_USERS:
        return
    _MEM_USERS[username] = {
        "username": username,
        "role": "admin",
        "password_hash": _hash_password(settings.AUTH_ADMIN_PASSWORD),
        "created_at": time.time(),
    }


async def ensure_admin_user() -> None:
    """Crea el usuario admin en Mongo si no existe (idempotente)."""
    _seed_memory_admin()
    db = get_db()
    if db is None:
        return
    try:
        existing = await db["users"].find_one({"username": settings.AUTH_ADMIN_USER})
        if existing is None:
            await db["users"].insert_one(dict(_MEM_USERS[settings.AUTH_ADMIN_USER]))
            logger.info("Usuario admin creado en Mongo")
    except Exception:
        logger.warning(
            "Mongo no respondió al crear el usuario admin; se usará memoria",
            exc_info=True,
        )


async def _find_user(username: str) -> dict[str, Any] | None:
    _seed_memory_admin()
    db = get_db()
    if db is not None:
        try:
            doc = await db["users"].find_one({"username": username})
            if doc:
                return doc
        except Exception:
            logger.warning("Mongo no respondió al buscar usuario", exc_info=True)
    return _MEM_USERS.get(username)


async def _save_session(token_hash: str, username: str, role: str, expires_at: float) -> None:
    doc = {
        "token_hash": token_hash,
        "username": username,
        "role": role,
        "expires_at": expires_at,
        "created_at": time.time(),
    }
    _MEM_SESSIONS[token_hash] = doc
    db = get_db()
    if db is not None:
        try:
            await db["sessions"].replace_one(
                {"token_hash": token_hash}, doc, upsert=True
            )
        except Exception:
            logger.warning("Mongo no respondió al guardar sesión", exc_info=True)


async def _session_user(token: str) -> dict[str, Any] | None:
    if not token:
        return None
    key = _token_hash(token)
    doc = _MEM_SESSIONS.get(key)
    db = get_db()
    if db is not None:
        try:
            doc = await db["sessions"].find_one({"token_hash": key})
        except Exception:
            logger.warning("Mongo no respondió al validar sesión", exc_info=True)
    if not doc or float(doc.get("expires_at", 0)) <= time.time():
        _MEM_SESSIONS.pop(key, None)
        return None
    return doc


async def _delete_session(token: str) -> None:
    key = _token_hash(token)
    _MEM_SESSIONS.pop(key, None)
    db = get_db()
    if db is not None:
        try:
            await db["sessions"].delete_one({"token_hash": key})
        except Exception:
            logger.warning("Mongo no respondió al cerrar sesión", exc_info=True)


def _token_from_header(authorization: str | None) -> str:
    if not authorization:
        return ""
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return ""
    return parts[1].strip()


@router.post("/login", response_model=LoginResponse)
async def login(body: LoginRequest):
    await ensure_admin_user()
    user = await _find_user(body.username.strip())
    if not user or not _verify_password(body.password, user.get("password_hash", "")):
        raise HTTPException(401, "Usuario o contraseña incorrectos")
    ttl = settings.AUTH_TOKEN_TTL_HOURS * 3600
    token = secrets.token_urlsafe(32)
    expires_at = time.time() + ttl
    await _save_session(_token_hash(token), user["username"], user.get("role", "admin"), expires_at)
    return LoginResponse(
        access_token=token,
        expires_in=ttl,
        user=UserOut(username=user["username"], role=user.get("role", "admin")),
    )


@router.get("/me", response_model=UserOut)
async def me(authorization: str | None = Header(default=None)):
    session = await _session_user(_token_from_header(authorization))
    if not session:
        raise HTTPException(401, "Sesión inválida o expirada")
    return UserOut(username=session["username"], role=session.get("role", "admin"))


@router.post("/logout")
async def logout(authorization: str | None = Header(default=None)):
    token = _token_from_header(authorization)
    if token:
        await _delete_session(token)
    return {"ok": True}


async def current_user(authorization: str | None = Header(default=None)) -> UserOut:
    """Dependencia para futuras rutas administrativas autenticadas por token."""
    session = await _session_user(_token_from_header(authorization))
    if not session:
        raise HTTPException(401, "Sesión inválida o expirada")
    return UserOut(username=session["username"], role=session.get("role", "admin"))

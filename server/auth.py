"""
Authentication, JWT handling, HMAC-SHA256 signing, and Fernet envelope encryption
for Nexus Compute Coordinator and Worker Agents.
"""
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, Optional

import jwt
from cryptography.fernet import Fernet
from fastapi import Depends, HTTPException, Header

# Shared cryptographic keys for the demo prototype (can be overridden via env vars on both laptops)
JWT_SECRET = os.environ.get("GPUSHARE_JWT_SECRET", "gpushare-jwt-super-secret-2026-demo-key")
HMAC_SECRET = os.environ.get("GPUSHARE_HMAC_SECRET", "gpushare-task-signing-hmac-key-2026-demo")
# Deterministic 32-byte url-safe base64 key derived from HMAC_SECRET for Fernet AES-128-CBC + HMAC encryption
_FERNET_KEY = os.environ.get(
    "GPUSHARE_FERNET_KEY",
    "Z3B1c2hhcmUtZW5jcnlwdGlvbi1rZXktMjAyNi1kZW1vLXYx=",
)
# Ensure valid 32-byte urlsafe base64 key for Fernet
import base64
FERNET_KEY_B64 = base64.urlsafe_b64encode(hashlib.sha256(_FERNET_KEY.encode()).digest())
fernet = Fernet(FERNET_KEY_B64)

ALLOWED_TASK_TYPES = frozenset({"matmul_chunk", "gradient_step"})


def hash_password(password: str) -> str:
    return hashlib.sha256(f"gpushare_salt:{password}".encode("utf-8")).hexdigest()


def create_jwt(user_id: int, username: str, role: str) -> str:
    payload = {
        "sub": str(user_id),
        "user_id": user_id,
        "username": username,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + 86400 * 7,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def decode_jwt(token: str) -> Dict[str, Any]:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}")


def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    return decode_jwt(token)


def sign_task_payload(task_id: str, task_type: str, payload: Dict[str, Any]) -> str:
    """
    Create an HMAC-SHA256 signature over (task_id, task_type, canonical JSON of payload).
    Workers verify this signature before inspecting or running any task.
    """
    if task_type not in ALLOWED_TASK_TYPES:
        raise ValueError(f"Task type '{task_type}' is not in the security whitelist!")
    canonical = json.dumps(
        {"task_id": task_id, "task_type": task_type, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(HMAC_SECRET.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


def verify_task_signature(
    task_id: str, task_type: str, payload: Dict[str, Any], signature: str
) -> bool:
    if task_type not in ALLOWED_TASK_TYPES:
        return False
    expected = sign_task_payload(task_id, task_type, payload)
    return hmac.compare_digest(expected, signature)


def encrypt_envelope(message_dict: Dict[str, Any]) -> str:
    """Encrypts a JSON message envelope with Fernet (AES-128-CBC + HMAC-SHA256)."""
    raw = json.dumps(message_dict, separators=(",", ":")).encode("utf-8")
    return fernet.encrypt(raw).decode("ascii")


def decrypt_envelope(ciphertext: str) -> Dict[str, Any]:
    """Decrypts and authenticates a Fernet envelope back to a dict."""
    raw = fernet.decrypt(ciphertext.encode("ascii"))
    return json.loads(raw.decode("utf-8"))

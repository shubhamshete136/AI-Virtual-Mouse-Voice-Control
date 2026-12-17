"""
auth.py

Admin authentication for the AI Virtual Mouse & Voice Recognition system.

Rationale: the recommendation from project review was that a hospital or
industrial deployment must restrict who can start/stop the gesture+voice
engine and view the live camera dashboard, rather than leaving it open to
anyone on the local network. This module is intentionally small and
dependency-free (stdlib only) so it can be reviewed line-by-line:

  - Credentials are never stored in plaintext. Each password is hashed
    with PBKDF2-HMAC-SHA256 (100,000 iterations) and a per-user random
    salt, following the same approach recommended by OWASP for local
    credential storage without a full identity provider.
  - Failed logins are rate-limited: after MAX_FAILED_ATTEMPTS in a row,
    the account is locked for LOCKOUT_SECONDS. This blocks naive brute
    forcing without needing an external service.
  - Every login attempt (success or failure) is appended to
    logs/auth_audit.log with a timestamp, username, source, and result,
    so access can be audited after the fact - important for hospital/
    industrial compliance reviews.
  - Session tokens are opaque, random (secrets.token_urlsafe), and
    expire after SESSION_TIMEOUT_SECONDS of issuance; app.py re-checks
    expiry on every request rather than trusting a client-side flag.

This module deliberately does NOT implement its own crypto primitives -
it uses Python's stdlib `hashlib.pbkdf2_hmac` and `secrets`, both audited,
constant-time-safe implementations, rather than a hand-rolled scheme.
"""

import hashlib
import hmac
import json
import os
import secrets
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config", "admin_auth.json")
AUDIT_LOG_PATH = os.path.join(BASE_DIR, "logs", "auth_audit.log")

PBKDF2_ITERATIONS = 100_000
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 60
SESSION_TIMEOUT_SECONDS = 30 * 60  # 30 minutes of inactivity


def _ensure_dirs():
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)


def _log_audit(event, username, source, result, detail=""):
    _ensure_dirs()
    line = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "username": username,
        "source": source,     # "dashboard" | "console"
        "result": result,     # "success" | "failure" | "locked"
        "detail": detail
    }
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:
        # Auditing must never crash the auth flow itself.
        pass


def _hash_password(password: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return dk.hex()


def _load_config():
    if not os.path.exists(CONFIG_PATH):
        return None
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _save_config(cfg):
    _ensure_dirs()
    tmp_path = CONFIG_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp_path, CONFIG_PATH)


def is_configured() -> bool:
    """True once at least one admin account has been created."""
    cfg = _load_config()
    return bool(cfg and cfg.get("users"))


def create_admin(username: str, password: str) -> None:
    """Create (or overwrite) an admin account. Intended for first-run setup
    or an explicit `python auth.py --set-admin` invocation, not for
    runtime self-registration - there is no public "sign up" path."""
    if not username or not password:
        raise ValueError("Username and password must be non-empty.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")

    salt = secrets.token_bytes(16)
    cfg = _load_config() or {"users": {}}
    cfg["users"][username] = {
        "salt": salt.hex(),
        "hash": _hash_password(password, salt),
        "failed_attempts": 0,
        "locked_until": 0
    }
    _save_config(cfg)


def verify(username: str, password: str, source: str = "dashboard") -> bool:
    """Check credentials, applying lockout, and audit-log the attempt."""
    cfg = _load_config()
    if not cfg or username not in cfg.get("users", {}):
        _log_audit("login", username, source, "failure", "unknown user")
        return False

    user = cfg["users"][username]
    now = time.time()

    if user.get("locked_until", 0) > now:
        remaining = int(user["locked_until"] - now)
        _log_audit("login", username, source, "locked", f"{remaining}s remaining")
        return False

    salt = bytes.fromhex(user["salt"])
    candidate = _hash_password(password, salt)

    if hmac.compare_digest(candidate, user["hash"]):
        user["failed_attempts"] = 0
        user["locked_until"] = 0
        _save_config(cfg)
        _log_audit("login", username, source, "success")
        return True

    user["failed_attempts"] = user.get("failed_attempts", 0) + 1
    if user["failed_attempts"] >= MAX_FAILED_ATTEMPTS:
        user["locked_until"] = now + LOCKOUT_SECONDS
        user["failed_attempts"] = 0
        _log_audit("login", username, source, "locked", "max attempts reached")
    else:
        _log_audit("login", username, source, "failure", "bad password")

    _save_config(cfg)
    return False


# ---------------------------------------------------------------------
# Session tokens (used by the Flask dashboard; see app.py)
# ---------------------------------------------------------------------

_sessions = {}  # token -> {"username": ..., "expires": ...}


def create_session(username: str) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = {
        "username": username,
        "expires": time.time() + SESSION_TIMEOUT_SECONDS
    }
    return token


def validate_session(token: str):
    """Returns the username if the token is valid and unexpired, else None.
    Sliding expiry: a valid request pushes the timeout forward."""
    entry = _sessions.get(token)
    if not entry:
        return None
    if entry["expires"] < time.time():
        _sessions.pop(token, None)
        return None
    entry["expires"] = time.time() + SESSION_TIMEOUT_SECONDS
    return entry["username"]


def revoke_session(token: str) -> None:
    _sessions.pop(token, None)


if __name__ == "__main__":
    # Convenience CLI for first-run admin setup:
    #   python auth.py --set-admin
    import argparse
    import getpass

    parser = argparse.ArgumentParser(description="Admin credential setup for AI Virtual Mouse.")
    parser.add_argument("--set-admin", action="store_true", help="Create or reset the admin account.")
    args = parser.parse_args()

    if args.set_admin:
        u = input("New admin username: ").strip()
        p1 = getpass.getpass("New admin password (min 8 chars): ")
        p2 = getpass.getpass("Confirm password: ")
        if p1 != p2:
            print("Passwords do not match. Aborted.")
        else:
            try:
                create_admin(u, p1)
                print(f"Admin account '{u}' created/updated successfully.")
            except ValueError as e:
                print(f"Error: {e}")
    else:
        parser.print_help()

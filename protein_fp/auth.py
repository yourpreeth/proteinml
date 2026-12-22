"""User accounts: sign-up, sign-in, lockout. No external service needed.

- Passwords are never stored; only a salted PBKDF2-HMAC-SHA256 hash (600k iterations).
- 5 wrong passwords for one username -> that username is locked for 10 minutes.
- Accounts live in a SQLite file (env AUTH_DB_PATH, default data/users.db).
- An admin account can be created from the environment / Streamlit secrets
  (ADMIN_USERNAME + ADMIN_PASSWORD). It is re-created at every start, so it survives hosts
  whose disk is wiped on restart (e.g. Streamlit Community Cloud).
"""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .config import ROOT

ITERATIONS = 600_000
MAX_FAILS, LOCK_SECONDS = 5, 600
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(ValueError):
    """Message is safe to show to the user."""


def db_path():
    return Path(os.environ.get("AUTH_DB_PATH") or ROOT / "data" / "users.db")


def _conn(path=None):
    path = Path(path or db_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=10)
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY COLLATE NOCASE, email TEXT, salt BLOB NOT NULL, hash BLOB NOT NULL,
        is_admin INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL)""")
    c.execute("CREATE TABLE IF NOT EXISTS fails (username TEXT COLLATE NOCASE, ts REAL)")
    return c


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


def check_password_rules(password):
    if len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")
    if len(password) > 128:
        raise AuthError("Password must be at most 128 characters.")
    if password.lower() == password or not any(ch.isdigit() for ch in password):
        raise AuthError("Password needs at least one capital letter and one digit.")


def register(username, password, email="", path=None, admin=False):
    username = (username or "").strip()
    email = (email or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("Username must be 3-32 characters: letters, digits, _ . -")
    if email and not EMAIL_RE.match(email):
        raise AuthError("That email address does not look valid.")
    if not admin:
        check_password_rules(password)
    salt = secrets.token_bytes(16)
    try:
        with closing(_conn(path)) as c, c:
            c.execute("INSERT INTO users VALUES (?,?,?,?,?,?)",
                      (username, email, salt, _hash(password, salt), int(admin), time.time()))
    except sqlite3.IntegrityError:
        raise AuthError("That username is already taken.")


def authenticate(username, password, path=None):
    """Returns the canonical username on success, raises AuthError otherwise."""
    username = (username or "").strip()
    now = time.time()
    with closing(_conn(path)) as c, c:
        c.execute("DELETE FROM fails WHERE ts < ?", (now - LOCK_SECONDS,))
        fails = c.execute("SELECT COUNT(*) FROM fails WHERE username=?", (username,)).fetchone()[0]
        if fails >= MAX_FAILS:
            raise AuthError("Too many failed attempts. Try again in 10 minutes.")
        row = c.execute("SELECT username, salt, hash FROM users WHERE username=?", (username,)).fetchone()
        salt = row[1] if row else b"\0" * 16          # hash anyway: same timing for unknown users
        ok = hmac.compare_digest(_hash(password or "", salt), row[2] if row else b"\0" * 32) and row
        if ok:
            c.execute("DELETE FROM fails WHERE username=?", (username,))
        else:
            c.execute("INSERT INTO fails VALUES (?,?)", (username, now))
    # raised outside the `with` so the failure record is committed, not rolled back
    if not ok:
        raise AuthError("Wrong username or password.")
    return row[0]


def ensure_admin(username, password, path=None):
    """Create or reset the admin account from configuration (called at app start)."""
    if not username or not password:
        return
    salt = secrets.token_bytes(16)
    with closing(_conn(path)) as c, c:
        c.execute("DELETE FROM users WHERE username=?", (username,))
        c.execute("INSERT INTO users VALUES (?,?,?,?,1,?)",
                  (username, "", salt, _hash(password, salt), time.time()))


def user_count(path=None):
    with closing(_conn(path)) as c:
        return c.execute("SELECT COUNT(*) FROM users").fetchone()[0]

"""
Authentication module for Careerly.
Uses SQLite (users.db) and bcrypt for password hashing.
"""
from __future__ import annotations

import os
import sqlite3
from typing import Optional

import bcrypt

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db")


def get_connection():
    """Return a connection to the users database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the users table if it does not exist."""
    conn = get_connection()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
    finally:
        conn.close()


def hash_password(password: str) -> str:
    """Generate a random salt and hash the password. Returns hash as string for storage."""
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plain password against a stored hash."""
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except Exception:
        return False


def create_user(first_name: str, last_name: str, username: str, email: str, password: str) -> dict:
    """
    Register a new user. Hashes password and stores in users.db.
    Returns {"success": True, "user_id": id} or {"success": False, "error": "message"}.
    """
    init_db()
    conn = get_connection()
    try:
        cursor = conn.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (username.strip(), email.strip()),
        )
        if cursor.fetchone():
            return {"success": False, "error": "Username or email already exists."}

        password_hash = hash_password(password)
        cursor = conn.execute(
            """INSERT INTO users (first_name, last_name, username, email, password_hash)
               VALUES (?, ?, ?, ?, ?)""",
            (
                first_name.strip(),
                last_name.strip(),
                username.strip(),
                email.strip(),
                password_hash,
            ),
        )
        conn.commit()
        return {"success": True, "user_id": cursor.lastrowid}
    except sqlite3.IntegrityError as e:
        return {"success": False, "error": "Username or email already exists."}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def get_user_by_username(username: str) -> Optional[dict]:
    """Get user row by username. Returns dict with id, first_name, last_name, username, email, password_hash or None."""
    init_db()
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, first_name, last_name, username, email, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> dict:
    """
    Verify username and password. Returns {"success": True, "user": {...}} (without password_hash)
    or {"success": False, "error": "message"}.
    """
    user = get_user_by_username(username)
    if user is None:
        return {"success": False, "error": "Invalid username or password."}
    if not verify_password(password, user["password_hash"]):
        return {"success": False, "error": "Invalid username or password."}
    out = {k: v for k, v in user.items() if k != "password_hash"}
    return {"success": True, "user": out}

"""
Passenger accounts: sign up and log in with an email address and a password.

Signing in is optional. Anyone can ask questions as a guest, and their chats
are kept in that browser only (the kq_owner cookie). A passenger who signs in
has their chats kept with their account instead, so they can reopen them, and
download the receipts in them, from any device they sign in on. The chats a
guest had in the browser are moved into the account when they sign in.

Safeguards, the same as for staff accounts (app/auth.py):

  * Passwords are stored only as scrypt hashes; a password must have at least
    PASSENGER_MIN_PASSWORD characters.
  * Sign-in tokens are random, held in an HttpOnly cookie, and stored only as
    SHA-256 digests, so the database alone cannot be used to sign in.
  * A wrong email and a wrong password get the same answer, and repeated
    failures lock that email from that address for a few minutes.
  * Signing out revokes the token on the server, and deleting the account
    erases its chats (app/privacy.py) and its sign-ins.

In production the assistant would use Kenya Airways' existing customer sign-in
rather than keeping its own passwords; these accounts stand in for it.
"""
import re
import secrets
from datetime import datetime, timedelta
from typing import Dict, Optional

from app import auth, database, privacy

COOKIE = "kq_passenger"
MAX_AGE = 60 * 60 * 24 * 30
MIN_PASSWORD = 8
_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[A-Za-z]{2,24}$")


class AccountError(ValueError):
    """A sign-up or sign-in that cannot go ahead; the message is shown as is."""


def normalise_email(email: str) -> str:
    return (email or "").strip().lower()


def owner_of(account: Dict) -> str:
    """The owner value of an account's chats in chat_sessions. A browser's
    owner is a 64-character digest, so the two can never be confused."""
    return f"acct:{account['id']}"


def signup(email: str, password: str, name: Optional[str] = None) -> Dict:
    email = normalise_email(email)
    if not _EMAIL_RE.match(email):
        raise AccountError("Please enter a valid email address.")
    if len(password or "") < MIN_PASSWORD:
        raise AccountError(f"Please choose a password of at least {MIN_PASSWORD} characters.")
    name = (name or "").strip()[:60] or None
    now = datetime.utcnow().isoformat()
    try:
        with database._connect() as conn:
            conn.execute("INSERT INTO passenger_accounts (email, display_name, password_hash, created_at) "
                         "VALUES (?,?,?,?)", (email, name, auth.hash_password(password), now))
    except database.IntegrityError:
        raise AccountError("An account with this email already exists. Please log in instead.")
    return find(email)


def find(email: str) -> Optional[Dict]:
    with database._connect() as conn:
        row = conn.execute("SELECT * FROM passenger_accounts WHERE email = ?",
                           (normalise_email(email),)).fetchone()
    return dict(row) if row else None


def authenticate(email: str, password: str, ip: str) -> Dict:
    """The account, or AccountError with one message for every failure."""
    key = "passenger:" + normalise_email(email)
    wait = auth.lockout_remaining(key, ip)
    if wait:
        raise AccountError(f"Too many attempts. Please try again in {wait} seconds.")
    account = find(email)
    if not account or not auth.verify_password(password or "", account["password_hash"]):
        auth.record_failure(key, ip)
        raise AccountError("That email and password don't match an account.")
    auth.clear_failures(key, ip)
    with database._connect() as conn:
        conn.execute("UPDATE passenger_accounts SET last_login_at = ? WHERE id = ?",
                     (datetime.utcnow().isoformat(), account["id"]))
    return account


def issue_session(account: Dict) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.utcnow()
    with database._connect() as conn:
        conn.execute("INSERT INTO passenger_sessions (token_hash, account_id, created_at, expires_at) "
                     "VALUES (?,?,?,?)", (auth._digest(token), account["id"], now.isoformat(),
                                          (now + timedelta(seconds=MAX_AGE)).isoformat()))
    return token


def resolve(token: Optional[str]) -> Optional[Dict]:
    """The signed-in account for a cookie, or None."""
    if not token or len(token) > 100:
        return None
    with database._connect() as conn:
        row = conn.execute(
            "SELECT a.* FROM passenger_sessions s JOIN passenger_accounts a ON a.id = s.account_id "
            "WHERE s.token_hash = ? AND s.expires_at > ?",
            (auth._digest(token), datetime.utcnow().isoformat())).fetchone()
    return dict(row) if row else None


def revoke(token: Optional[str]) -> None:
    if token:
        with database._connect() as conn:
            conn.execute("DELETE FROM passenger_sessions WHERE token_hash = ?", (auth._digest(token),))


def adopt_browser_chats(account: Dict, browser_owner: Optional[str]) -> int:
    """Moves the chats a guest had in this browser into the account."""
    if not browser_owner:
        return 0
    with database._connect() as conn:
        cur = conn.execute("UPDATE chat_sessions SET owner = ? WHERE owner = ?",
                           (owner_of(account), browser_owner))
        return cur.rowcount or 0


def delete_account(account: Dict) -> Dict[str, int]:
    """Erases the account, its sign-ins and all of its chats."""
    with database._connect() as conn:
        sessions = [r["session_id"] for r in conn.execute(
            "SELECT session_id FROM chat_sessions WHERE owner = ?", (owner_of(account),)).fetchall()]
    counts = privacy.erase_sessions(sessions) if sessions else {}
    with database._connect() as conn:
        conn.execute("DELETE FROM passenger_sessions WHERE account_id = ?", (account["id"],))
        conn.execute("DELETE FROM passenger_accounts WHERE id = ?", (account["id"],))
    return {**counts, "chats": len(sessions)}


def public(account: Optional[Dict]) -> Optional[Dict]:
    """What the page may know about the signed-in passenger."""
    if not account:
        return None
    return {"email": account["email"], "name": account.get("display_name")}

"""
Optional passenger sign-in (app/passengers.py, /api/chat/account).

A guest can chat without an account. Signing up or logging in moves the
browser's chats into the account; logging in on another device shows them,
with their receipts; logging out leaves the next person on the device none of
them; deleting the account erases its chats.

Temporary database; nothing contacts Safaricom.
Run:  python tools/test_passenger_accounts.py
"""
import sys
import tempfile
import traceback
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402

config.APP_DB_PATH = Path(tempfile.mkdtemp()) / "accounts.db"
config.AVIATIONSTACK_API_KEY = ""
config.OPENAI_API_KEY = ""
config.CHAT_MODEL_PROVIDER = "offline"
config.KQ_BOOKING_API_URL = ""
config.RATE_LIMIT_ENABLED = False
config.ADMIN_PASSWORD_HASH = ""
config.ADMIN_PASSWORD = "test-staff-password"

from fastapi.testclient import TestClient  # noqa: E402

from app import auth, database, passengers  # noqa: E402
from app.main import app  # noqa: E402

database.init_db()
PASSWORD = "a-long-test-password"


def browser():
    c = TestClient(app)
    c.post("/api/chat/session")
    return c


def ask(c, text):
    res = c.post("/api/chat", json={"message": text})
    assert res.status_code == 200, res.text
    return res.json()


def titles(c):
    return [t["title"] for t in c.get("/api/chat/threads").json()["threads"]]


def test_a_guest_can_chat_without_an_account():
    c = browser()
    assert c.get("/api/chat/account").json()["account"] is None
    assert "two pieces" in ask(c, "How many bags can I check in Economy to London?")["answer"]


def test_sign_up_keeps_the_guest_chats_and_they_follow_the_account():
    phone = browser()
    ask(phone, "How many bags can I check in Economy to London?")
    res = phone.post("/api/chat/account/signup",
                     json={"email": "Delight.Kanja@example.com", "password": PASSWORD, "name": "Delight"})
    assert res.status_code == 200, res.text
    assert res.json()["account"] == {"email": "delight.kanja@example.com", "name": "Delight"}
    assert phone.get("/api/chat/account").json()["account"]["email"] == "delight.kanja@example.com"
    ask(phone, "When does check-in close for international flights?")
    assert len(titles(phone)) == 1, "the open chat continues in the account"

    laptop = browser()
    assert titles(laptop) == [], "a new browser sees nothing before signing in"
    res = laptop.post("/api/chat/account/login",
                      json={"email": "delight.kanja@EXAMPLE.com", "password": PASSWORD})
    assert res.status_code == 200, res.text
    assert titles(laptop) == ["How many bags can I check in Economy to London?"], titles(laptop)


def test_receipts_are_reachable_from_another_device():
    phone = browser()
    phone.post("/api/chat/account/signup", json={"email": "receipt@example.com", "password": PASSWORD})
    ask(phone, "I want to pay for an extra bag")
    ask(phone, "BOOK03 Kanja")
    ask(phone, "yes")
    reference = ask(phone, "card")["payment"]["reference"]
    # Mark it paid as a provider confirmation would, so a receipt exists.
    from app import payments
    with database._connect() as conn:
        conn.execute("UPDATE transactions SET status = ? WHERE reference = ?", (payments.PAID, reference))
    laptop = browser()
    assert laptop.get(f"/api/chat/payments/{reference}/receipt").status_code in (403, 404), \
        "a device that has not signed in cannot fetch it"
    laptop.post("/api/chat/account/login", json={"email": "receipt@example.com", "password": PASSWORD})
    thread = laptop.get("/api/chat/threads").json()["threads"][0]["id"]
    assert laptop.post(f"/api/chat/threads/{thread}/open").status_code == 200
    assert laptop.get(f"/api/chat/payments/{reference}").status_code == 200
    receipt = laptop.get(f"/api/chat/payments/{reference}/receipt")
    assert receipt.status_code == 200 and receipt.content[:4] == b"%PDF", receipt.status_code


def test_wrong_details_get_one_answer_and_repeated_failures_lock():
    c = browser()
    c.post("/api/chat/account/signup", json={"email": "lock@example.com", "password": PASSWORD})
    c.post("/api/chat/account/logout")
    wrong_password = c.post("/api/chat/account/login", json={"email": "lock@example.com", "password": "nope-nope"})
    no_account = c.post("/api/chat/account/login", json={"email": "nobody@example.com", "password": "nope-nope"})
    assert wrong_password.status_code == no_account.status_code == 401
    assert wrong_password.json()["detail"] == no_account.json()["detail"]
    for _ in range(config.ADMIN_MAX_LOGIN_ATTEMPTS):
        c.post("/api/chat/account/login", json={"email": "lock@example.com", "password": "nope-nope"})
    locked = c.post("/api/chat/account/login", json={"email": "lock@example.com", "password": PASSWORD})
    assert locked.status_code == 401 and "Too many attempts" in locked.json()["detail"], locked.text


def test_sign_up_is_validated_and_passwords_are_hashed():
    c = browser()
    for body in ({"email": "not-an-email", "password": PASSWORD}, {"email": "short@example.com", "password": "short"}):
        assert c.post("/api/chat/account/signup", json=body).status_code == 400, body
    c.post("/api/chat/account/signup", json={"email": "dup@example.com", "password": PASSWORD})
    again = browser().post("/api/chat/account/signup", json={"email": "DUP@example.com", "password": PASSWORD})
    assert again.status_code == 400 and "already exists" in again.json()["detail"]
    stored = passengers.find("dup@example.com")["password_hash"]
    assert PASSWORD not in stored and auth.verify_password(PASSWORD, stored)
    token = c.cookies.get(passengers.COOKIE)
    with database._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM passenger_sessions WHERE token_hash = ?",
                            (token,)).fetchone()[0] == 0, "only the digest is stored"


def test_log_out_leaves_the_device_with_no_chats():
    c = browser()
    c.post("/api/chat/account/signup", json={"email": "shared@example.com", "password": PASSWORD})
    ask(c, "How many bags can I check in Economy to London?")
    old_token = c.cookies.get(passengers.COOKIE)
    res = c.post("/api/chat/account/logout")
    assert res.status_code == 200 and res.json()["account"] is None
    assert c.get("/api/chat/account").json()["account"] is None
    assert titles(c) == [], titles(c)
    assert c.get("/api/chat/history").json().get("messages") in ([], None)
    assert passengers.resolve(old_token) is None, "the sign-in is revoked on the server"


def test_delete_account_erases_its_chats():
    c = browser()
    c.post("/api/chat/account/signup", json={"email": "gone@example.com", "password": PASSWORD})
    ask(c, "How many bags can I check in Economy to London?")
    assert c.post("/api/chat/account/delete", json={"confirm": False}).status_code == 400
    res = c.post("/api/chat/account/delete", json={"confirm": True})
    assert res.status_code == 200 and res.json()["erased"]["chats"] == 1, res.text
    assert passengers.find("gone@example.com") is None
    assert browser().post("/api/chat/account/login",
                          json={"email": "gone@example.com", "password": PASSWORD}).status_code == 401


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failures += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

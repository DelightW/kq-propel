"""
Booking lookup: the passenger's own trip, from a booking reference and surname.

Without a booking the assistant answers in general terms ("Economy guests on
journeys to Europe may check..."). With one it knows the route, cabin and
flight, so "how many bags can I take?" and "is my flight delayed?" are answered
for that trip. This is also where the IATA NDC part of objective (i) belongs:
the response shape below follows an NDC order (order, passengers, segments with
cabin and fare brand, baggage per segment) in simplified form.

Two modes, like the flight tool:

  * Live (KQ_BOOKING_API_URL set). The reference and surname are POSTed to
    Kenya Airways' booking service; nothing is invented on failure.
  * Demo (no URL). Fixed demonstration bookings, labelled as such:
    BOOK01 to BOOK04, all with the surname Kanja (see _DEMO), and the older
    KQDEMO / Wanjiru, KQBIZ1 / Wambui and KQDLW1 / Wangui, plus KQNC01 / Kanja,
    KQNC02 / Wanjiro, KQNC03 / Wambui and KQNC04 / Wangui for trying name
    corrections (KQNC01 and KQNC04 are domestic).

Safeguards, because a booking holds personal data:

  * A booking is found only with the reference AND the surname, and "not found"
    is the same answer whichever of the two was wrong, so neither can be
    confirmed on its own.
  * A session that fails BOOKING_LOOKUP_MAX_FAILURES lookups within an hour is
    refused further lookups, so references cannot be guessed.
  * The trip and the passenger names on the booking are remembered only for
    the conversation-memory period (30 minutes), because a name correction
    needs them; they are never copied into the trace that staff can see, and
    they are erased with the conversation.

Proposed live request and response (docs/kq_integration_spec.md):

  POST {KQ_BOOKING_API_URL}/orders/retrieve   {"pnr": "ABC12D", "surname": "Wanjiru"}
  200 {"pnr": "ABC12D", "segments": [{"flightNumber": "KQ100",
        "origin": {"iata": "NBO", "city": "Nairobi"},
        "destination": {"iata": "LHR", "city": "London"},
        "departureUtc": "2026-12-12T22:40:00Z", "cabin": "Economy",
        "fareBrand": "Economy Classic",
        "checkedBaggage": {"pieces": 2, "weightKg": 23}}]}
  404 no booking with that reference and surname
"""
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests

from app import config, database

SOURCE_LIVE = "kenya_airways_booking"
SOURCE_DEMO = "demo"

_DEMO = {
    # Simple demonstration bookings, all under the surname Kanja, so a
    # demonstration needs nothing to be remembered but BOOK01 to BOOK04:
    # BOOK01 London (Economy), BOOK02 London with a misspelt first name to
    # correct ("Delite" -> "Delight"), BOOK03 Mombasa (domestic), BOOK04
    # Amsterdam (Business).
    ("BOOK01", "KANJA"): [{
        "flight_number": "KQ100", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "London", "destination_code": "LHR", "departure_utc": "2026-12-14T22:40Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 2, "weight_kg": 23}}],
    ("BOOK02", "KANJA"): [{
        "flight_number": "KQ100", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "London", "destination_code": "LHR", "departure_utc": "2026-12-16T22:40Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 2, "weight_kg": 23}}],
    ("BOOK03", "KANJA"): [{
        "flight_number": "KQ612", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Mombasa", "destination_code": "MBA", "departure_utc": "2026-12-19T06:00Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 1, "weight_kg": 23}}],
    ("BOOK04", "KANJA"): [{
        "flight_number": "KQ203", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Amsterdam", "destination_code": "AMS", "departure_utc": "2026-12-21T08:15Z",
        "cabin": "Business", "fare_brand": "Business Flex",
        "checked_baggage": {"pieces": 2, "weight_kg": 32}}],
    ("KQDEMO", "WANJIRU"): [{
        "flight_number": "KQ100", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "London", "destination_code": "LHR", "departure_utc": "2026-12-12T22:40Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 2, "weight_kg": 23}}],
    ("KQBIZ1", "WAMBUI"): [{
        "flight_number": "KQ203", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Amsterdam", "destination_code": "AMS", "departure_utc": "2026-12-20T08:15Z",
        "cabin": "Business", "fare_brand": "Business Flex",
        "checked_baggage": {"pieces": 2, "weight_kg": 32}}],
    ("KQDLW1", "WANGUI"): [{
        "flight_number": "KQ100", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "London", "destination_code": "LHR", "departure_utc": "2026-12-18T22:40Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 2, "weight_kg": 23}}],
    # More bookings for trying name corrections: two domestic (the lower
    # domestic fees apply) and two international, one of them in Business.
    ("KQNC01", "KANJA"): [{
        "flight_number": "KQ612", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Mombasa", "destination_code": "MBA", "departure_utc": "2026-12-22T06:00Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 1, "weight_kg": 23}}],
    ("KQNC02", "WANJIRO"): [{
        "flight_number": "KQ310", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Dubai", "destination_code": "DXB", "departure_utc": "2026-12-27T13:30Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 2, "weight_kg": 23}}],
    ("KQNC03", "WAMBUI"): [{
        "flight_number": "KQ760", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Johannesburg", "destination_code": "JNB", "departure_utc": "2027-01-05T09:40Z",
        "cabin": "Business", "fare_brand": "Business Flex",
        "checked_baggage": {"pieces": 2, "weight_kg": 32}}],
    ("KQNC04", "WANGUI"): [{
        "flight_number": "KQ656", "origin": "Nairobi", "origin_code": "NBO",
        "destination": "Kisumu", "destination_code": "KIS", "departure_utc": "2027-01-09T17:10Z",
        "cabin": "Economy", "fare_brand": "Economy Classic",
        "checked_baggage": {"pieces": 1, "weight_kg": 23}}],
}
_DEMO_PASSENGERS = {
    ("BOOK01", "KANJA"): ["Delight Kanja"],
    ("BOOK02", "KANJA"): ["Delite Kanja"],
    ("BOOK03", "KANJA"): ["Delight Kanja"],
    ("BOOK04", "KANJA"): ["Delight Kanja"],
    ("KQDEMO", "WANJIRU"): ["Delight Wanjiru"],
    ("KQBIZ1", "WAMBUI"): ["Delight Wambui"],
    ("KQDLW1", "WANGUI"): ["Delight Wangui"],
    ("KQNC01", "KANJA"): ["Delight Kanja"],
    ("KQNC02", "WANJIRO"): ["Delight Wanjiro"],
    ("KQNC03", "WAMBUI"): ["Delight Wambui"],
    ("KQNC04", "WANGUI"): ["Delight Wangui"],
}

# "booking reference ABC12D", "my PNR is abc12d", "ref: KQDEMO". The words
# before the code are required: a bare six-letter word is far more often a word
# than a booking reference.
_PNR_RE = re.compile(
    r"\b(?:booking|reservation|pnr|confirmation)(?:\s+(?:reference|ref|number|code))?"
    r"(?:\s+(?:is|was))?\s*[:#-]?\s*([A-Z0-9]{6})\b"
    r"|\b(?:reference|ref)(?:\s+(?:is|number))?\s*[:#-]?\s*([A-Z0-9]{6})\b",
    re.IGNORECASE)
_SURNAME_RE = re.compile(
    r"\b(?:surname|last\s+name|family\s+name)(?:\s+(?:is|was))?\s*[:-]?\s*([A-Za-z][A-Za-z'-]{1,29})\b"
    r"|\bunder\s+(?:the\s+name\s+(?:of\s+)?)?(?:mr\.?|mrs\.?|ms\.?|dr\.?)?\s*([A-Z][A-Za-z'-]{1,29})\b",
    re.IGNORECASE)
_NOT_A_CODE = {"NUMBER", "PLEASE", "THANKS", "LOOKUP", "STATUS", "SEARCH"}

# Questions whose answer depends on the cabin and route, and so can use the
# booking to fill them in.
TRIP_SENSITIVE_RE = re.compile(
    r"\b(bags?|baggage|luggage|suitcases?|allowance|pieces?|kg|kilos?|check[\s-]?in|excess|overweight|"
    r"hand\s+luggage|cabin\s+bag|carry[\s-]?on)\b", re.IGNORECASE)


# A message that is only a code and a surname: "BOOK01 Kanja", "kqdlw1, Wangui".
# The code must contain both a letter and a digit, so two ordinary words are
# never taken for a booking.
_BARE_RE = re.compile(r"^\W*([A-Za-z0-9]{6})\s*[,;:/-]?\s*([A-Za-z][A-Za-z'-]{1,29})\W*$")
_NOT_A_SURNAME = {"PLEASE", "STATUS", "THANKS", "TODAY", "NOW", "FLIGHT", "BOOKING", "DELAYED"}


_LONE_RE = re.compile(r"^\W*([A-Za-z0-9]{6})\W*$")
_FLIGHT_LIKE_RE = re.compile(r"^KQ\d+$", re.IGNORECASE)


def _is_code(code: str) -> bool:
    return (any(c.isdigit() for c in code) and any(c.isalpha() for c in code)
            and not _FLIGHT_LIKE_RE.match(code))


def _bare(message: str):
    m = _BARE_RE.match(message or "")
    if not m:
        lone = _LONE_RE.match(message or "")
        if lone and _is_code(lone.group(1)):
            return lone.group(1).upper(), None
        return None
    code, surname = m.group(1), m.group(2)
    if not _is_code(code):
        return None
    if surname.upper() in _NOT_A_SURNAME:
        return None
    return code.upper(), surname


def find_reference(message: str) -> Optional[str]:
    """The booking reference in a message, or None. A six-letter word after
    "booking" is usually just a word ("my booking online"), so a code must
    contain a digit or be typed in capitals to count."""
    for m in _PNR_RE.finditer(message or ""):
        typed = m.group(1) or m.group(2) or ""
        code = typed.upper()
        if not code or code in _NOT_A_CODE:
            continue
        if any(ch.isdigit() for ch in typed) or typed.isupper():
            return code
    bare = _bare(message)
    return bare[0] if bare else None


def find_surname(message: str) -> Optional[str]:
    m = _SURNAME_RE.search(message or "")
    if m:
        return (m.group(1) or m.group(2)).strip("'-")
    bare = _bare(message)
    return bare[1].strip("'-") if bare and bare[1] else None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _result(source: str, available: bool, segments: Optional[List[Dict]] = None,
            reason: Optional[str] = None, passengers: Optional[List[str]] = None) -> Dict:
    return {"source": source, "is_live": source == SOURCE_LIVE, "available": available,
            "segments": segments or [], "passengers": passengers or [], "reason": reason,
            "retrieved_at_utc": _now().strftime("%Y-%m-%dT%H:%MZ")}


# ------------------------------------------------------------------ guessing

def failures_in_last_hour(session_id: str) -> int:
    since = (datetime.utcnow() - timedelta(hours=1)).isoformat()
    with database._connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM booking_lookups WHERE session_id = ? AND found = 0 "
                            "AND created_at >= ?", (session_id, since)).fetchone()[0]


def _record(session_id: str, found: bool) -> None:
    with database._connect() as conn:
        conn.execute("INSERT INTO booking_lookups (session_id, found, created_at) VALUES (?,?,?)",
                     (session_id, 1 if found else 0, datetime.utcnow().isoformat()))


# ------------------------------------------------------------------ providers

def passenger_names(body: Dict) -> List[str]:
    """Full names on an NDC-style order, as "Given Surname"."""
    names = []
    for p in body.get("passengers") or []:
        full = " ".join(x for x in (p.get("givenName"), p.get("surname")) if x)
        if full:
            names.append(full)
    return names


def normalize(body: Dict) -> List[Dict]:
    """NDC-style order -> the segments the agent uses."""
    out = []
    for seg in body.get("segments") or []:
        o, d, bag = seg.get("origin") or {}, seg.get("destination") or {}, seg.get("checkedBaggage") or {}
        out.append({
            "flight_number": (seg.get("flightNumber") or "").upper() or None,
            "origin": o.get("city") or o.get("name"), "origin_code": o.get("iata"),
            "destination": d.get("city") or d.get("name"), "destination_code": d.get("iata"),
            "departure_utc": seg.get("departureUtc"),
            "cabin": seg.get("cabin"), "fare_brand": seg.get("fareBrand"),
            "checked_baggage": ({"pieces": bag.get("pieces"), "weight_kg": bag.get("weightKg")}
                                if bag else None),
        })
    return out


def _fetch_live(reference: str, surname: str) -> Optional[List[Dict]]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.KQ_BOOKING_API_TOKEN:
        headers["Authorization"] = f"Bearer {config.KQ_BOOKING_API_TOKEN}"
    # POST, not GET: a surname in a URL ends up in proxy and server logs.
    resp = requests.post(f"{config.KQ_BOOKING_API_URL}/orders/retrieve",
                         json={"pnr": reference, "surname": surname}, headers=headers,
                         timeout=config.KQ_API_TIMEOUT_SECONDS)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    body = resp.json()
    return normalize(body), passenger_names(body)


last_error: Optional[str] = None


def lookup(session_id: str, reference: str, surname: str) -> Dict:
    """Finds the booking, or explains why not. Never raises."""
    global last_error
    if failures_in_last_hour(session_id) >= config.BOOKING_LOOKUP_MAX_FAILURES:
        return _result(SOURCE_LIVE if config.KQ_BOOKING_API_URL else SOURCE_DEMO, False,
                       reason="locked")
    reference, key_surname = reference.upper().strip(), surname.upper().strip()
    if not config.KQ_BOOKING_API_URL:
        segments = _DEMO.get((reference, key_surname))
        _record(session_id, bool(segments))
        return _result(SOURCE_DEMO, bool(segments), segments, None if segments else "not_found",
                       passengers=_DEMO_PASSENGERS.get((reference, key_surname)))
    try:
        found = _fetch_live(reference, surname.strip())
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"
        return _result(SOURCE_LIVE, False, reason="unavailable")
    last_error = None
    segments, passengers = found if found else ([], [])
    _record(session_id, bool(segments))
    return _result(SOURCE_LIVE, bool(segments), segments, None if segments else "not_found",
                   passengers=passengers)


# ------------------------------------------------------------------ wording

def _when(stamp: Optional[str]) -> str:
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M UTC")
    except (AttributeError, ValueError):
        return "date not given"


def describe(result: Dict, reference: str) -> str:
    """The passenger-facing reply to a lookup. The reference is shown only
    once a booking has been found with the matching surname."""
    if not result["available"]:
        return {
            "locked": ("For your security I can't look up any more bookings in this conversation "
                       "right now. Please try again later, or use Manage My Booking on "
                       "kenya-airways.com."),
            "unavailable": ("I couldn't reach the Kenya Airways booking system just now. I can still "
                            "answer general policy questions, or you can use Manage My Booking on "
                            "kenya-airways.com."),
        }.get(result.get("reason"),
              "I couldn't find a booking with that reference and surname. Please check both "
              "and try again - the reference is the six-character code on your e-ticket.")
    lines = []
    for s in result["segments"]:
        bag = s.get("checked_baggage") or {}
        bag_text = (f"; checked baggage on this fare: {bag['pieces']} piece(s) of up to {bag['weight_kg']}kg"
                    if bag.get("pieces") and bag.get("weight_kg") else "")
        lines.append(f"- {s.get('flight_number')} {s.get('origin')} ({s.get('origin_code')}) to "
                     f"{s.get('destination')} ({s.get('destination_code')}), {_when(s.get('departure_utc'))}, "
                     f"{s.get('cabin')} ({s.get('fare_brand')}){bag_text}")
    if result.get("passengers"):
        lines.insert(0, "Passenger: " + ", ".join(result["passengers"]))
    head = (f"I found booking {reference}." if result["is_live"] else
            f"I found demonstration booking {reference} - this is sample data, not a real booking.")
    return (head + "\n\n" + "\n".join(lines) + "\n\n"
            "You can now ask about baggage, check-in or your flight's status, and I'll answer for this trip.")


def remembered_booking(session_id: str) -> Dict:
    """{"reference", "segments", "passengers"} of the booking looked up in this
    conversation, or {} once memory has expired."""
    from app import memory
    raw = memory.recall(session_id).get("booking")
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    if isinstance(data, list):              # stored before passengers were kept
        return {"reference": None, "segments": data, "passengers": []}
    return data


def remembered(session_id: str) -> List[Dict]:
    return remembered_booking(session_id).get("segments") or []


def enrich(question: str, segments: List[Dict]) -> Optional[str]:
    """Adds the booked cabin and route to a baggage or check-in question that
    states neither, so the policy for this trip is retrieved. Returns None
    when the question already says which cabin or route it means."""
    if not segments or not TRIP_SENSITIVE_RE.search(question):
        return None
    from app import memory, places
    if memory._CABIN_RE.search(question) or places.mentioned(question):
        return None
    first = segments[0]
    if not (first.get("cabin") and first.get("origin") and first.get("destination")):
        return None
    stem = question.rstrip(" ?.!")
    if CHECK_IN_RE.search(question) and not BAGGAGE_RE.search(question):
        # Check-in rules differ by journey type, not by cabin.
        if re.search(r"\b(domestic|international)\b", question, re.IGNORECASE):
            return None
        return f"{stem} for {scope(first)} flights from {first['origin']} to {first['destination']}?"
    return f"{stem} in {first['cabin']} from {first['origin']} to {first['destination']}?"


# Airports in Kenya served by Kenya Airways and its regional partner.
_KENYAN_AIRPORTS = {"NBO", "MBA", "KIS", "EDL", "LAU", "MYD", "UKA", "WIL", "LOK"}
CHECK_IN_RE = re.compile(r"\bcheck[\s-]?in\b", re.IGNORECASE)
BAGGAGE_RE = re.compile(r"\b(bags?|baggage|luggage|suitcases?|allowance|pieces?|kg|kilos?|excess|"
                        r"overweight|carry[\s-]?on)\b", re.IGNORECASE)


def scope(segment: Dict) -> str:
    codes = {segment.get("origin_code"), segment.get("destination_code")}
    return "domestic" if codes <= _KENYAN_AIRPORTS else "international"


def allowance_note(question: str, segments: List[Dict]) -> Optional[str]:
    """The checked-baggage allowance the airline's booking system holds for
    this fare, for a baggage question. It is the passenger's own entitlement,
    so it is stated first; the policy text follows for the rules around it."""
    if not segments or not BAGGAGE_RE.search(question):
        return None
    first = segments[0]
    bag = first.get("checked_baggage") or {}
    if not (bag.get("pieces") and bag.get("weight_kg")):
        return None
    return (f"Your booking on {first.get('flight_number')} ({first.get('cabin')}, "
            f"{first.get('fare_brand')} fare) includes {bag['pieces']} checked piece(s) of up to "
            f"{bag['weight_kg']}kg each, according to the booking record.")

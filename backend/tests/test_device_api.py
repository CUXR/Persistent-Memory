"""HTTP device intake and capture transcripts (#49): validation, owners, contract fixtures.

Contract fixtures in docs/contracts/devices/ are checked against live responses.
After an intended contract change, regenerate them with:

    UPDATE_CONTRACT_FIXTURES=1 python -m pytest backend/tests/test_device_api.py
"""
from datetime import timedelta
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.api.deps import get_device_hooks, get_session_factory
from app.main import app
from app.services.device_intake import MAX_AUDIO_BYTES
from briefing_helpers import add_facts, add_person, add_user, fixed, make_store
from device_helpers import T0, frame_body, make_hooks, wav_body

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "docs" / "contracts" / "devices"

OWNER = fixed(0x1)
SAM = fixed(0xA1)
DEVICE = "glasses-1"


def client_for(owner_id=None):
    headers = {} if owner_id is None else {"X-Owner-Id": str(owner_id)}
    return TestClient(app, headers=headers)


@pytest.fixture
def store(tmp_path):
    s = make_store(f"sqlite+pysqlite:///{tmp_path / 'api.sqlite'}", owner_id=OWNER)
    hooks = make_hooks(tmp_path / "audio")
    app.dependency_overrides[get_session_factory] = lambda: s.Session
    app.dependency_overrides[get_device_hooks] = lambda: hooks
    s.hooks = hooks
    yield s
    app.dependency_overrides.clear()
    s.close()


@pytest.fixture
def api(store):
    add_person(store, "Sam", "Lee", person_id=SAM)
    add_facts(store, SAM, "hobby", ["Rock climbing"], id_base=0xF10)
    return client_for(OWNER)


def headers(key=None, sequence=0, seconds=0.0, content_type="image/jpeg", captured_at=None):
    return {
        "Idempotency-Key": str(key or uuid4()), "X-Capture-Sequence": str(sequence),
        "X-Captured-At": captured_at or (T0 + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z"),
        "Content-Type": content_type,
    }


def post_frame(client, person, **kwargs):
    return client.post(f"/devices/{DEVICE}/frames", content=frame_body(person), headers=headers(**kwargs))


def post_audio(client, speech=((1, 9),), **kwargs):
    return client.post(f"/devices/{DEVICE}/audio", content=wav_body(10, speech),
                       headers=headers(content_type="audio/wav", **kwargs))


# ── Owner scoping ────────────────────────────────────────────


@pytest.mark.parametrize("owner", [None, "not-a-uuid", uuid4()])
def test_every_route_needs_an_existing_owner(api, owner):
    client = client_for(owner)
    assert post_frame(client, SAM).status_code == 401
    assert post_audio(client).status_code == 401
    assert client.get(f"/devices/{DEVICE}/audio/{uuid4()}").status_code == 401
    assert client.get("/transcripts/conversations").status_code == 401
    assert client.get("/transcripts/search?q=hi").status_code == 401


def test_another_owner_sees_nothing_of_mine(store, api):
    post_frame(api, SAM)
    key = uuid4()
    post_audio(api, key=key)
    stranger = uuid4()
    add_user(store, stranger)
    theirs = client_for(stranger)
    assert theirs.get(f"/devices/{DEVICE}/audio/{key}").status_code == 404
    assert theirs.get("/transcripts/conversations").json()["items"] == []
    mine = api.get("/transcripts/conversations").json()["items"]
    assert len(mine) == 1
    assert theirs.get(f"/transcripts/conversations/{mine[0]['id']}").status_code == 404
    assert theirs.get("/transcripts/search?q=part").json()["items"] == []
    # The same device name under another owner is a different device.
    assert post_frame(theirs, SAM).json()["brief"] is None


# ── Request validation ───────────────────────────────────────


@pytest.mark.parametrize("drop", ["Idempotency-Key", "X-Capture-Sequence", "X-Captured-At"])
def test_upload_headers_are_required(api, drop):
    sent = headers()
    del sent[drop]
    assert api.post(f"/devices/{DEVICE}/frames", content=frame_body(SAM), headers=sent).status_code == 422


@pytest.mark.parametrize("captured_at", ["2026-03-01T12:00:00", "3026-01-01T00:00:00Z", "yesterday"])
def test_capture_time_needs_a_timezone_and_cannot_be_in_the_future(api, captured_at):
    assert post_frame(api, SAM, captured_at=captured_at).status_code == 422


@pytest.mark.parametrize("device", ["has space", "a" * 101, "..", "slash%2Fx"])
def test_device_ids_are_validated(api, device):
    response = api.post(f"/devices/{device}/frames", content=frame_body(SAM), headers=headers())
    assert response.status_code in (404, 422)


def test_negative_sequence_is_rejected(api):
    assert post_frame(api, SAM, sequence=-1).status_code == 422


def test_media_types_are_checked(api):
    assert post_frame(api, SAM, content_type="text/plain").status_code == 415
    assert api.post(f"/devices/{DEVICE}/audio", content=wav_body(), headers=headers()).status_code == 415


def test_uploads_are_size_limited(api):
    response = api.post(f"/devices/{DEVICE}/audio", content=b"\0" * (MAX_AUDIO_BYTES + 1),
                        headers=headers(content_type="audio/wav"))
    assert response.status_code == 413


def test_undecodable_uploads_are_rejected_without_side_effects(store, api):
    assert api.post(f"/devices/{DEVICE}/audio", content=b"not audio",
                    headers=headers(content_type="audio/wav")).status_code == 422
    assert api.post(f"/devices/{DEVICE}/frames", content=b"\xff\xd8 broken",
                    headers=headers()).status_code == 422
    too_long = api.post(f"/devices/{DEVICE}/audio", content=wav_body(20),
                        headers=headers(content_type="audio/wav"))
    assert too_long.status_code == 422


def test_audio_at_other_sample_rates_is_accepted(api):
    post_frame(api, SAM)
    body = wav_body(10, ((1, 9),), rate=48_000)
    response = api.post(f"/devices/{DEVICE}/audio", content=body, headers=headers(content_type="audio/wav"))
    assert response.status_code == 200
    assert response.json()["audio"]["speech_seconds"] == pytest.approx(8.0, abs=0.05)


# ── Reads ────────────────────────────────────────────────────


def test_recent_conversations_paginate_newest_first(api):
    for i, device in enumerate(["a", "b", "c"]):
        client_headers = headers(seconds=i * 100)
        api.post(f"/devices/{device}/frames", content=frame_body(SAM), headers=client_headers)
        api.post(f"/devices/{device}/audio", content=wav_body(10, ((1, 9),)),
                 headers=headers(seconds=i * 100, content_type="audio/wav"))
    first = api.get("/transcripts/conversations?limit=2").json()
    assert [c["device_id"] for c in first["items"]] == ["c", "b"]
    rest = api.get(f"/transcripts/conversations?limit=2&cursor={first['next_cursor']}").json()
    assert [c["device_id"] for c in rest["items"]] == ["a"] and rest["next_cursor"] is None
    assert api.get("/transcripts/conversations?cursor=garbage").status_code == 400


def test_search_needs_text_and_escapes_wildcards(api):
    post_frame(api, SAM)
    post_audio(api)
    assert api.get("/transcripts/search?q=%20").status_code == 422
    assert api.get("/transcripts/search?q=%25").json()["items"] == []
    assert len(api.get("/transcripts/search?q=PART").json()["items"]) == 1


# ── Contract fixtures ────────────────────────────────────────

FRAME_KEY, AUDIO_KEY, LATE_KEY, NOFACE_KEY, SILENT_KEY = (fixed(n) for n in (0xB1, 0xB2, 0xB3, 0xB4, 0xB5))
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class Normalizer:
    """Replace server-generated IDs and clock times with stable placeholders."""

    def __init__(self, known):
        self.known = {str(k) for k in known}
        self.ids = {}

    def __call__(self, value, key=None):
        if isinstance(value, dict):
            return {k: self(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self(v) for v in value]
        if key == "received_at":
            return "<server time>"
        if isinstance(value, str):
            return UUID_RE.sub(self._id, value)
        return value

    def _id(self, match):
        found = match.group(0)
        if found in self.known:
            return found
        if found not in self.ids:
            self.ids[found] = f"00000000-0000-4000-9000-{len(self.ids) + 1:012x}"
        return self.ids[found]


def _case(name, description, method, path, *, body=None, body_note=None, sent=None, with_owner=True):
    return dict(name=name, description=description, method=method, path=path, body=body,
                body_note=body_note, headers=sent or {}, with_owner=with_owner)


WAV_SPEECH = "WAV, 10 s mono 16 kHz PCM, speech from 1 s to 9 s"
CASES = [
    _case("frame_person_in_view", "A frame showing a known person, before anyone speaks: their full brief, "
          "no conversation yet.", "POST", f"/devices/{DEVICE}/frames", body=frame_body(SAM),
          body_note="JPEG bytes", sent=headers(FRAME_KEY, 0, 0)),
    _case("audio_conversation_started", "Speech while the person is visible starts a provisional "
          "conversation. Stored before this response; transcription runs afterwards.",
          "POST", f"/devices/{DEVICE}/audio", body=wav_body(10, ((1, 9),)), body_note=WAV_SPEECH,
          sent=headers(AUDIO_KEY, 0, 0, "audio/wav")),
    _case("audio_status", "Transcription status of an acknowledged chunk.",
          "GET", f"/devices/{DEVICE}/audio/{AUDIO_KEY}"),
    _case("transcripts_recent", "Recent captured conversations, provisional ones included, newest first.",
          "GET", "/transcripts/conversations?limit=20"),
    _case("transcript_detail", "One conversation and its transcript, in capture order.",
          "GET", "/transcripts/conversations/{conversation_id}"),
    _case("transcript_search", "Transcript segments containing the text, case-insensitive.",
          "GET", "/transcripts/search?q=meet"),
    _case("audio_duplicate", "A retry with the same Idempotency-Key: the original result, nothing applied "
          "twice.", "POST", f"/devices/{DEVICE}/audio", body=wav_body(10, ((1, 9),)), body_note=WAV_SPEECH,
          sent=headers(AUDIO_KEY, 0, 0, "audio/wav")),
    _case("frame_late", "A frame older than one already applied: acknowledged, but it changes nothing.",
          "POST", f"/devices/{DEVICE}/frames", body=frame_body(None), body_note="JPEG bytes",
          sent=headers(LATE_KEY, 1, -5)),
    _case("frame_no_face", "No face: the brief is null, and the conversation ends.",
          "POST", f"/devices/{DEVICE}/frames", body=frame_body(None), body_note="JPEG bytes",
          sent=headers(NOFACE_KEY, 2, 5)),
    _case("audio_no_speech", "A chunk without speech is acknowledged and not kept.",
          "POST", f"/devices/{DEVICE}/audio", body=wav_body(10, ()),
          body_note="WAV, 10 s mono 16 kHz PCM, silence", sent=headers(SILENT_KEY, 1, 10, "audio/wav")),
    _case("error_idempotency_conflict", "An Idempotency-Key reused for a different upload.",
          "POST", f"/devices/{DEVICE}/frames", body=frame_body(SAM), body_note="JPEG bytes",
          sent=headers(FRAME_KEY, 7, 30)),
    _case("error_unsupported_media_type", "A body that is not JPEG/PNG (frames) or WAV (audio).",
          "POST", f"/devices/{DEVICE}/frames", body=b"hello", body_note="text",
          sent=headers(uuid4(), 3, 10, "text/plain")),
    _case("error_invalid_capture_time", "X-Captured-At without a timezone, or in the future.",
          "POST", f"/devices/{DEVICE}/frames", body=frame_body(SAM), body_note="JPEG bytes",
          sent=headers(uuid4(), 3, 10, captured_at="2026-03-01T12:00:10")),
    _case("error_upload_not_found", "An audio status request for an unknown upload, or another owner's.",
          "GET", f"/devices/{DEVICE}/audio/{fixed(0xDEAD)}"),
    _case("error_unknown_owner", "Missing or malformed X-Owner-Id, or one that names no user (any route).",
          "POST", f"/devices/{DEVICE}/frames", body=frame_body(SAM), body_note="JPEG bytes",
          sent=headers(uuid4(), 3, 10), with_owner=False),
]
STABLE_HEADERS = {"error_unsupported_media_type", "error_invalid_capture_time", "error_unknown_owner"}


def test_contract_fixtures_match_live_responses(store, api):
    store.hooks.transcriber.labels[str(AUDIO_KEY)] = "Nice to meet you, I'm Sam"
    update = os.environ.get("UPDATE_CONTRACT_FIXTURES") == "1"
    normalize = Normalizer([OWNER, SAM, FRAME_KEY, AUDIO_KEY, LATE_KEY, NOFACE_KEY, SILENT_KEY, fixed(0xDEAD),
                            fixed(0xF10)])
    values, stale = {}, []
    for case in CASES:
        path = case["path"].format(**values)
        client = api if case["with_owner"] else client_for()
        response = client.request(case["method"], path, content=case["body"], headers=case["headers"])
        body = response.json()
        if case["name"] == "audio_conversation_started":
            values["conversation_id"] = body["conversation"]["id"]
        request = {"method": case["method"], "path": path}
        sent = dict(case["headers"])
        if case["name"] in STABLE_HEADERS:
            sent["Idempotency-Key"] = "<new UUID>"
        if case["with_owner"]:
            sent = {"X-Owner-Id": str(OWNER), **sent}
        if sent:
            request["headers"] = sent
        if case["body_note"]:
            request["body"] = f"<{case['body_note']}>"
        fixture = normalize({"description": case["description"], "request": request,
                             "response": {"status": response.status_code, "body": body}})
        target = CONTRACTS / f"{case['name']}.json"
        if update:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
        elif not target.exists() or json.loads(target.read_text()) != fixture:
            stale.append(case["name"])
    assert not stale, f"Contract fixtures differ from live responses: {stale}. See this module's docstring."
    listed = {p.stem for p in CONTRACTS.glob("*.json")}
    assert listed == {case["name"] for case in CASES}, "Remove fixtures that no longer have a case"

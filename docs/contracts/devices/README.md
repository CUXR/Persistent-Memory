# Device intake HTTP contract (#49)

For the glasses (#39) and the phone app (#48, #51). The glasses upload a camera
frame about every 5 seconds and an audio chunk every 8–10 seconds over plain
HTTP (no WebSocket). The server turns them into conversations with the person
in view and returns that person's brief with every upload. Each `*.json` file
here is one request and the exact response the server returns for it;
`backend/tests/test_device_api.py` replays them against the app. IDs the server
generates are shown as `00000000-0000-4000-9000-…` placeholders, and
`received_at` as `<server time>`. The full schema is at `/openapi.json`.

## Owner and device

Every route needs `X-Owner-Id`, the same development stand-in for login as the
briefings (#34, #35). A missing or unknown owner returns `401`.

`{device_id}` is chosen by the device: 1–100 characters from `A-Z a-z 0-9 . _ -`.
It is scoped to the owner, so two owners can use the same name. Use one ID per
installed app; a reinstall can use a new one. The server keeps nothing in
memory between requests and never needs a conversation ID from the client.

## Uploads

| Route | Body | Use |
| --- | --- | --- |
| `POST /devices/{device_id}/frames` | `image/jpeg` or `image/png`, at most 5 MB | One camera frame, about every 5 s. |
| `POST /devices/{device_id}/audio` | `audio/wav`, at most 4 MB | 0.5–15 s of audio (8–10 s expected), mono or stereo, 8–48 kHz. 16 kHz mono 16-bit PCM is preferred. |
| `GET /devices/{device_id}/audio/{upload_id}` | | Whether an acknowledged chunk was kept, and its transcription status. |

Every upload sends three headers:

| Header | Value |
| --- | --- |
| `Idempotency-Key` | A UUID the device generates once per upload and reuses for every retry of it. |
| `X-Capture-Sequence` | 0, 1, 2, … separately for frames and for audio. Stored for diagnostics. |
| `X-Captured-At` | The capture time from the device clock, ISO 8601 with a timezone, e.g. `2026-03-01T12:00:00.250Z`. For audio, the time of the first sample. At most 5 minutes ahead of the server clock. |

### The response

Both upload routes return the same shape (`frame_person_in_view.json`,
`audio_conversation_started.json`):

- `person_id` and `brief`: the person in view according to the latest face
  check, and their full brief, identical to `GET /people/{person_id}/briefing`
  (see [briefings](../briefings/README.md)). Both are `null` when no one is in
  view. The glasses apply their own display mode; fetch more facts from
  `GET /people/{id}/facts`.
- `conversation`: the device's current conversation, or `null`. `status` is
  `provisional` during the first minute and `qualified` after.
- `ordering`: `in_order`, or `late` for an upload older than one already applied
  (`frame_late.json`). A late upload changes no conversation boundaries.
- `duplicate`: `true` when the `Idempotency-Key` was already processed. Nothing is
  applied twice; the response repeats the original outcome with a fresh brief
  (`audio_duplicate.json`).
- Frames: `faces_detected`. Audio: `audio.speech_seconds`, `audio.retained`
  (`false` when there was no speech in a conversation, so the audio was not
  kept; `audio_no_speech.json`), and `audio.transcription_status`.

A `200` means the upload is stored in the database (and audio on disk). It does
not mean the audio has been transcribed: transcription and memory extraction
run after the response, so they never hold up capture. Poll
`GET /devices/{device_id}/audio/{upload_id}` if you need to know
(`audio_status.json`): `pending`, `processing`, `complete`, `failed` (retried up
to 3 times), or `not_retained`.

## Conversations

These are the agreed prototype rules. All times are capture times.

- **One partner.** When several faces are visible, the largest one is the
  partner. Face recognition reuses the person IDs already stored.
- **Start** at the first detected speech while a person is visible. Visible
  means the latest face check at or before the speech is at most 10 s old and
  shows a person, or, failing that, the first check within 5 s after it does.
- **Presence** is inferred between two consecutive checks that show the same
  person. A missing check (a transport outage) is not a failure.
- **Qualify** when first-to-last speech spans at least 60 s and the face was
  confirmed through that point. Trailing silence never counts.
- **End** at the first face check with no face or a different person (ends at
  that check), or after 60 s without speech (ends at the last speech). The next
  speech starts a new conversation, with no cooldown.
- **Provisional** conversations are readable as soon as their first chunk is
  transcribed. If one ends before qualifying, it is deleted with its transcript
  and audio while the server handles that device's next request. There is no
  scheduled cleanup, so if a device never sends another request, its last
  provisional conversation can remain. Each device has at most one provisional
  conversation.
- **Qualified** conversations keep the same ID and everything captured since
  their first speech. They keep growing until they end; then memories
  (summary, facts) are extracted once, and the conversation links to the
  resulting episode (`episode_id`).

## Retries, offline queues, and ordering

- Keep one queue per stream (frames, audio) and upload each in capture order.
  Retry the head of a queue, with the same `Idempotency-Key`, until it gets a
  `2xx` or a `4xx` other than `408`/`429`. After an offline period, drain the
  queues in order; delayed uploads with their original `X-Captured-At` give the
  same result as live ones.
- Frames and audio may arrive in either order relative to each other. Speech
  that arrives before the frame that shows who was there waits for that frame
  (up to 60 s of audio). Speech captured after a failed face check that arrived
  before that check is moved out of the ended conversation.
- A `late` frame is acknowledged and ignored. `late` audio is added only to a
  conversation that still exists and covers its time. Late uploads never
  recreate a deleted conversation or start one in the past, and never move
  speech between people.
- Reusing an `Idempotency-Key` for a different upload (different kind,
  sequence, or capture time) returns `409` (`error_idempotency_conflict.json`).

## Reading captured transcripts

Owner-scoped reads of the conversations above, provisional ones included. The
saved memories made from them (episodes, summaries, facts) are #35's read API;
these routes are the raw captures behind them.

| Route | Use |
| --- | --- |
| `GET /transcripts/conversations?limit=20&cursor=…` | Newest first, across the owner's devices. Follow `next_cursor` until it is `null`. |
| `GET /transcripts/conversations/{id}` | One conversation and its transcript segments in capture order. |
| `GET /transcripts/search?q=…&limit=20` | Segments containing `q`, case-insensitive, newest first. |

`status` tells provisional (may still be deleted) from qualified conversations;
show them differently. `transcription_pending` is `true` while some of the
conversation's audio is still being transcribed. `display_name` is `null` for
an unnamed person, as in briefs. `speaker` is `user`, `interlocutor`, or
`unknown`; the default transcriber does not attribute speakers yet (#50).

## Errors

| Status | When | Fixture |
| --- | --- | --- |
| 401 | Missing or malformed `X-Owner-Id`, or no such user | `error_unknown_owner.json` |
| 404 | Unknown audio upload, or another owner's; unknown conversation | `error_upload_not_found.json` |
| 409 | `Idempotency-Key` reused for a different upload | `error_idempotency_conflict.json` |
| 413 | Body over the size limit | |
| 415 | Wrong `Content-Type` | `error_unsupported_media_type.json` |
| 422 | Missing or malformed headers, capture time without a timezone or in the future, an undecodable image or WAV, audio outside 0.5–15 s | `error_invalid_capture_time.json` |
| 400 | Malformed transcript cursor | |
| 503 | Face recognition or speech detection is not available on this server. Retry later with the same key. | |

## Coordination

- **Incremental ASR (#50)** replaces the default transcriber, which transcribes
  each detected speech span of a chunk with Whisper and leaves speakers
  `unknown`. It plugs in through `ChunkTranscriber` in
  `backend/app/services/device_intake.py`. Results are placed by capture time,
  so text for a deleted conversation is dropped instead of recreating it.
- **New faces (#54)** are still saved as people on first sight. #54 moves that
  to qualification and deletes the samples of short conversations.
- **Read APIs (#35)** and the phone app (#48, #51) can use the transcript routes
  for recent history and search.

## Updating fixtures

After an intended contract change:

```sh
UPDATE_CONTRACT_FIXTURES=1 python -m pytest backend/tests/test_device_api.py
```

Review the JSON diff before you commit it, because client teams build against it.

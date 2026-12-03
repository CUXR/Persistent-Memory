# Database structure

SQLAlchemy models in `app/models/` are the application schema. Alembic revisions
`0001_baseline`, `0002_audio_memory`, `0003_voice_discovery`, and
`0004_device_intake` establish the schema and add audio support,
voice-discovery provenance, and device intake.

## Upgrading a database created before migrations

For a database created by `create_all` with no Alembic version, back it up and
confirm its schema matches `0001_baseline`, then run from the repository root:

```sh
alembic -c backend/alembic.ini stamp 0001_baseline
alembic -c backend/alembic.ini upgrade head
```

Do not stamp an empty or different schema. The baseline uses 512-dimensional
face vectors; databases with a custom `EMBEDDING_DIMENSION` need a tailored
migration. Existing voice vectors with missing or incompatible model metadata
need re-enrollment.

## People and voice profiles

`users` identifies the wearer. `people.user_id` identifies the owner of an
interlocutor record. Both tables have names and timestamps, plus nullable
`voice_embedding` and `voice_embedding_model` columns. Wearer enrollment and
automatic interlocutor discovery each write a
normalized 512-dimensional `pyannote/embedding` vector and its model ID together.
PostgreSQL uses `vector(512)`; SQLite tests use JSON arrays. Missing profiles are
allowed. The face recognizer creates a person with a stable UUID and placeholder
name for a new face; audio then fills that same person's missing voice profile
from ordinary speech. Audio never creates its own person records.

People additionally have face vectors and model metadata, `last_seen_at`, and
legacy `face_key`, `voice_key`, and `persona90` fields. The audio path uses the
actual voice vector, never `voice_key`. Face dimensions remain configurable;
voice dimensions are fixed by the selected embedding model. Existing voice
vectors with missing or incompatible model metadata need re-enrollment.

## Retained audio jobs

`audio_jobs.id` is also the recording UUID. A job belongs to a `user_id` and one
selected `person_id`; neither can be reassigned by registering the same ID again.

| Column | Meaning |
| --- | --- |
| `recording` | JSON manifest: UUID, absolute WAV path, timezone-aware recording start, 16 kHz sample rate, sample count. Audio bytes remain on disk. |
| `status` | `pending`, `processing`, `complete`, `failed`, `needs_review`, or `no_speech`. |
| `stage`, `error` | Current/failed processing stage and diagnostic message. |
| `attempt_id` | UUID of the worker claim; stale workers cannot update or commit the job. |
| `dialog` | Structured turns and per-segment transcription errors. Turns retain diarization speaker ID, role, person ID when identified, similarity, recording-relative times, text, and ASR confidence. |
| `voice_discovery` | Speaker ID and profile first learned from this recording. Saved atomically with the person's initial voice profile and preserved across retries. |
| `transcript` | Readable named dialog, retained even when review is required. |
| `result`, `episode_id` | Committed ingestion result and episode reference; used for idempotent retries. |

When exactly one unknown speaker remains after wearer matching, a missing partner
profile can be learned from clean speech clearly distinct from the wearer. It is
attached to the person ID already supplied by the face tracker. Existing profiles
are not overwritten, and stale job attempts cannot save a profile. Discovery
turns carry `attribution_method="conversation"` and no independent voice-match
score; later recordings can use `voice_match` against that stored profile.

Jobs with unresolved identities, cross-talk of 1 second or more, or no confirmed interlocutor are
retained for review without LLM memory extraction. Failed jobs keep their audio
and any assembled dialog. Terminal successful jobs are not reprocessed. Job
foreign keys prevent silently deleting referenced users, people, or episodes;
any future deletion workflow must handle the associated job and file explicitly.

## Device intake

Uploads from the glasses (#49; contract in `docs/contracts/devices/`). All times
are device capture times in UTC.

| Table | Meaning |
| --- | --- |
| `capture_devices` | One row per owner and device ID. Every request locks it, so requests for a device apply one at a time. Holds the latest face check (`last_frame_at`, `last_frame_person_id`), audio received through (`audio_through`), and `boundary_at`, before which no conversation may start. |
| `device_face_checks` | Recent in-order face checks: time and recognized person, or null for no face. Pruned to the last two minutes before the device's boundary or audio. |
| `device_uploads` | Idempotency ledger, unique by device and `Idempotency-Key`. Kept when conversations are deleted, so retries are acknowledged rather than reapplied. |
| `device_audio_chunks` | Retained audio: the WAV path, chunk-relative speech spans, and transcription status, attempts, and claim. Deleted, with its file, once no speech span uses it. |
| `device_conversations` | One partner per conversation. `provisional` or `qualified`; start, last speech, face confirmed through, end and reason; memory extraction status and resulting `episode_id`. A partial unique index allows one provisional conversation per device. |
| `device_speech_spans` | Detected speech with absolute times. Drives qualification and silence. A null `conversation_id` means the speech is waiting for the face check that shows who was there. |
| `device_transcript_segments` | Transcribed text placed in the conversation whose time window contains it; readable immediately. |

Deleting a provisional conversation deletes its spans, segments, and any chunks
left unused, and the files after the transaction commits. Qualified
conversations are never deleted by intake.

## Conversation memory

- `episodes`: owner, primary interlocutor, start/end, complete transcript,
  summary, and importance score.
- `episode_participants`: episode/person association.
- `person_summaries`: interlocutor summary with source episode and time range.
- `person_facts`: fact text, category (`visual_descriptor`, `affiliation`, or
  `hobby`), confidence, and source episode; optional source and validity dates.
- `person_edges`: directed relation between two known people, confidence, and
  source episode, unique by source/relation/destination.
- `user_facts`: stored wearer facts supplied as context during extraction.

The conversation writer commits all extracted memory rows together with the
audio job's completion. Fact deduplication normalizes case and whitespace.
Relationships resolve existing people by name and require the same owner.
Older recordings do not move `last_seen_at` backwards.

`person_aliases` and `person_prefs` remain legacy tables; name resolution and the
audio ingestion path do not use them. This migration preserves existing data
rather than dropping unrelated tables.

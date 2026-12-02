from __future__ import annotations

from datetime import datetime, timezone
import logging
from decimal import Decimal
from typing import Optional
from uuid import UUID

from sqlalchemy import create_engine, delete, func, or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased, selectinload, sessionmaker

from ..core.config import get_settings
from ..core.database import Base, make_session_factory
from ..models.episode import Episode
from ..models.memory import Alias, Edge, EpisodeParticipant, Pref, Summary
from ..models.person import Person, PersonFact
from ..models.user import User, UserFact
from ..schema.browser import (
    ConversationDetailOut,
    ConversationParticipantOut,
    PersonListItemOut,
    RecentConversationOut,
)
from ..schema.memory import (
    EdgeIn,
    EdgeOut,
    EpisodeIn,
    FactIn,
    FactOut,
    PersonIn,
    PersonOut,
    PrefIn,
    PrefOut,
    ProfileContext,
    SummaryIn,
    SummaryOut,
)

logger = logging.getLogger("app.crud.memory_store")
settings = get_settings()

# Priority order for categorized facts used to build resolver hints.
FACT_CATEGORY_PRIORITY = ("visual_descriptor", "affiliation", "hobby")

# Number of most recent facts surfaced on people-list cards.
TOP_FACTS_PER_PERSON = 2


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize to an aware UTC datetime.

    Naive values (as SQLite returns them) are treated as UTC; aware values with
    another offset are converted, so storage and comparisons are offset-safe.
    """

    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    normalized = _as_utc(dt)
    return None if normalized is None else normalized.isoformat()


def _decimal(value: float | None) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value))


def _float(value: Decimal | None) -> float:
    if value is None:
        return 1.0
    return float(value)


def _split_name(name: str) -> tuple[str, str, str]:
    cleaned = name.strip()
    parts = cleaned.split(maxsplit=1)
    first_name = parts[0]
    last_name = parts[1] if len(parts) > 1 else ""
    return first_name, last_name, cleaned


def _display_name(display_name: str | None, first_name: str, last_name: str) -> str:
    if display_name:
        return display_name
    return f"{first_name} {last_name}".strip()


class MemoryStore:
    """Typed, deterministic memory access layer over the project schema."""

    def __init__(self, db_url: str | None = None, owner_user_id: UUID | None = None) -> None:
        """Create a store bound to a database URL and owner user.

        Args:
            db_url: Override for the configured database URL.
            owner_user_id: UUID of the user that owns all memory records
                created and queried through this store. Application code
                always passes it, and that user must exist. When it is
                omitted the store adopts the oldest user, creating a default
                owner in an empty database (single-user scripts and tests).
        """

        self._db_url = db_url or settings.database_url
        self._owner_user_id = owner_user_id
        self._engine: Optional[Engine] = None
        self._Session: Optional[sessionmaker[Session]] = None
        logger.info("MemoryStore created (owner=%s)", owner_user_id)

    @property
    def owner_user_id(self) -> UUID | None:
        """Return the active owner UUID, or ``None`` until one is resolved/created."""

        return self._owner_user_id

    def initialize(self, create_schema: bool = True) -> None:
        """Initialize the SQLAlchemy engine and create tables when requested."""

        self._engine = create_engine(self._db_url, future=True)
        self._Session = sessionmaker(
            bind=self._engine,
            autoflush=False,
            expire_on_commit=False,
            future=True,
        )
        if create_schema:
            Base.metadata.create_all(self._engine)
        logger.info("Database initialized")

    @classmethod
    def from_engine(cls, engine: Engine, owner_user_id: UUID) -> "MemoryStore":
        """Create a request-scoped store that reuses an existing SQLAlchemy engine.

        An explicit owner is required so API code can never fall through to the
        implicit "first or newly created user" owner resolution.
        """

        if owner_user_id is None:
            raise ValueError("from_engine requires an explicit owner_user_id")
        store = cls(str(engine.url), owner_user_id=owner_user_id)
        store._engine = engine
        store._Session = make_session_factory(engine)
        return store

    def close(self) -> None:
        """Dispose the SQLAlchemy engine and clear the session factory."""

        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
            self._Session = None
            logger.info("Database connection closed")

    @property
    def Session(self) -> sessionmaker[Session]:
        """Return the configured session factory after initialization."""

        if self._Session is None:
            raise RuntimeError("MemoryStore not initialized - call .initialize() first")
        return self._Session

    def upsert_person(
        self,
        name: str,
        face_key: Optional[str] = None,
        voice_key: Optional[str] = None,
        persona90: Optional[list[float]] = None,
        *,
        aliases: Optional[list[str]] = None,
    ) -> PersonOut:
        """Create or update an interlocutor for the current owner.

        The lookup is case-insensitive on the person's display name within the
        active owner scope. When a matching person already exists, the supplied
        keys and persona vector are updated. ``aliases`` replaces the person's
        alias list when given (``[]`` clears it); ``None`` leaves it untouched.
        """

        data = PersonIn(
            name=name,
            aliases=aliases or [],
            face_key=face_key,
            voice_key=voice_key,
            persona90=persona90 or [],
        )
        persona_supplied = persona90 is not None

        with self.Session() as session:
            try:
                with session.begin():
                    owner = self._get_or_create_owner(session)
                    person = session.scalar(
                        select(Person).where(
                            Person.user_id == owner.id,
                            func.lower(func.coalesce(Person.display_name, "")) == data.name.lower(),
                        )
                    )

                    if person is None:
                        first_name, last_name, display_name = _split_name(data.name)
                        person = Person(
                            user_id=owner.id,
                            first_name=first_name,
                            last_name=last_name,
                            display_name=display_name,
                            face_key=data.face_key,
                            voice_key=data.voice_key,
                            persona90=data.persona90,
                        )
                        session.add(person)
                        session.flush()
                        logger.debug("Inserted person id=%s name=%s", person.id, data.name)
                    else:
                        if data.face_key is not None:
                            person.face_key = data.face_key
                        if data.voice_key is not None:
                            person.voice_key = data.voice_key
                        if persona_supplied:
                            person.persona90 = data.persona90
                        first_name, last_name, display_name = _split_name(data.name)
                        person.first_name = first_name
                        person.last_name = last_name
                        person.display_name = display_name
                        person.updated_at = datetime.now(timezone.utc)
                        session.flush()
                        logger.debug("Updated person id=%s name=%s", person.id, data.name)

                    if aliases is not None:
                        session.execute(delete(Alias).where(Alias.person_id == person.id))
                        for alias in data.aliases:
                            session.add(Alias(person_id=person.id, alias=alias))

                return self._load_person(session, person.id)
            except IntegrityError as exc:
                raise ValueError(f"Unable to upsert person '{name}': {exc.orig}") from exc

    def list_people(self) -> list[Person]:
        """Return all people for the current owner."""

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                people = list(
                    session.scalars(
                        select(Person)
                        .options(selectinload(Person.aliases))
                        .where(Person.user_id == owner.id)
                        .order_by(Person.created_at.asc())
                    ).all()
                )
            return people

    def resolve_person_by_name(self, text: str) -> Optional[PersonOut]:
        """Resolve a person by display name only for the current owner."""

        cleaned = text.strip()
        if not cleaned:
            return None

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                person = session.scalar(
                    select(Person).where(
                        Person.user_id == owner.id,
                        func.lower(func.coalesce(Person.display_name, "")) == cleaned.lower(),
                    )
                )

            if person is None:
                return None

            return self._load_person(session, person.id)

    def resolve_person_by_name_or_alias(self, text: str) -> Optional[PersonOut]:
        """Resolve a person by display name or alias for the current owner."""

        cleaned = text.strip()
        if not cleaned:
            return None

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                person = session.scalar(
                    select(Person)
                    .outerjoin(Alias, Alias.person_id == Person.id)
                    .where(
                        Person.user_id == owner.id,
                        or_(
                            func.lower(func.coalesce(Person.display_name, "")) == cleaned.lower(),
                            func.lower(Alias.alias) == cleaned.lower(),
                        ),
                    )
                    .limit(1)
                )

            if person is None:
                logger.debug("resolve_person: no match for '%s'", cleaned)
                return None

            logger.debug("resolve_person: '%s' -> id=%s", cleaned, person.id)
            return self._load_person(session, person.id)

    def write_episode(
        self,
        time_start: datetime,
        time_end: datetime,
        transcript: str = "",
        summary: str = "",
        participants: Optional[list[UUID]] = None,
    ) -> UUID:
        """Insert a conversation episode and its participant links."""

        data = EpisodeIn(
            time_start=time_start,
            time_end=time_end,
            transcript=transcript,
            summary=summary,
            participant_ids=participants or [],
        )

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                ordered_participants = list(dict.fromkeys(data.participant_ids))
                if not ordered_participants:
                    raise ValueError("write_episode requires at least one participant")
                self._assert_people_exist(session, ordered_participants, owner.id)

                episode = Episode(
                    user_id=owner.id,
                    person_id=ordered_participants[0],
                    start_time=_as_utc(data.time_start),
                    end_time=_as_utc(data.time_end),
                    transcript=data.transcript,
                    dialogue_summary=data.summary,
                )
                session.add(episode)
                session.flush()

                seen_at = _as_utc(data.time_end or data.time_start)
                for participant_id in ordered_participants:
                    participant = session.get(Person, participant_id)
                    if participant is not None:
                        previous = _as_utc(participant.last_seen_at)
                        if previous is None or previous < seen_at:
                            participant.last_seen_at = seen_at
                    session.add(EpisodeParticipant(episode_id=episode.id, person_id=participant_id))

                episode_id = episode.id

            logger.debug("Wrote episode id=%s", episode_id)
            return episode_id

    def write_fact(
        self,
        person_id: UUID,
        fact_text: str,
        confidence: float = 1.0,
        fact_category: Optional[str] = "general",
        episode_id: Optional[UUID] = None,
        valid_from: Optional[datetime] = None,
        valid_to: Optional[datetime] = None,
        *,
        source: Optional[UUID] = None,
        embedding: Optional[list[float]] = None,
    ) -> UUID:
        """Persist a structured fact about a person.

        ``episode_id`` is the episode the fact was learned from; ``source`` is
        accepted as another name for it. ``fact_category`` defaults to
        ``"general"``; pass ``None`` to store the fact uncategorized.

        Returns:
            The UUID of the created fact row.
        """

        if source is not None and episode_id is not None and source != episode_id:
            raise ValueError("write_fact received conflicting source and episode_id values")

        data = FactIn(
            person_id=person_id,
            fact_text=fact_text,
            confidence=confidence,
            fact_category=fact_category,
            episode_id=source or episode_id,
            embedding=embedding,
            valid_from=valid_from,
            valid_to=valid_to,
        )

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                self._assert_person_exists(session, data.person_id, owner.id)
                self._assert_episode_exists(session, data.episode_id, owner.id)

                row = PersonFact(
                    person_id=data.person_id,
                    fact_text=data.fact_text,
                    fact_category=data.fact_category,
                    embedding=data.embedding,
                    confidence=_decimal(data.confidence),
                    source_episode_id=data.episode_id,
                    valid_from=data.valid_from,
                    valid_to=data.valid_to,
                )
                session.add(row)
                session.flush()
                fact_id = row.id

            logger.debug("Wrote fact id=%s for person=%s", fact_id, data.person_id)
            return fact_id

    def write_pref(
        self,
        person_id: UUID,
        pref_text: str,
        confidence: float = 1.0,
        episode_id: Optional[UUID] = None,
    ) -> UUID:
        """Persist a preference remembered about a person."""

        data = PrefIn(
            person_id=person_id,
            pref_text=pref_text,
            confidence=confidence,
            episode_id=episode_id,
        )

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                self._assert_person_exists(session, data.person_id, owner.id)
                self._assert_episode_exists(session, data.episode_id, owner.id)

                row = Pref(
                    person_id=data.person_id,
                    pref_text=data.pref_text,
                    confidence=_decimal(data.confidence),
                    episode_id=data.episode_id,
                )
                session.add(row)
                session.flush()
                pref_id = row.id

            logger.debug("Wrote pref id=%s for person=%s", pref_id, data.person_id)
            return pref_id

    def write_summary(
        self,
        person_id: UUID,
        summary_text: str,
        episode_time_start: Optional[datetime] = None,
        episode_time_end: Optional[datetime] = None,
        episode_id: Optional[UUID] = None,
    ) -> UUID:
        """Persist a summary slice for a person."""

        data = SummaryIn(
            person_id=person_id,
            summary_text=summary_text,
            episode_time_start=episode_time_start,
            episode_time_end=episode_time_end,
            episode_id=episode_id,
        )

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                self._assert_person_exists(session, data.person_id, owner.id)
                self._assert_episode_exists(session, data.episode_id, owner.id)

                row = Summary(
                    person_id=data.person_id,
                    summary_text=data.summary_text,
                    episode_time_start=data.episode_time_start,
                    episode_time_end=data.episode_time_end,
                    episode_id=data.episode_id,
                )
                session.add(row)
                session.flush()
                summary_id = row.id

            logger.debug("Wrote summary id=%s for person=%s", summary_id, data.person_id)
            return summary_id

    def write_edge(
        self,
        src_id: UUID,
        relation: str,
        dst_id: UUID,
        confidence: float = 1.0,
        episode_id: Optional[UUID] = None,
    ) -> UUID:
        """Create or update a directed relationship between two people."""

        data = EdgeIn(
            src_id=src_id,
            relation=relation,
            dst_id=dst_id,
            confidence=confidence,
            episode_id=episode_id,
        )

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                self._assert_person_exists(session, data.src_id, owner.id)
                self._assert_person_exists(session, data.dst_id, owner.id)
                self._assert_episode_exists(session, data.episode_id, owner.id)

                edge = session.scalar(
                    select(Edge).where(
                        Edge.src_id == data.src_id,
                        Edge.relation == data.relation,
                        Edge.dst_id == data.dst_id,
                    )
                )

                if edge is None:
                    edge = Edge(
                        src_id=data.src_id,
                        relation=data.relation,
                        dst_id=data.dst_id,
                        confidence=_decimal(data.confidence),
                        episode_id=data.episode_id,
                    )
                    session.add(edge)
                    session.flush()
                else:
                    edge.confidence = _decimal(data.confidence)
                    edge.episode_id = data.episode_id
                    session.flush()

                edge_id = edge.id

            logger.debug(
                "Wrote edge id=%s: person %s -[%s]-> person %s",
                edge_id,
                data.src_id,
                data.relation,
                data.dst_id,
            )
            return edge_id

    def get_user_facts(self) -> list[str]:
        """Return all fact texts stored for the current owner user."""

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                rows = session.scalars(
                    select(UserFact.fact_text)
                    .where(UserFact.user_id == owner.id)
                    .order_by(UserFact.created_at.asc())
                ).all()
            return list(rows)

    def get_disambiguation_hints(self, person_id: UUID) -> dict[str, list[str]]:
        """Return categorized fact texts used to disambiguate same-name people."""

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                self._assert_person_exists(session, person_id, owner.id)
                rows = session.execute(
                    select(PersonFact.fact_category, PersonFact.fact_text)
                    .where(
                        PersonFact.person_id == person_id,
                        PersonFact.fact_category.isnot(None),
                    )
                    .order_by(PersonFact.created_at.desc())
                ).all()

            hints: dict[str, list[str]] = {}
            for category in FACT_CATEGORY_PRIORITY:
                texts = [text for fact_category, text in rows if fact_category == category]
                if texts:
                    hints[category] = texts

            return hints

    def get_profile_context(self, person_id: UUID) -> ProfileContext:
        """Return the stored profile bundle for one person."""

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                person = self._get_person(session, person_id, owner.id)

                facts_rows = session.scalars(
                    select(PersonFact)
                    .where(PersonFact.person_id == person_id)
                    .order_by(PersonFact.created_at.desc())
                ).all()

                prefs_rows = session.scalars(
                    select(Pref).where(Pref.person_id == person_id).order_by(Pref.created_at.desc())
                ).all()

                summaries_rows = session.scalars(
                    select(Summary)
                    .where(Summary.person_id == person_id)
                    .order_by(Summary.created_at.desc())
                ).all()

                dst_person = aliased(Person)
                edge_rows = session.execute(
                    select(Edge, func.coalesce(dst_person.display_name, dst_person.first_name))
                    .join(dst_person, dst_person.id == Edge.dst_id)
                    .where(Edge.src_id == person_id)
                    .order_by(Edge.created_at.desc())
                ).all()

            facts = [
                FactOut(
                    id=row.id,
                    fact_text=row.fact_text,
                    confidence=_float(row.confidence),
                    fact_category=row.fact_category,
                    episode_id=row.source_episode_id,
                    source=row.source_episode_id,
                    embedding=row.embedding,
                    valid_from=_iso(row.valid_from),
                    valid_to=_iso(row.valid_to),
                    created_at=_iso(row.created_at) or "",
                )
                for row in facts_rows
            ]

            prefs = [
                PrefOut(
                    id=row.id,
                    pref_text=row.pref_text,
                    confidence=_float(row.confidence),
                    episode_id=row.episode_id,
                    created_at=_iso(row.created_at) or "",
                )
                for row in prefs_rows
            ]

            summaries = [
                SummaryOut(
                    id=row.id,
                    summary_text=row.summary_text,
                    episode_time_start=_iso(row.episode_time_start),
                    episode_time_end=_iso(row.episode_time_end),
                    episode_id=row.episode_id,
                    created_at=_iso(row.created_at) or "",
                )
                for row in summaries_rows
            ]

            edges = [
                EdgeOut(
                    id=edge.id,
                    relation=edge.relation,
                    dst_id=edge.dst_id,
                    dst_name=dst_name or "",
                    confidence=_float(edge.confidence),
                    episode_id=edge.episode_id,
                    created_at=_iso(edge.created_at) or "",
                )
                for edge, dst_name in edge_rows
            ]

            return ProfileContext(
                facts=facts,
                prefs=prefs,
                summaries=summaries,
                edges_from=edges,
                persona90=person.persona90 or [],
            )

    def list_recent_conversations(self, limit: int = 20) -> list[RecentConversationOut]:
        """Return recent episode summaries for the current owner user."""

        if limit <= 0:
            raise ValueError("limit must be >= 1")

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                episodes = list(
                    session.scalars(
                        select(Episode)
                        .where(Episode.user_id == owner.id)
                        .order_by(Episode.start_time.desc(), Episode.created_at.desc(), Episode.id.asc())
                        .limit(limit)
                    ).all()
                )

                if not episodes:
                    return []

                participants_by_episode = self._load_episode_participants(session, episodes, owner.id)

            return [
                RecentConversationOut(
                    id=episode.id,
                    started_at=_iso(episode.start_time) or "",
                    ended_at=_iso(episode.end_time),
                    summary=episode.dialogue_summary or "",
                    participants=[
                        ConversationParticipantOut(id=person_id, name=name)
                        for person_id, name in participants_by_episode.get(episode.id, [])
                    ],
                )
                for episode in episodes
            ]

    def get_conversation_detail(self, episode_id: UUID) -> ConversationDetailOut:
        """Return one episode with its transcript and participant overview cards."""

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                episode = session.scalar(
                    select(Episode).where(Episode.id == episode_id, Episode.user_id == owner.id)
                )
                if episode is None:
                    raise ValueError(f"Episode id={episode_id} not found")

                participants = self._load_episode_participants(session, [episode], owner.id).get(episode.id, [])
                participant_ids = [person_id for person_id, _ in participants]
                cards = self._build_people_overview(session, owner.id, person_ids=participant_ids, limit=None)

            cards_by_id = {card.id: card for card in cards}
            return ConversationDetailOut(
                id=episode.id,
                started_at=_iso(episode.start_time) or "",
                ended_at=_iso(episode.end_time),
                summary=episode.dialogue_summary or "",
                transcript=episode.transcript or "",
                participants=[cards_by_id[pid] for pid in participant_ids if pid in cards_by_id],
            )

    def get_person(self, person_id: UUID) -> PersonOut:
        """Load an explicitly selected person within the current owner scope."""

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                self._assert_person_exists(session, person_id, owner.id)
            return self._load_person(session, person_id)

    def list_people_overview(
        self,
        limit: int | None = 100,
        person_ids: Optional[list[UUID]] = None,
    ) -> list[PersonListItemOut]:
        """Return lightweight people-list cards for the current owner user.

        Cards are ordered most-recently-seen first. When ``person_ids`` is given
        only those people are returned; ids that do not belong to the owner are
        silently skipped. ``limit=None`` returns every matching person.
        """

        if limit is not None and limit <= 0:
            raise ValueError("limit must be >= 1")

        with self.Session() as session:
            with session.begin():
                owner = self._get_or_create_owner(session)
                return self._build_people_overview(session, owner.id, person_ids=person_ids, limit=limit)

    def _load_episode_participants(
        self,
        session: Session,
        episodes: list[Episode],
        owner_id: UUID,
    ) -> dict[UUID, list[tuple[UUID, str]]]:
        """Return owner-scoped ``(person_id, name)`` participants per episode.

        Ordering is deterministic: the episode's primary person first, then the
        remaining participants alphabetically by name (id as a final tie-break).
        Link timestamps are not used because rows written in one flush can share
        the same clock reading.
        """

        episode_ids = [episode.id for episode in episodes]
        primary_by_episode = {episode.id: episode.person_id for episode in episodes}
        rows = session.execute(
            select(
                EpisodeParticipant.episode_id,
                Person.id,
                Person.display_name,
                Person.first_name,
                Person.last_name,
            )
            .join(Person, Person.id == EpisodeParticipant.person_id)
            .where(
                EpisodeParticipant.episode_id.in_(episode_ids),
                Person.user_id == owner_id,
            )
        ).all()

        grouped: dict[UUID, list[tuple]] = {episode_id: [] for episode_id in episode_ids}
        for episode_id, person_id, display_name, first_name, last_name in rows:
            name = _display_name(display_name, first_name, last_name)
            is_primary = primary_by_episode.get(episode_id) == person_id
            grouped[episode_id].append((0 if is_primary else 1, name.lower(), str(person_id), person_id, name))

        return {
            episode_id: [(person_id, name) for _, _, _, person_id, name in sorted(items, key=lambda row: row[:3])]
            for episode_id, items in grouped.items()
        }

    def _build_people_overview(
        self,
        session: Session,
        owner_id: UUID,
        *,
        person_ids: Optional[list[UUID]],
        limit: int | None,
    ) -> list[PersonListItemOut]:
        """Batch-load people cards (aliases, top facts, counts, last seen) in a handful of queries."""

        last_seen_fallback = (
            select(func.max(Episode.start_time))
            .join(EpisodeParticipant, EpisodeParticipant.episode_id == Episode.id)
            .where(EpisodeParticipant.person_id == Person.id, Episode.user_id == owner_id)
            .correlate(Person)
            .scalar_subquery()
        )
        effective_last_seen = func.coalesce(Person.last_seen_at, last_seen_fallback)

        stmt = select(Person, last_seen_fallback).where(Person.user_id == owner_id)
        if person_ids is not None:
            unique_ids = list(dict.fromkeys(person_ids))
            if not unique_ids:
                return []
            stmt = stmt.where(Person.id.in_(unique_ids))
        stmt = stmt.order_by(
            effective_last_seen.desc().nullslast(),
            Person.created_at.desc(),
            Person.id.asc(),
        )
        if limit is not None:
            stmt = stmt.limit(limit)

        people_rows = session.execute(stmt).all()
        if not people_rows:
            return []

        people = [person for person, _ in people_rows]
        fallback_last_seen = {person.id: seen_at for person, seen_at in people_rows}
        ids = [person.id for person in people]

        alias_rows = session.execute(
            select(Alias.person_id, Alias.alias)
            .where(Alias.person_id.in_(ids))
            .order_by(Alias.alias.asc())
        ).all()
        fact_rows = session.execute(
            select(PersonFact.person_id, PersonFact.fact_text)
            .where(PersonFact.person_id.in_(ids))
            .order_by(PersonFact.created_at.desc(), PersonFact.id.asc())
        ).all()
        summary_counts = dict(
            session.execute(
                select(Summary.person_id, func.count(Summary.id))
                .where(Summary.person_id.in_(ids))
                .group_by(Summary.person_id)
            ).all()
        )
        edge_counts = dict(
            session.execute(
                select(Edge.src_id, func.count(Edge.id))
                .where(Edge.src_id.in_(ids))
                .group_by(Edge.src_id)
            ).all()
        )

        aliases_by_person: dict[UUID, list[str]] = {person_id: [] for person_id in ids}
        for person_id, alias in alias_rows:
            aliases_by_person[person_id].append(alias)

        facts_by_person: dict[UUID, list[str]] = {person_id: [] for person_id in ids}
        for person_id, fact_text in fact_rows:
            facts_by_person[person_id].append(fact_text)

        return [
            PersonListItemOut(
                id=person.id,
                name=_display_name(person.display_name, person.first_name, person.last_name),
                aliases=aliases_by_person[person.id],
                last_seen_at=_iso(person.last_seen_at or fallback_last_seen.get(person.id)),
                top_facts=facts_by_person[person.id][:TOP_FACTS_PER_PERSON],
                fact_count=len(facts_by_person[person.id]),
                summary_count=int(summary_counts.get(person.id, 0)),
                relationship_count=int(edge_counts.get(person.id, 0)),
            )
            for person in people
        ]

    def _load_person(self, session: Session, person_id: UUID) -> PersonOut:
        person = self._get_person(session, person_id, person_user_id=None)
        aliases = session.scalars(
            select(Alias.alias).where(Alias.person_id == person_id).order_by(Alias.alias.asc())
        ).all()

        return PersonOut(
            id=person.id,
            name=person.display_name or person.first_name,
            face_key=person.face_key,
            voice_key=person.voice_key,
            persona90=person.persona90 or [],
            aliases=list(aliases),
            created_at=_iso(person.created_at) or "",
            updated_at=_iso(person.updated_at) or "",
        )

    def _get_or_create_owner(self, session: Session) -> User:
        if self._owner_user_id is not None:
            owner = session.get(User, self._owner_user_id)
            if owner is None:
                raise ValueError(f"Owner user id={self._owner_user_id} not found")
            return owner

        owner = session.scalar(select(User).order_by(User.created_at.asc()).limit(1))
        if owner is None:
            owner = User(
                first_name="Memory",
                last_name="Owner",
                display_name="Memory Store Owner",
                username="memory-store-owner",
            )
            session.add(owner)
            session.flush()
            logger.debug("Created default owner user id=%s", owner.id)

        self._owner_user_id = owner.id
        return owner

    def _get_person(self, session: Session, person_id: UUID, person_user_id: UUID | None) -> Person:
        person = session.get(Person, person_id)
        if person is None or (person_user_id is not None and person.user_id != person_user_id):
            raise ValueError(f"Person id={person_id} not found")
        return person

    def _assert_person_exists(self, session: Session, person_id: UUID, owner_id: UUID) -> None:
        person = session.get(Person, person_id)
        if person is None or person.user_id != owner_id:
            raise ValueError(f"Person id={person_id} not found")

    def _assert_episode_exists(
        self,
        session: Session,
        episode_id: Optional[UUID],
        owner_id: UUID,
    ) -> None:
        if episode_id is None:
            return
        episode = session.get(Episode, episode_id)
        if episode is None or episode.user_id != owner_id:
            raise ValueError(f"Episode id={episode_id} not found")

    def _assert_people_exist(self, session: Session, person_ids: list[UUID], owner_id: UUID) -> None:
        if not person_ids:
            return
        unique_ids = list(dict.fromkeys(person_ids))
        existing_ids = set(
            session.scalars(
                select(Person.id).where(Person.user_id == owner_id, Person.id.in_(unique_ids))
            ).all()
        )
        missing = [pid for pid in unique_ids if pid not in existing_ids]
        if missing:
            missing_text = ", ".join(str(pid) for pid in missing)
            raise ValueError(f"Participant person id(s) not found: {missing_text}")

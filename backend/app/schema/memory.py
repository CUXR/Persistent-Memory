"""
backend/app/schema/memory.py
──────────────
Pydantic models for the memory store.

Design notes:
  - "In" models  = what you pass INTO a method  (write inputs)
  - "Out" models = what you get BACK from a method (read outputs)
  - ProfileContext = the composite shape returned by get_profile_context()
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from ..core.config import get_settings

settings = get_settings()

# Categories the extraction model may assign (the structured-output target in
# schema/ingestion.py). Also the categories used for disambiguation hints.
PersonFactCategory = Literal["visual_descriptor", "affiliation", "hobby"]

# Every category the store accepts; mirrors the DB CHECK constraint on
# person_facts.fact_category. A NULL category means "uncategorized".
_FACT_CATEGORIES = {
    "general",
    "visual_descriptor",
    "affiliation",
    "hobby",
    "biographical",
    "relationship",
    "other",
}


def _check_confidence(v: float) -> float:
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"confidence must be in [0, 1], got {v}")
    return v


def _check_persona90(v: list[float]) -> list[float]:
    if len(v) != 0 and len(v) != 90:
        raise ValueError(f"persona90 must have 0 or 90 elements, got {len(v)}")
    return v


def _check_retrieval_embedding(v: list[float] | None) -> list[float] | None:
    if v is None:
        return None
    if len(v) != settings.retrieval_embedding_dimension:
        raise ValueError(
            "embedding must have "
            f"{settings.retrieval_embedding_dimension} elements, got {len(v)}"
        )
    return v


def _normalize_fact_category(v: str) -> str:
    normalized = v.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized == "affilation":
        normalized = "affiliation"
    if normalized not in _FACT_CATEGORIES:
        allowed = ", ".join(sorted(_FACT_CATEGORIES))
        raise ValueError(f"fact_category must be one of: {allowed}")
    return normalized


class PersonIn(BaseModel):
    """Input for upsert_person()."""

    name: str = Field(..., min_length=1, max_length=200)
    aliases: list[str] = Field(default_factory=list)
    face_key: Optional[str] = None
    voice_key: Optional[str] = None
    persona90: list[float] = Field(default_factory=list)

    @field_validator("persona90")
    @classmethod
    def validate_persona90(cls, v: list[float]) -> list[float]:
        return _check_persona90(v)

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, v: list[str]) -> list[str]:
        cleaned = [a.strip() for a in v if a.strip()]
        if len(cleaned) != len(set(a.lower() for a in cleaned)):
            raise ValueError("aliases must be unique (case-insensitive)")
        return cleaned


class EpisodeIn(BaseModel):
    """Input for write_episode()."""

    time_start: datetime
    time_end: datetime
    transcript: str = ""
    summary: str = ""
    participant_ids: list[UUID] = Field(default_factory=list)

    @field_validator("time_end")
    @classmethod
    def end_after_start(cls, v: datetime, info) -> datetime:
        start = info.data.get("time_start")
        if start and v < start:
            raise ValueError("time_end must be >= time_start")
        return v


class FactIn(BaseModel):
    """Input for write_fact() and for facts committed by conversation ingestion."""

    person_id: UUID
    fact_text: str = Field(..., min_length=1)
    confidence: float = 1.0
    fact_category: Optional[str] = None
    episode_id: Optional[UUID] = None
    embedding: list[float] | None = None
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None

    @field_validator("fact_category")
    @classmethod
    def validate_fact_category(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _normalize_fact_category(v)

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        return _check_confidence(v)

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, v: list[float] | None) -> list[float] | None:
        return _check_retrieval_embedding(v)

    @field_validator("valid_to")
    @classmethod
    def valid_range(cls, v: Optional[datetime], info) -> Optional[datetime]:
        start = info.data.get("valid_from")
        if start and v and v < start:
            raise ValueError("valid_to must be >= valid_from")
        return v


class PrefIn(BaseModel):
    """Input for write_pref()."""

    person_id: UUID
    pref_text: str = Field(..., min_length=1)
    confidence: float = 1.0
    episode_id: Optional[UUID] = None

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        return _check_confidence(v)


class SummaryIn(BaseModel):
    """Input for write_summary()."""

    person_id: UUID
    summary_text: str = Field(..., min_length=1)
    episode_time_start: Optional[datetime] = None
    episode_time_end: Optional[datetime] = None
    episode_id: Optional[UUID] = None

    @field_validator("episode_time_end")
    @classmethod
    def summary_end_after_start(cls, v: Optional[datetime], info) -> Optional[datetime]:
        start = info.data.get("episode_time_start")
        if start and v and v < start:
            raise ValueError("episode_time_end must be >= episode_time_start")
        return v


class EdgeIn(BaseModel):
    """Input for write_edge()."""

    src_id: UUID
    relation: str = Field(..., min_length=1, max_length=100)
    dst_id: UUID
    confidence: float = 1.0
    episode_id: Optional[UUID] = None

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        return _check_confidence(v)

    @field_validator("dst_id")
    @classmethod
    def no_self_edges(cls, v: UUID, info) -> UUID:
        if info.data.get("src_id") == v:
            raise ValueError("self-edges are not allowed (src_id == dst_id)")
        return v


class PersonOut(BaseModel):
    id: UUID
    name: str
    face_key: Optional[str]
    voice_key: Optional[str]
    persona90: list[float]
    aliases: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class FactOut(BaseModel):
    """Output shape for one stored fact.

    ``episode_id`` is the episode the fact was learned from. ``source`` is the
    same value under the name the memory browser and retrieval code use; the
    two are kept equal.
    """

    id: UUID
    fact_text: str
    confidence: float
    fact_category: Optional[str] = None
    episode_id: Optional[UUID] = None
    source: Optional[UUID] = None
    embedding: list[float] | None = None
    valid_from: Optional[str]
    valid_to: Optional[str]
    created_at: str

    @field_validator("fact_category")
    @classmethod
    def validate_fact_category(cls, v: Optional[str]) -> Optional[str]:
        return None if v is None else _normalize_fact_category(v)

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, v: list[float] | None) -> list[float] | None:
        return _check_retrieval_embedding(v)

    @model_validator(mode="after")
    def mirror_source_episode(self) -> "FactOut":
        if self.source is None:
            self.source = self.episode_id
        elif self.episode_id is None:
            self.episode_id = self.source
        return self


class PrefOut(BaseModel):
    id: UUID
    pref_text: str
    confidence: float
    episode_id: Optional[UUID]
    created_at: str


class SummaryOut(BaseModel):
    id: UUID
    summary_text: str
    episode_time_start: Optional[str]
    episode_time_end: Optional[str]
    episode_id: Optional[UUID]
    created_at: str


class EdgeOut(BaseModel):
    id: UUID
    relation: str
    dst_id: UUID
    dst_name: str
    confidence: float
    episode_id: Optional[UUID]
    created_at: str


class ProfileContext(BaseModel):
    """Everything stored about one person, returned by get_profile_context()."""

    facts: list[FactOut] = Field(default_factory=list)
    prefs: list[PrefOut] = Field(default_factory=list)
    summaries: list[SummaryOut] = Field(default_factory=list)
    edges_from: list[EdgeOut] = Field(default_factory=list)
    persona90: list[float] = Field(default_factory=list)


class RetrievedPersonContext(BaseModel):
    """Output shape returned by ``retrieve_person_context(person_id, query)``."""

    person_id: UUID
    facts: list[FactOut] = Field(default_factory=list)
    summaries: list[SummaryOut] = Field(default_factory=list)
    edges: list[EdgeOut] = Field(default_factory=list)

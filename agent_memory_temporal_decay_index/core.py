"""Temporal decay, access-frequency reinforcement, and conflict superseding for agent memory."""
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
DEFAULT_HALF_LIFE: Dict[str, float] = {"episodic": 24.0, "semantic": 168.0}


class MemoryIndexError(ValueError):
    """Raised when memory records, timestamps, or queries are invalid."""


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class MemoryRecord:
    """Single episodic or semantic memory entry."""

    memory_id: str
    content: str
    kind: str = "episodic"
    subject: str = ""
    predicate: str = ""
    created_at: float = 0.0
    last_accessed_at: float = 0.0
    access_count: int = 1
    importance: float = 0.5
    half_life_hours: float = 0.0
    superseded_by: Optional[str] = None
    tags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.memory_id or not self.memory_id.strip():
            raise MemoryIndexError("memory_id must be non-empty.")
        if not self.content or not self.content.strip():
            raise MemoryIndexError("content must be non-empty.")
        if self.kind not in DEFAULT_HALF_LIFE:
            raise MemoryIndexError(f"Invalid kind '{self.kind}'. Must be 'episodic' or 'semantic'.")
        if not (0.0 <= self.importance <= 1.0):
            raise MemoryIndexError("importance must be in [0.0, 1.0].")
        if self.access_count < 1:
            raise MemoryIndexError("access_count must be >= 1.")
        if self.half_life_hours <= 0.0:
            object.__setattr__(self, "half_life_hours", DEFAULT_HALF_LIFE[self.kind])
        if isinstance(self.tags, list):
            object.__setattr__(self, "tags", tuple(self.tags))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "kind": self.kind,
            "subject": self.subject,
            "predicate": self.predicate,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "importance": self.importance,
            "half_life_hours": self.half_life_hours,
            "superseded_by": self.superseded_by,
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class MemorySearchResult:
    """Ranked recall hit with retention and relevance decomposition."""

    record: MemoryRecord
    retention_score: float
    relevance_score: float
    combined_score: float
    age_hours: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.record.memory_id,
            "content": self.record.content,
            "kind": self.record.kind,
            "retention_score": round(self.retention_score, 4),
            "relevance_score": round(self.relevance_score, 4),
            "combined_score": round(self.combined_score, 4),
            "age_hours": round(self.age_hours, 2),
            "superseded_by": self.record.superseded_by,
        }


def compute_retention(record: MemoryRecord, now: float) -> float:
    """Compute Ebbinghaus retention in (0, 1] scaled by access frequency and importance."""
    age_hours = max(0.0, now - record.last_accessed_at)
    freq_factor = 1.0 + 0.35 * math.log1p(record.access_count - 1)
    imp_factor = 0.5 + record.importance
    effective_half_life = max(1.0, record.half_life_hours * freq_factor * imp_factor)
    return math.exp(-math.log(2.0) * (age_hours / effective_half_life))


class TemporalMemoryIndex:
    """In-memory temporal decay index with reinforcement and conflict superseding."""

    def __init__(self) -> None:
        self._records: Dict[str, MemoryRecord] = {}
        self._seq: int = 0

    def add(
        self,
        content: str,
        kind: str = "episodic",
        subject: str = "",
        predicate: str = "",
        now: float = 0.0,
        importance: float = 0.5,
        half_life_hours: float = 0.0,
        tags: Tuple[str, ...] = (),
        memory_id: Optional[str] = None,
        supersedes: Optional[str] = None,
    ) -> MemoryRecord:
        """Add a memory and supersede any active record with matching (subject, predicate)."""
        self._seq += 1
        mid = memory_id or f"mem_{self._seq}"
        if mid in self._records:
            raise MemoryIndexError(f"Duplicate memory_id '{mid}'.")
        rec = MemoryRecord(
            memory_id=mid,
            content=content,
            kind=kind,
            subject=subject.strip().lower(),
            predicate=predicate.strip().lower(),
            created_at=now,
            last_accessed_at=now,
            access_count=1,
            importance=importance,
            half_life_hours=half_life_hours,
            tags=tags,
        )
        if supersedes:
            if supersedes not in self._records:
                raise MemoryIndexError(f"Cannot supersede unknown memory_id '{supersedes}'.")
            self._records[supersedes] = replace(self._records[supersedes], superseded_by=mid)

        if rec.subject and rec.predicate:
            for existing_id, existing in list(self._records.items()):
                if (
                    existing.superseded_by is None
                    and existing.subject == rec.subject
                    and existing.predicate == rec.predicate
                ):
                    self._records[existing_id] = replace(existing, superseded_by=mid)

        self._records[mid] = rec
        return rec

    def reinforce(self, memory_id: str, now: float) -> MemoryRecord:
        """Record an access event, resetting age and increasing stability."""
        if memory_id not in self._records:
            raise MemoryIndexError(f"Unknown memory_id '{memory_id}'.")
        rec = self._records[memory_id]
        if now < rec.last_accessed_at:
            raise MemoryIndexError("Reinforcement timestamp cannot precede last_accessed_at.")
        updated = replace(
            rec,
            last_accessed_at=now,
            access_count=rec.access_count + 1,
        )
        self._records[memory_id] = updated
        return updated

    def search(
        self,
        query: str,
        now: float,
        top_k: int = 5,
        include_superseded: bool = False,
        min_retention: float = 0.05,
    ) -> List[MemorySearchResult]:
        """Retrieve memories ranked by lexical relevance weighted by temporal retention."""
        if not query or not query.strip():
            raise MemoryIndexError("Search query must be non-empty.")
        if top_k < 1:
            raise MemoryIndexError("top_k must be >= 1.")
        q_tokens = set(_tokenize(query))
        results: List[MemorySearchResult] = []
        for rec in self._records.values():
            if not include_superseded and rec.superseded_by is not None:
                continue
            retention = compute_retention(rec, now)
            if retention < min_retention:
                continue
            doc_tokens = set(_tokenize(rec.content)) | set(t.lower() for t in rec.tags)
            if rec.subject:
                doc_tokens.update(_tokenize(rec.subject))
            if rec.predicate:
                doc_tokens.update(_tokenize(rec.predicate))
            overlap = len(q_tokens & doc_tokens)
            relevance = overlap / max(1, len(q_tokens))
            if relevance <= 0.0:
                continue
            combined = relevance * (0.35 + 0.65 * retention) * (0.8 + 0.2 * rec.importance)
            results.append(
                MemorySearchResult(
                    record=rec,
                    retention_score=retention,
                    relevance_score=relevance,
                    combined_score=combined,
                    age_hours=max(0.0, now - rec.last_accessed_at),
                )
            )
        results.sort(key=lambda r: (-r.combined_score, r.age_hours, r.record.memory_id))
        return results[:top_k]

    def prune(self, now: float, min_retention: float = 0.1, drop_superseded: bool = True) -> List[str]:
        """Remove decayed or superseded records and return pruned memory IDs."""
        removed: List[str] = []
        for mid, rec in list(self._records.items()):
            if (drop_superseded and rec.superseded_by is not None) or compute_retention(rec, now) < min_retention:
                removed.append(mid)
                del self._records[mid]
        return sorted(removed)

    def count(self) -> int:
        return len(self._records)

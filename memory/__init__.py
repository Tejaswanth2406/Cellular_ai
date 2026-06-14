"""
Memory System: Three-tier memory for the Cellular AI organism.

  Tier 1 — Short-Term Memory (STM):   per-session key-value store
  Tier 2 — Long-Term Memory (LTM):    persistent store with simple
                                       keyword + recency search
                                       (swap for Qdrant in production)
  Tier 3 — Episodic Memory:           trajectory store for self-improvement
                                       (State → Action → Result → Outcome)

Memory is not passive storage.
It exerts "pull" on cell behaviour by influencing what context
the Ribosome receives before executing codons.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from cellular_ai.core.models import MemoryEntry


# ---------------------------------------------------------------------------
# Episodic trace (for self-improvement loop)
# ---------------------------------------------------------------------------

@dataclass
class EpisodicTrace:
    """Records a complete task execution trajectory."""
    task: str
    agent_id: str
    dna_id: str
    actions: list[dict] = field(default_factory=list)   # [{codon_type, result}, ...]
    outcome: Optional[str] = None
    success: bool = False
    reward: float = 0.0
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Short-Term Memory
# ---------------------------------------------------------------------------

class ShortTermMemory:
    """
    Fast, ephemeral key-value store scoped to a single session/conversation.
    Analogous to working memory / the cell's cytoplasm state.
    """

    def __init__(self, capacity: int = 256):
        self._store: dict[str, Any] = {}
        self._capacity = capacity
        self._access_times: dict[str, float] = {}

    def set(self, key: str, value: Any):
        if len(self._store) >= self._capacity:
            oldest = min(self._access_times, key=self._access_times.get)
            del self._store[oldest]
            del self._access_times[oldest]
        self._store[key] = value
        self._access_times[key] = time.time()

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._store:
            self._access_times[key] = time.time()
            return self._store[key]
        return default

    def clear(self):
        self._store.clear()
        self._access_times.clear()

    def __len__(self):
        return len(self._store)


# ---------------------------------------------------------------------------
# Long-Term Memory
# ---------------------------------------------------------------------------

class LongTermMemory:
    """
    Persistent memory with basic keyword + recency search.

    In production: replace _entries with a Qdrant / Weaviate collection
    and swap _keyword_search for a proper vector similarity search.
    """

    def __init__(self):
        self._entries: list[MemoryEntry] = []
        self._lock = asyncio.Lock()

    async def store(
        self,
        content: str,
        agent_id: str,
        tags: Optional[list[str]] = None,
        importance: float = 0.5,
    ) -> str:
        entry = MemoryEntry(
            content=content,
            agent_id=agent_id,
            tags=tags or [],
            importance=importance,
        )
        async with self._lock:
            self._entries.append(entry)
        return entry.id

    async def search(
        self,
        query: str,
        top_k: int = 5,
        tags: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Retrieve the most relevant entries for a query.
        Uses keyword overlap + recency + importance scoring.
        """
        query_words = set(query.lower().split())

        scored: list[tuple[float, MemoryEntry]] = []
        for entry in self._entries:
            # Tag filter
            if tags and not any(t in entry.tags for t in tags):
                continue

            # Keyword overlap
            entry_words = set(entry.content.lower().split())
            overlap = len(query_words & entry_words) / max(len(query_words), 1)

            # Recency decay (half-life ~1 hour)
            age_hours = (time.time() - entry.timestamp) / 3600
            recency = 1.0 / (1.0 + age_hours * 0.5)

            score = 0.6 * overlap + 0.2 * recency + 0.2 * entry.importance
            scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for _, entry in scored[:top_k]:
            entry.access()
            results.append(entry.content)

        return results

    async def get_by_id(self, entry_id: str) -> Optional[MemoryEntry]:
        return next((e for e in self._entries if e.id == entry_id), None)

    async def forget(self, entry_id: str) -> bool:
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.id != entry_id]
        return len(self._entries) < before

    @property
    def size(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Episodic Memory
# ---------------------------------------------------------------------------

class EpisodicMemory:
    """
    Stores task execution trajectories for retrospective self-improvement.

    The self-improvement loop:
      1. Run tasks → store traces
      2. Analyse failures (low reward)
      3. Identify which genes / codons failed
      4. Trigger DNA mutation on relevant cells
    """

    def __init__(self):
        self._traces: list[EpisodicTrace] = []

    def record(self, trace: EpisodicTrace):
        self._traces.append(trace)

    def get_failures(self, limit: int = 10) -> list[EpisodicTrace]:
        failed = [t for t in self._traces if not t.success]
        return sorted(failed, key=lambda t: t.reward)[:limit]

    def get_successes(self, limit: int = 10) -> list[EpisodicTrace]:
        good = [t for t in self._traces if t.success]
        return sorted(good, key=lambda t: t.reward, reverse=True)[:limit]

    def average_reward(self) -> float:
        if not self._traces:
            return 0.0
        return sum(t.reward for t in self._traces) / len(self._traces)

    def summary(self) -> dict:
        total = len(self._traces)
        successes = sum(1 for t in self._traces if t.success)
        return {
            "total_traces": total,
            "successes": successes,
            "failures": total - successes,
            "avg_reward": round(self.average_reward(), 3),
        }


# ---------------------------------------------------------------------------
# Unified Memory System
# ---------------------------------------------------------------------------

class MemorySystem:
    """
    Unified facade over all three memory tiers.
    Cells interact only with this interface.
    """

    def __init__(self):
        self.stm = ShortTermMemory()
        self.ltm = LongTermMemory()
        self.episodic = EpisodicMemory()

    # Convenience pass-throughs used by Cell codon handlers

    async def store(self, content: str, agent_id: str, tags: Optional[list[str]] = None) -> str:
        return await self.ltm.store(content, agent_id, tags=tags)

    async def search(self, query: str, top_k: int = 5) -> list[str]:
        return await self.ltm.search(query, top_k=top_k)

    def set_context(self, key: str, value: Any):
        self.stm.set(key, value)

    def get_context(self, key: str, default: Any = None) -> Any:
        return self.stm.get(key, default)

    def record_trace(self, trace: EpisodicTrace):
        self.episodic.record(trace)

    def status(self) -> dict:
        return {
            "stm_entries": len(self.stm),
            "ltm_entries": self.ltm.size,
            "episodic": self.episodic.summary(),
        }

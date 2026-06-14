"""
Attractor Memory
================
Memory is not storage. Memory is pull on behavior space.

Instead of retrieval:
  Current Query → Search → Return records

We use attraction:
  Current Query → Find closest stable past trajectories
               → Pull system toward similar solution manifolds

High-mass memories (well-verified, frequently accessed) are strong attractors.
Low-mass memories decay and fall out of the field.
"""

from __future__ import annotations
import json
import math
import os
import time
import uuid
from pathlib import Path
from core.models import MemoryRecord, CognitiveTrajectory
from core.config import MemoryConfig


class AttractorMemory:
    """
    Three-layer memory system:
      STM  — Short-Term Memory (in-process, bounded ring buffer)
      LTM  — Long-Term Memory (JSON-persisted, vector-simulated)
      Episodic — Full trajectory records

    Memory is geography. Concepts are visited, not retrieved.
    """

    def __init__(self, config: MemoryConfig):
        self.config = config
        self._stm: list[MemoryRecord] = []          # Ring buffer
        self._ltm: dict[str, MemoryRecord] = {}     # Key → record
        self._episodic: list[dict] = []             # Raw trajectory logs
        self._initialized = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def initialize(self):
        """Load persisted memory from disk."""
        Path("memory_store").mkdir(exist_ok=True)
        self._load_ltm()
        self._load_episodic()
        self._initialized = True

    async def shutdown(self):
        """Persist memory to disk."""
        self._save_ltm()
        self._save_episodic()

    # ── Core API ──────────────────────────────────────────────────────────────

    async def attract(self, query: str, top_k: int = 4) -> list[str]:
        """
        Pull the strongest relevant attractors toward the query.
        Returns a list of content strings (the 'pull' on the current state).
        """
        query_tokens = set(query.lower().split())

        # Score all LTM records by relevance × mass
        scored: list[tuple[float, MemoryRecord]] = []
        for record in self._ltm.values():
            similarity = self._token_similarity(query_tokens, record.content)
            attractor_force = similarity * record.score
            if attractor_force > self.config.similarity_threshold:
                scored.append((attractor_force, record))

        # Sort by attractor force descending
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        # Strengthen accessed records (usage = verification)
        for _, record in top:
            record.strengthen()

        # Also pull from STM
        stm_hits = [
            r.content for r in self._stm[-5:]
            if self._token_similarity(query_tokens, r.content) > self.config.similarity_threshold
        ][:2]

        return [r.content[:120] for _, r in top] + stm_hits

    async def store(self, query: str, trajectory: CognitiveTrajectory):
        """Store a trajectory outcome in memory."""
        summary = (
            f"Q: {query[:80]} | "
            f"Role: {trajectory.agent_role.value} | "
            f"Conf: {trajectory.confidence:.2f} | "
            f"Steps: {len(trajectory.steps)}"
        )
        record = MemoryRecord(
            id=str(uuid.uuid4())[:8],
            content=summary,
            tags=[trajectory.agent_role.value],
            score=trajectory.confidence * 2.0,  # confidence → initial mass
        )

        # STM (ring buffer)
        self._stm.append(record)
        if len(self._stm) > self.config.short_term_size:
            self._stm.pop(0)

        # LTM (if score is high enough to be an attractor)
        if record.score >= self.config.attractor_threshold:
            self._ltm[record.id] = record

        # Episodic (full trajectory log)
        self._episodic.append({
            "id": record.id,
            "query": query,
            "role": trajectory.agent_role.value,
            "confidence": trajectory.confidence,
            "steps": trajectory.steps,
            "tool_calls": trajectory.tool_calls,
            "timestamp": time.time(),
        })
        if len(self._episodic) > self.config.max_records:
            self._episodic = self._episodic[-self.config.max_records:]

    async def search(self, query: str, top_k: int = 5) -> list[MemoryRecord]:
        """Direct search interface (for tools / inspection)."""
        query_tokens = set(query.lower().split())
        scored = []
        for record in self._ltm.values():
            sim = self._token_similarity(query_tokens, record.content)
            if sim > 0:
                scored.append((sim * record.score, record))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    def decay(self):
        """Apply passive decay to all LTM records. Weak records fall out."""
        to_remove = []
        for rid, record in self._ltm.items():
            record.weaken(self.config.decay_rate)
            if record.score <= 0.0:
                to_remove.append(rid)
        for rid in to_remove:
            del self._ltm[rid]

    def stats(self) -> dict:
        return {
            "stm_size": len(self._stm),
            "ltm_size": len(self._ltm),
            "episodic_size": len(self._episodic),
            "strong_attractors": sum(
                1 for r in self._ltm.values()
                if r.score >= self.config.attractor_threshold
            ),
            "avg_attractor_mass": round(
                sum(r.score for r in self._ltm.values()) / max(len(self._ltm), 1), 3
            ),
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_ltm(self):
        path = Path(self.config.long_term_path)
        path.parent.mkdir(exist_ok=True)
        data = [
            {
                "id": r.id, "content": r.content,
                "tags": r.tags, "score": r.score,
                "access_count": r.access_count, "created_at": r.created_at,
            }
            for r in list(self._ltm.values())[-self.config.max_records:]
        ]
        path.write_text(json.dumps(data, indent=2))

    def _load_ltm(self):
        path = Path(self.config.long_term_path)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            for item in data:
                r = MemoryRecord(
                    id=item["id"], content=item["content"],
                    tags=item.get("tags", []), score=item.get("score", 1.0),
                    access_count=item.get("access_count", 0),
                    created_at=item.get("created_at", time.time()),
                )
                self._ltm[r.id] = r
        except (json.JSONDecodeError, KeyError):
            pass

    def _save_episodic(self):
        path = Path(self.config.episodic_path)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(self._episodic[-200:], indent=2))

    def _load_episodic(self):
        path = Path(self.config.episodic_path)
        if not path.exists():
            return
        try:
            self._episodic = json.loads(path.read_text())
        except (json.JSONDecodeError, KeyError):
            pass

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _token_similarity(query_tokens: set[str], content: str) -> float:
        """Simple Jaccard-like similarity on token sets."""
        content_tokens = set(content.lower().split())
        if not query_tokens or not content_tokens:
            return 0.0
        intersection = query_tokens & content_tokens
        union = query_tokens | content_tokens
        return len(intersection) / len(union)

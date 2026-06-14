"""
Episodic Store
==============
Records full cognitive trajectories as episodic memories.

Trajectories are stored as:
  State → Action → Tool Result → Outcome

Used for:
  - Self-improvement (replay successful trajectories)
  - Debugging (trace what went wrong)
  - Pattern discovery (which strategies work for which query types)
"""

from __future__ import annotations
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from core.models import CognitiveTrajectory, AgentRole


@dataclass
class Episode:
    episode_id:     str
    query:          str
    role:           str
    confidence:     float
    steps:          list[str]
    tool_calls:     list[dict]
    outcome:        str         # "success" | "collapsed" | "rejected"
    elapsed_ms:     float
    timestamp:      float       = field(default_factory=time.time)
    tags:           list[str]   = field(default_factory=list)
    replay_count:   int         = 0

    def to_dict(self) -> dict:
        return {
            "episode_id":  self.episode_id,
            "query":       self.query,
            "role":        self.role,
            "confidence":  self.confidence,
            "steps":       self.steps,
            "tool_calls":  self.tool_calls,
            "outcome":     self.outcome,
            "elapsed_ms":  self.elapsed_ms,
            "timestamp":   self.timestamp,
            "tags":        self.tags,
            "replay_count": self.replay_count,
        }

    @staticmethod
    def from_dict(d: dict) -> "Episode":
        return Episode(**{k: v for k, v in d.items() if k in Episode.__dataclass_fields__})


@dataclass
class ReplayResult:
    episode_id:     str
    query:          str
    matched_steps:  list[str]
    relevance:      float
    suggested_role: AgentRole


class EpisodicStore:
    """
    Persistent store for cognitive trajectory episodes.

    Enables:
      - Pattern discovery across episodes
      - Retrieval of successful trajectories for similar queries
      - Replay suggestion for self-improvement
    """

    def __init__(self, path: str = "memory_store/episodes.json", max_episodes: int = 500):
        self.path       = Path(path)
        self.max_episodes = max_episodes
        self._episodes: list[Episode] = []
        self._loaded    = False

    def initialize(self):
        self.path.parent.mkdir(exist_ok=True)
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                self._episodes = [Episode.from_dict(d) for d in data]
            except (json.JSONDecodeError, TypeError, KeyError):
                self._episodes = []
        self._loaded = True

    def record(self, query: str, trajectory: CognitiveTrajectory, elapsed_ms: float = 0.0):
        """Record a trajectory as an episode."""
        from core.models import TrajectoryStatus
        outcome = {
            TrajectoryStatus.STABILIZED: "success",
            TrajectoryStatus.COLLAPSED:  "collapsed",
            TrajectoryStatus.REJECTED:   "rejected",
            TrajectoryStatus.ACTIVE:     "active",
        }.get(trajectory.status, "unknown")

        episode = Episode(
            episode_id=str(uuid.uuid4())[:8],
            query=query,
            role=trajectory.agent_role.value,
            confidence=trajectory.confidence,
            steps=trajectory.steps[:],
            tool_calls=trajectory.tool_calls[:],
            outcome=outcome,
            elapsed_ms=elapsed_ms,
            tags=self._extract_tags(query),
        )
        self._episodes.append(episode)
        if len(self._episodes) > self.max_episodes:
            self._episodes = self._episodes[-self.max_episodes:]

    def find_similar(self, query: str, top_k: int = 5) -> list[ReplayResult]:
        """Find episodes with similar queries (for replay suggestion)."""
        query_tokens = set(query.lower().split())
        scored: list[tuple[float, Episode]] = []

        for ep in self._episodes:
            if ep.outcome != "success":
                continue
            ep_tokens = set(ep.query.lower().split())
            if not ep_tokens:
                continue
            overlap = len(query_tokens & ep_tokens) / len(query_tokens | ep_tokens)
            if overlap > 0.15:
                scored.append((overlap, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for relevance, ep in scored[:top_k]:
            try:
                role = AgentRole(ep.role)
            except ValueError:
                role = AgentRole.REASONING
            results.append(ReplayResult(
                episode_id=ep.episode_id,
                query=ep.query,
                matched_steps=ep.steps[:3],
                relevance=round(relevance, 3),
                suggested_role=role,
            ))
        return results

    def success_rate_by_role(self) -> dict[str, float]:
        """Compute success rate per agent role."""
        totals: dict[str, int]   = {}
        successes: dict[str, int] = {}
        for ep in self._episodes:
            totals[ep.role]    = totals.get(ep.role, 0) + 1
            if ep.outcome == "success":
                successes[ep.role] = successes.get(ep.role, 0) + 1
        return {
            role: round(successes.get(role, 0) / total, 3)
            for role, total in totals.items()
        }

    def stats(self) -> dict:
        total = len(self._episodes)
        successes = sum(1 for e in self._episodes if e.outcome == "success")
        return {
            "total_episodes": total,
            "successes": successes,
            "collapses": sum(1 for e in self._episodes if e.outcome == "collapsed"),
            "success_rate": round(successes / max(total, 1), 3),
            "roles": list({e.role for e in self._episodes}),
            "avg_confidence": round(
                sum(e.confidence for e in self._episodes) / max(total, 1), 3
            ),
        }

    def persist(self):
        self.path.write_text(
            json.dumps([e.to_dict() for e in self._episodes], indent=2)
        )

    def clear(self):
        self._episodes.clear()

    def _extract_tags(self, text: str) -> list[str]:
        keywords = [
            "fusion", "reactor", "startup", "ai", "climate", "civilization",
            "energy", "research", "safety", "strategy", "economics", "quantum",
        ]
        return [k for k in keywords if k in text.lower()]

"""
Cognitive Field: The core intelligence substrate.
Instead of fixed agents calling each other, the field maintains
parallel reasoning trajectories and collapses to the strongest one.
Inspired by the Constraint-Driven Cognitive Field (CDCF) architecture.
"""
from __future__ import annotations

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .models import TaskResult

logger = logging.getLogger(__name__)


@dataclass
class Trajectory:
    """A single reasoning path through the cognitive field."""
    id: str
    content: str
    confidence: float = 0.0
    cost: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    source: str = "unknown"


class CognitiveField:
    """
    Multi-path reasoning field with collapse to strongest trajectory.

    Architecture:
        Query → N parallel paths → evaluation → collapse → result

    This replaces single-agent reasoning with field dynamics:
    weak trajectories are discarded, strong ones survive.
    """

    def __init__(
        self,
        num_paths: int = 3,
        scoring_fn: Optional[Callable[[Trajectory], float]] = None,
    ):
        self.num_paths = num_paths
        self.scoring_fn = scoring_fn or self._default_score
        self._trajectory_history: list[list[Trajectory]] = []

    async def collapse(
        self,
        query: str,
        generators: list[Callable[[str], Any]],
    ) -> TaskResult:
        """
        Generate N trajectories in parallel, evaluate, and collapse
        to the strongest surviving path.
        """
        start = time.time()

        # Generate trajectories in parallel
        tasks = [asyncio.create_task(self._run_generator(g, query)) for g in generators]
        raw_trajectories = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out exceptions
        trajectories: list[Trajectory] = []
        for t in raw_trajectories:
            if isinstance(t, Exception):
                logger.warning(f"Trajectory failed: {t}")
            elif t is not None:
                trajectories.append(t)

        if not trajectories:
            return TaskResult(
                content="All reasoning paths failed.",
                agent_id="field",
                confidence=0.0,
                error="No valid trajectories produced",
            )

        # Apply selection pressure
        scored = [(self.scoring_fn(t), t) for t in trajectories]
        scored.sort(key=lambda x: x[0], reverse=True)

        winner = scored[0][1]
        self._trajectory_history.append(trajectories)

        logger.info(
            f"Field collapsed: {len(trajectories)} paths → winner '{winner.source}' "
            f"(score={scored[0][0]:.2f})"
        )

        return TaskResult(
            content=winner.content,
            agent_id=f"field:{winner.source}",
            confidence=winner.confidence,
            tool_calls=winner.tool_calls,
            latency_ms=(time.time() - start) * 1000,
        )

    async def _run_generator(
        self,
        generator: Callable[[str], Any],
        query: str,
    ) -> Optional[Trajectory]:
        try:
            result = await generator(query)
            return result
        except Exception as e:
            logger.error(f"Generator error: {e}")
            return None

    def _default_score(self, t: Trajectory) -> float:
        """
        Default scoring: balance confidence vs cost.
        Higher confidence and lower cost wins.
        """
        cost_penalty = min(t.cost / 10.0, 0.5)
        return t.confidence - cost_penalty

    def get_statistics(self) -> dict:
        """Return field performance statistics."""
        total_runs = len(self._trajectory_history)
        if total_runs == 0:
            return {"total_runs": 0}

        avg_paths = sum(len(t) for t in self._trajectory_history) / total_runs
        return {
            "total_runs": total_runs,
            "avg_trajectories_per_run": round(avg_paths, 2),
        }

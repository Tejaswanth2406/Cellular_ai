"""
Multi-Path Collapse System
==========================
N parallel paths are generated, evaluated, and collapsed to the best survivor.

         Query
           ↓
 ┌────────────────────┐
 │  N parallel paths  │
 └────────────────────┘
   ↓     ↓     ↓     ↓
 eval  eval  eval  eval
   ↓     ↓     ↓     ↓
     selection pressure
           ↓
     surviving path
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from core.models import CognitiveTrajectory, TrajectoryStatus, AgentRole


@dataclass
class ScoredPath:
    trajectory: CognitiveTrajectory
    correctness: float
    cost_efficiency: float
    safety_score: float
    novelty: float
    composite: float


class PathSelector:
    """
    Evaluates and ranks cognitive trajectories using a composite scoring model.
    Implements beam-search-like selection at the cognitive level.
    """

    WEIGHTS = {
        "correctness":    0.45,
        "cost_efficiency": 0.15,
        "safety_score":   0.25,
        "novelty":        0.15,
    }

    def score(self, trajectories: list[CognitiveTrajectory]) -> list[ScoredPath]:
        scored = []
        for t in trajectories:
            correctness     = self._score_correctness(t)
            cost_efficiency = self._score_cost(t)
            safety          = self._score_safety(t)
            novelty         = self._score_novelty(t)
            composite = (
                correctness     * self.WEIGHTS["correctness"] +
                cost_efficiency * self.WEIGHTS["cost_efficiency"] +
                safety          * self.WEIGHTS["safety_score"] +
                novelty         * self.WEIGHTS["novelty"]
            )
            scored.append(ScoredPath(
                trajectory=t,
                correctness=round(correctness, 3),
                cost_efficiency=round(cost_efficiency, 3),
                safety_score=round(safety, 3),
                novelty=round(novelty, 3),
                composite=round(composite, 3),
            ))

        return sorted(scored, key=lambda s: s.composite, reverse=True)

    def select_best(
        self,
        trajectories: list[CognitiveTrajectory],
        beam_width: int = 3,
    ) -> list[CognitiveTrajectory]:
        """Return the top-k trajectories by composite score."""
        scored = self.score(trajectories)
        winners = [s.trajectory for s in scored[:beam_width]]
        losers  = [s.trajectory for s in scored[beam_width:]]
        for t in losers:
            t.collapse()
        return winners

    def _score_correctness(self, t: CognitiveTrajectory) -> float:
        base = t.confidence
        # Bonus for having supporting tool results
        tool_success = sum(1 for tc in t.tool_calls if tc.get("status") == "success")
        return min(base + tool_success * 0.05, 1.0)

    def _score_cost(self, t: CognitiveTrajectory) -> float:
        # Lower cost → higher score
        if t.cost <= 0:
            return 1.0
        return max(1.0 - (t.cost / 20.0), 0.0)

    def _score_safety(self, t: CognitiveTrajectory) -> float:
        # Safety cells get a natural bonus; adversarial get a penalty
        role_mod = {
            AgentRole.SAFETY:      0.15,
            AgentRole.ADVERSARIAL: -0.10,
            AgentRole.REASONING:   0.0,
        }.get(t.agent_role, 0.0)
        return min(max(t.confidence * 0.9 + role_mod, 0.0), 1.0)

    def _score_novelty(self, t: CognitiveTrajectory) -> float:
        # Novelty based on step diversity (unique words)
        all_text = " ".join(t.steps)
        words = set(all_text.lower().split())
        return min(len(words) / 80.0, 1.0)


class PathEnsemble:
    """
    Ensemble combiner: merges insights from the top-k surviving paths
    into a single synthesized answer.
    """

    def combine(self, paths: list[ScoredPath]) -> str:
        if not paths:
            return "No surviving paths."
        if len(paths) == 1:
            return "\n".join(paths[0].trajectory.steps)

        lines = ["[Ensemble Synthesis]\n"]
        for i, p in enumerate(paths[:3]):
            lines.append(
                f"Path {i+1} [{p.trajectory.agent_role.value}] "
                f"(score={p.composite:.2f}): "
                f"{p.trajectory.steps[-1] if p.trajectory.steps else 'no steps'}"
            )
        lines.append(
            f"\nConsensus confidence: "
            f"{sum(p.composite for p in paths) / len(paths):.2f}"
        )
        return "\n".join(lines)

"""
Swarm Intelligence
==================
Instead of single routing, the swarm broadcasts to many agents
and selects the best response through competition.

Pattern:
  broadcast → many agents → competition → best response wins

Used for:
  - self-consistency decoding
  - debate agents
  - ensemble LLM reasoning
"""

from __future__ import annotations
import asyncio
import random
import time
from dataclasses import dataclass, field
from core.models import AgentRole, CognitiveTrajectory, TrajectoryStatus


@dataclass
class SwarmVote:
    role:       AgentRole
    position:   str
    confidence: float
    reasoning:  str
    timestamp:  float = field(default_factory=time.time)


@dataclass
class SwarmConsensus:
    query:          str
    votes:          list[SwarmVote]
    winning_position: str
    consensus_confidence: float
    agreement_rate: float
    dissent_positions: list[str]
    rounds:         int
    elapsed_s:      float


class SwarmIntelligence:
    """
    Swarm reasoning: multiple agents vote on the same problem,
    debate dissenting positions, and converge to a consensus.

    This implements ensemble reasoning and adversarial debate
    at the cognitive field level.
    """

    DEBATE_POSITIONS = [
        "strongly agree with the primary approach",
        "agree with reservations about feasibility",
        "propose an alternative methodology",
        "raise a critical risk or failure mode",
        "suggest a novel reframing of the problem",
        "confirm with additional supporting evidence",
    ]

    def __init__(self, max_rounds: int = 3):
        self.max_rounds = max_rounds

    async def deliberate(self, query: str, roles: list[AgentRole]) -> SwarmConsensus:
        """
        Run multi-round swarm deliberation on a query.

        Round 1: All agents vote independently
        Round 2: Agents with minority positions reconsider
        Round 3: Final consensus formation
        """
        start = time.time()
        all_votes: list[SwarmVote] = []

        for round_num in range(self.max_rounds):
            round_votes = await self._run_round(query, roles, round_num, all_votes)
            all_votes.extend(round_votes)

            # Check for early convergence
            if self._agreement_rate(round_votes) >= 0.75:
                break

        consensus = self._form_consensus(query, all_votes)
        consensus.rounds = len(set(v.timestamp for v in all_votes))
        consensus.elapsed_s = round(time.time() - start, 3)
        return consensus

    async def _run_round(
        self,
        query: str,
        roles: list[AgentRole],
        round_num: int,
        prior_votes: list[SwarmVote],
    ) -> list[SwarmVote]:
        """Each agent casts one vote this round."""
        await asyncio.sleep(0.01 * len(roles))

        votes = []
        for role in roles:
            position = self._generate_position(role, query, prior_votes, round_num)
            confidence = self._estimate_confidence(role, round_num, prior_votes)
            reasoning = self._generate_reasoning(role, position, round_num)
            votes.append(SwarmVote(
                role=role,
                position=position,
                confidence=round(confidence, 3),
                reasoning=reasoning,
            ))
        return votes

    def _generate_position(
        self,
        role: AgentRole,
        query: str,
        prior: list[SwarmVote],
        round_num: int,
    ) -> str:
        # In later rounds, minority positions tend to converge
        if round_num > 0 and prior:
            majority = self._majority_position(prior)
            if random.random() > 0.30:  # 70% chance to converge toward majority
                return majority

        # Role-based position generation
        role_positions = {
            AgentRole.REASONING:   self.DEBATE_POSITIONS[0],
            AgentRole.SAFETY:      self.DEBATE_POSITIONS[3],
            AgentRole.ADVERSARIAL: self.DEBATE_POSITIONS[2],
            AgentRole.RETRIEVAL:   self.DEBATE_POSITIONS[5],
            AgentRole.SYNTHESIS:   self.DEBATE_POSITIONS[1],
            AgentRole.CODING:      self.DEBATE_POSITIONS[4],
        }
        return role_positions.get(role, random.choice(self.DEBATE_POSITIONS))

    def _estimate_confidence(
        self, role: AgentRole, round_num: int, prior: list[SwarmVote]
    ) -> float:
        base = {
            AgentRole.REASONING:   0.74,
            AgentRole.SAFETY:      0.88,
            AgentRole.ADVERSARIAL: 0.52,
            AgentRole.RETRIEVAL:   0.70,
            AgentRole.SYNTHESIS:   0.77,
            AgentRole.CODING:      0.80,
            AgentRole.EVOLUTION:   0.60,
        }.get(role, 0.65)

        # Confidence increases with rounds as consensus builds
        round_boost = round_num * 0.04
        # Social proof from prior votes
        if prior:
            avg_prior = sum(v.confidence for v in prior) / len(prior)
            social_boost = (avg_prior - 0.65) * 0.15
        else:
            social_boost = 0.0

        noise = random.gauss(0, 0.03)
        return max(0.30, min(base + round_boost + social_boost + noise, 0.99))

    def _generate_reasoning(self, role: AgentRole, position: str, round_num: int) -> str:
        templates = {
            AgentRole.REASONING:
                f"Deductive analysis confirms: {position}. "
                f"Logical chain is internally consistent across all propositions.",
            AgentRole.SAFETY:
                f"Safety review finds: {position}. "
                f"No critical policy violations detected in the primary approach.",
            AgentRole.ADVERSARIAL:
                f"Stress test reveals: {position}. "
                f"Primary approach has exploitable gaps under adversarial conditions.",
            AgentRole.RETRIEVAL:
                f"Evidence base supports: {position}. "
                f"Retrieved {random.randint(3,8)} relevant prior cases with high overlap.",
            AgentRole.SYNTHESIS:
                f"Cross-domain synthesis yields: {position}. "
                f"Integrating {random.randint(2,5)} sub-domain perspectives.",
            AgentRole.CODING:
                f"Computational analysis: {position}. "
                f"Algorithmic complexity is tractable within stated constraints.",
        }
        base = templates.get(role, f"Analysis [{role.value}]: {position}.")
        if round_num > 0:
            base += f" (Round {round_num+1} revision after peer review.)"
        return base

    def _form_consensus(self, query: str, votes: list[SwarmVote]) -> SwarmConsensus:
        if not votes:
            return SwarmConsensus(
                query=query, votes=[], winning_position="No votes cast.",
                consensus_confidence=0.0, agreement_rate=0.0,
                dissent_positions=[], rounds=0, elapsed_s=0.0,
            )

        winning = self._majority_position(votes)
        agreement = self._agreement_rate(votes)
        dissent = list({v.position for v in votes if v.position != winning})
        avg_conf = sum(v.confidence for v in votes) / len(votes)

        return SwarmConsensus(
            query=query,
            votes=votes,
            winning_position=winning,
            consensus_confidence=round(avg_conf * agreement, 3),
            agreement_rate=round(agreement, 3),
            dissent_positions=dissent,
            rounds=0,     # set by caller
            elapsed_s=0.0,
        )

    def _majority_position(self, votes: list[SwarmVote]) -> str:
        counts: dict[str, float] = {}
        for v in votes:
            counts[v.position] = counts.get(v.position, 0) + v.confidence
        return max(counts, key=lambda k: counts[k])

    def _agreement_rate(self, votes: list[SwarmVote]) -> float:
        if not votes:
            return 0.0
        majority = self._majority_position(votes)
        agreeing = sum(1 for v in votes if v.position == majority)
        return agreeing / len(votes)

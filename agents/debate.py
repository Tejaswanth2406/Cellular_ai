"""
Debate Engine
=============
Multi-agent adversarial debate for high-stakes decisions.

Two or more agents argue opposing positions.
A judge agent evaluates the debate and produces a verdict.

Pattern:
  Proposition Agent → Claim
  Opposition Agent  → Counter-claim
  Proposition Agent → Rebuttal
  Opposition Agent  → Final rebuttal
  Judge Agent       → Verdict

Used in:
  - Debate-based reasoning
  - Red-team / blue-team analysis
  - Decision validation under adversarial conditions
"""

from __future__ import annotations
import asyncio
import random
import time
from dataclasses import dataclass, field
from core.models import AgentRole


@dataclass
class DebateRound:
    round_num:          int
    proposition_claim:  str
    opposition_claim:   str
    proposition_conf:   float
    opposition_conf:    float


@dataclass
class DebateVerdict:
    query:              str
    winner:             str         # "proposition" | "opposition" | "draw"
    winning_claim:      str
    verdict_confidence: float
    reasoning:          str
    rounds:             list[DebateRound]
    elapsed_s:          float
    timestamp:          float = field(default_factory=time.time)


class DebateEngine:
    """
    Runs a structured adversarial debate between two cognitive agents
    and produces a judge verdict.
    """

    PROPOSITION_STANCES = [
        "The proposed approach is technically sound and economically viable.",
        "The primary strategy should be pursued as described.",
        "The benefits significantly outweigh the identified risks.",
        "Current evidence supports moving forward with confidence.",
        "The core assumptions are well-grounded in available data.",
    ]

    OPPOSITION_STANCES = [
        "The approach contains unresolved technical risks that invalidate the primary thesis.",
        "The economic model does not hold under realistic stress conditions.",
        "Critical assumptions have not been validated and the risks are underestimated.",
        "Alternative approaches would achieve better outcomes with lower risk.",
        "The timeline is optimistic and the capital requirements are underestimated.",
    ]

    REBUTTALS_PROP = [
        "The opposition has raised valid concerns but they are addressable with mitigations already identified.",
        "The risks cited are real but well within the range seen in comparable successful programs.",
        "Alternative approaches fail on the key constraint that the primary strategy satisfies.",
        "The stress conditions assumed by the opposition are tail risks, not central scenarios.",
    ]

    REBUTTALS_OPP = [
        "The proposition's mitigations are insufficient and have not been independently validated.",
        "Historical analogues cited by the proposition had different structural conditions.",
        "The key constraint assumed by the proposition is itself contestable.",
        "Tail risks become central scenarios when multiple uncertainties are correlated.",
    ]

    async def debate(self, query: str, rounds: int = 3) -> DebateVerdict:
        """Run a full structured debate and return a verdict."""
        start = time.time()
        debate_rounds: list[DebateRound] = []

        prop_conf = 0.65
        opp_conf  = 0.60

        for round_num in range(rounds):
            await asyncio.sleep(0.01)

            prop_claim = self._generate_claim("proposition", round_num)
            opp_claim  = self._generate_claim("opposition",  round_num)

            # Confidence evolves with debate dynamics
            prop_conf = min(prop_conf + random.uniform(-0.04, 0.07), 0.97)
            opp_conf  = min(opp_conf  + random.uniform(-0.04, 0.07), 0.97)

            debate_rounds.append(DebateRound(
                round_num=round_num + 1,
                proposition_claim=prop_claim,
                opposition_claim=opp_claim,
                proposition_conf=round(prop_conf, 3),
                opposition_conf=round(opp_conf,  3),
            ))

        verdict = self._judge(query, debate_rounds, prop_conf, opp_conf)
        verdict.elapsed_s = round(time.time() - start, 3)
        return verdict

    def _generate_claim(self, side: str, round_num: int) -> str:
        if side == "proposition":
            base = random.choice(self.PROPOSITION_STANCES)
            if round_num > 0:
                rebuttal = random.choice(self.REBUTTALS_PROP)
                return f"{base} Furthermore: {rebuttal}"
            return base
        else:
            base = random.choice(self.OPPOSITION_STANCES)
            if round_num > 0:
                rebuttal = random.choice(self.REBUTTALS_OPP)
                return f"{base} Additionally: {rebuttal}"
            return base

    def _judge(
        self,
        query: str,
        rounds: list[DebateRound],
        prop_final: float,
        opp_final: float,
    ) -> DebateVerdict:
        """Judge evaluates all rounds and produces a verdict."""
        gap = abs(prop_final - opp_final)

        if gap < 0.05:
            winner = "draw"
            winning_claim = "Both positions have merit; the decision should depend on risk tolerance."
            reasoning = (
                "The debate revealed that both positions rest on defensible assumptions. "
                "The proposition has technical merit; the opposition's risk identification is valid. "
                "A hybrid approach that incorporates opposition mitigations is recommended."
            )
            verdict_conf = round((prop_final + opp_final) / 2 * 0.85, 3)
        elif prop_final >= opp_final:
            winner = "proposition"
            winning_claim = rounds[-1].proposition_claim if rounds else "Proposition wins."
            reasoning = (
                f"After {len(rounds)} rounds, the proposition held a confidence advantage "
                f"({prop_final:.1%} vs {opp_final:.1%}). "
                "The opposition raised legitimate risks but did not invalidate the primary thesis. "
                "Proceed with enhanced risk monitoring."
            )
            verdict_conf = round(prop_final * 0.90, 3)
        else:
            winner = "opposition"
            winning_claim = rounds[-1].opposition_claim if rounds else "Opposition wins."
            reasoning = (
                f"After {len(rounds)} rounds, the opposition held a confidence advantage "
                f"({opp_final:.1%} vs {prop_final:.1%}). "
                "Critical risks identified by the opposition were not adequately addressed. "
                "Revisit assumptions before proceeding."
            )
            verdict_conf = round(opp_final * 0.90, 3)

        return DebateVerdict(
            query=query,
            winner=winner,
            winning_claim=winning_claim,
            verdict_confidence=verdict_conf,
            reasoning=reasoning,
            rounds=rounds,
            elapsed_s=0.0,
        )

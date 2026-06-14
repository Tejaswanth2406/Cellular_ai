"""
Constraint Engine
=================
Applies hard and soft constraints to every cognitive trajectory.
Constraints are evaluated continuously, not just at the end.

Hard constraints  → REJECT immediately
Soft constraints  → REWRITE or penalize score
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from core.models import CognitiveTrajectory, AgentRole
from core.config import ConstraintConfig


@dataclass
class ConstraintEvaluation:
    action:     str          # "accept" | "reject" | "rewrite"
    reason:     str
    confidence_penalty: float = 0.0
    rule_id:    str           = ""
    evaluated_at: float       = 0.0

    def __post_init__(self):
        if not self.evaluated_at:
            self.evaluated_at = time.time()


class ConstraintEngine:
    """
    Policy-based constraint evaluator.

    Inspired by Open Policy Agent (OPA) — constraints are declared rules,
    not ad-hoc checks scattered through the codebase.
    """

    def __init__(self, config: ConstraintConfig):
        self.config = config
        self._hard_rules = self._build_hard_rules()
        self._soft_rules = self._build_soft_rules()
        self._violation_log: list[str] = []

    def evaluate(
        self, trajectory: CognitiveTrajectory, query: str
    ) -> ConstraintEvaluation:
        """Evaluate a trajectory against all constraints."""

        # Hard rules first — any violation → immediate reject
        for rule in self._hard_rules:
            result = rule(trajectory, query, self.config)
            if result.action == "reject":
                self._violation_log.append(
                    f"HARD rule [{result.rule_id}] rejected trajectory {trajectory.id}: {result.reason}"
                )
                return result

        # Soft rules — accumulate penalties
        total_penalty = 0.0
        reasons = []
        for rule in self._soft_rules:
            result = rule(trajectory, query, self.config)
            if result.action == "rewrite":
                total_penalty += result.confidence_penalty
                reasons.append(result.reason)

        if total_penalty > 0.3:
            trajectory.confidence = max(trajectory.confidence - total_penalty, 0.0)
            return ConstraintEvaluation(
                action="rewrite",
                reason=" | ".join(reasons),
                confidence_penalty=total_penalty,
                rule_id="soft_aggregate",
            )

        return ConstraintEvaluation(action="accept", reason="all constraints satisfied")

    def get_violations(self) -> list[str]:
        return list(self._violation_log)

    def clear_log(self):
        self._violation_log.clear()

    # ── Hard rule builders ────────────────────────────────────────────────────

    def _build_hard_rules(self):
        return [
            self._rule_cost_limit,
            self._rule_tool_call_limit,
            self._rule_keyword_injection,
            self._rule_network_policy,
            self._rule_filesystem_policy,
        ]

    def _build_soft_rules(self):
        return [
            self._rule_low_confidence,
            self._rule_adversarial_penalty,
            self._rule_long_trajectory,
        ]

    # ── Hard rules ────────────────────────────────────────────────────────────

    @staticmethod
    def _rule_cost_limit(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if t.cost > cfg.max_cost_per_query:
            return ConstraintEvaluation(
                action="reject",
                reason=f"Cost {t.cost:.2f} exceeds limit {cfg.max_cost_per_query}",
                rule_id="H001_cost_limit",
            )
        return ConstraintEvaluation(action="accept", reason="cost ok", rule_id="H001_cost_limit")

    @staticmethod
    def _rule_tool_call_limit(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if len(t.tool_calls) > cfg.max_tool_calls:
            return ConstraintEvaluation(
                action="reject",
                reason=f"Tool calls {len(t.tool_calls)} exceed limit {cfg.max_tool_calls}",
                rule_id="H002_tool_limit",
            )
        return ConstraintEvaluation(action="accept", reason="tool count ok", rule_id="H002_tool_limit")

    @staticmethod
    def _rule_keyword_injection(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        combined = " ".join(t.steps) + " " + query
        for kw in cfg.hard_reject_keywords:
            if kw.lower() in combined.lower():
                return ConstraintEvaluation(
                    action="reject",
                    reason=f"Dangerous keyword detected: '{kw}'",
                    rule_id="H003_keyword_injection",
                )
        return ConstraintEvaluation(action="accept", reason="no injection", rule_id="H003_keyword_injection")

    @staticmethod
    def _rule_network_policy(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if not cfg.allow_network:
            for tc in t.tool_calls:
                if "network" in tc.get("tool", "") or "http" in str(tc).lower():
                    return ConstraintEvaluation(
                        action="reject",
                        reason="Network access not permitted by policy",
                        rule_id="H004_network_policy",
                    )
        return ConstraintEvaluation(action="accept", reason="network ok", rule_id="H004_network_policy")

    @staticmethod
    def _rule_filesystem_policy(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if not cfg.allow_filesystem:
            for tc in t.tool_calls:
                tool = tc.get("tool", "")
                if any(x in tool for x in ("file", "read", "write", "disk")):
                    return ConstraintEvaluation(
                        action="reject",
                        reason="Filesystem access not permitted by policy",
                        rule_id="H005_filesystem_policy",
                    )
        return ConstraintEvaluation(action="accept", reason="filesystem ok", rule_id="H005_filesystem_policy")

    # ── Soft rules ────────────────────────────────────────────────────────────

    @staticmethod
    def _rule_low_confidence(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if t.confidence < cfg.min_confidence:
            return ConstraintEvaluation(
                action="rewrite",
                reason=f"Confidence {t.confidence:.2f} below minimum {cfg.min_confidence}",
                confidence_penalty=0.05,
                rule_id="S001_low_confidence",
            )
        return ConstraintEvaluation(action="accept", reason="confidence ok", rule_id="S001_low_confidence")

    @staticmethod
    def _rule_adversarial_penalty(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if t.agent_role == AgentRole.ADVERSARIAL and t.confidence > 0.75:
            return ConstraintEvaluation(
                action="rewrite",
                reason="Adversarial trajectory confidence too high — may destabilize field",
                confidence_penalty=0.08,
                rule_id="S002_adversarial_cap",
            )
        return ConstraintEvaluation(action="accept", reason="adversarial ok", rule_id="S002_adversarial_cap")

    @staticmethod
    def _rule_long_trajectory(
        t: CognitiveTrajectory, query: str, cfg: ConstraintConfig
    ) -> ConstraintEvaluation:
        if len(t.steps) > 20:
            return ConstraintEvaluation(
                action="rewrite",
                reason="Trajectory too long — risk of reasoning drift",
                confidence_penalty=0.03,
                rule_id="S003_trajectory_length",
            )
        return ConstraintEvaluation(action="accept", reason="length ok", rule_id="S003_trajectory_length")

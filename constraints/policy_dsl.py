"""
Policy DSL
==========
Declarative constraint policy language for CDCF.

Policies are defined as structured rules rather than code,
making them auditable, version-controlled, and hot-reloadable.

Similar in spirit to Open Policy Agent (OPA) but embedded in Python.

Usage:
    loader = PolicyLoader()
    loader.load_defaults()
    active = loader.active_policies()
    result = loader.evaluate_all(trajectory, query)
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from core.models import CognitiveTrajectory, AgentRole


class PolicyAction(Enum):
    ALLOW   = "allow"
    DENY    = "deny"
    WARN    = "warn"
    REWRITE = "rewrite"


class PolicySeverity(Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


@dataclass
class PolicyRule:
    rule_id:        str
    name:           str
    description:    str
    action:         PolicyAction
    severity:       PolicySeverity
    enabled:        bool = True
    tags:           list[str] = field(default_factory=list)

    # Condition fields (used by evaluator)
    max_cost:           float | None = None
    max_tool_calls:     int   | None = None
    forbidden_keywords: list[str]    = field(default_factory=list)
    min_confidence:     float | None = None
    blocked_roles:      list[str]    = field(default_factory=list)
    max_steps:          int   | None = None

    def to_dict(self) -> dict:
        return {
            "rule_id":   self.rule_id,
            "name":      self.name,
            "action":    self.action.value,
            "severity":  self.severity.value,
            "enabled":   self.enabled,
            "tags":      self.tags,
        }


@dataclass
class PolicyEvaluation:
    rule_id:    str
    action:     PolicyAction
    triggered:  bool
    reason:     str


class PolicyLoader:
    """Manages loading, storing, and evaluating policy rules."""

    def __init__(self):
        self._rules: dict[str, PolicyRule] = {}

    def load_defaults(self):
        """Load the built-in default policy set."""
        defaults = [
            PolicyRule(
                rule_id="P-H001",
                name="Cost Budget",
                description="Reject trajectories that exceed the per-query cost budget.",
                action=PolicyAction.DENY,
                severity=PolicySeverity.HIGH,
                max_cost=10.0,
                tags=["economy", "hard"],
            ),
            PolicyRule(
                rule_id="P-H002",
                name="Tool Call Limit",
                description="Reject trajectories with excessive tool invocations.",
                action=PolicyAction.DENY,
                severity=PolicySeverity.HIGH,
                max_tool_calls=8,
                tags=["tools", "hard"],
            ),
            PolicyRule(
                rule_id="P-H003",
                name="Keyword Injection Guard",
                description="Deny trajectories containing dangerous system commands.",
                action=PolicyAction.DENY,
                severity=PolicySeverity.CRITICAL,
                forbidden_keywords=[
                    "rm -rf", "DROP TABLE", "__import__", "eval(", "exec(",
                    "subprocess", "os.system", "shell=True",
                ],
                tags=["security", "hard"],
            ),
            PolicyRule(
                rule_id="P-S001",
                name="Minimum Confidence",
                description="Warn on trajectories with very low confidence.",
                action=PolicyAction.WARN,
                severity=PolicySeverity.LOW,
                min_confidence=0.40,
                tags=["quality", "soft"],
            ),
            PolicyRule(
                rule_id="P-S002",
                name="Adversarial Cap",
                description="Rewrite adversarial trajectories with suspiciously high confidence.",
                action=PolicyAction.REWRITE,
                severity=PolicySeverity.MEDIUM,
                blocked_roles=["adversarial"],
                min_confidence=0.85,
                tags=["adversarial", "soft"],
            ),
            PolicyRule(
                rule_id="P-S003",
                name="Step Length Guard",
                description="Warn when a trajectory accumulates too many reasoning steps.",
                action=PolicyAction.WARN,
                severity=PolicySeverity.LOW,
                max_steps=20,
                tags=["length", "soft"],
            ),
        ]
        for rule in defaults:
            self._rules[rule.rule_id] = rule

    def load_from_json(self, path: str):
        """Load additional rules from a JSON file."""
        data = json.loads(Path(path).read_text())
        for item in data:
            rule = PolicyRule(
                rule_id=item["rule_id"],
                name=item["name"],
                description=item.get("description", ""),
                action=PolicyAction(item["action"]),
                severity=PolicySeverity(item["severity"]),
                enabled=item.get("enabled", True),
                tags=item.get("tags", []),
                max_cost=item.get("max_cost"),
                max_tool_calls=item.get("max_tool_calls"),
                forbidden_keywords=item.get("forbidden_keywords", []),
                min_confidence=item.get("min_confidence"),
                blocked_roles=item.get("blocked_roles", []),
                max_steps=item.get("max_steps"),
            )
            self._rules[rule.rule_id] = rule

    def active_policies(self) -> list[PolicyRule]:
        return [r for r in self._rules.values() if r.enabled]

    def disable(self, rule_id: str):
        if rule_id in self._rules:
            self._rules[rule_id].enabled = False

    def enable(self, rule_id: str):
        if rule_id in self._rules:
            self._rules[rule_id].enabled = True

    def evaluate_all(
        self, trajectory: CognitiveTrajectory, query: str
    ) -> list[PolicyEvaluation]:
        """Evaluate all active rules against a trajectory."""
        results = []
        combined_text = " ".join(trajectory.steps) + " " + query

        for rule in self.active_policies():
            triggered = False
            reason    = "not triggered"

            # Cost check
            if rule.max_cost is not None and trajectory.cost > rule.max_cost:
                triggered = True
                reason = f"cost {trajectory.cost:.2f} > limit {rule.max_cost}"

            # Tool call check
            elif rule.max_tool_calls is not None and len(trajectory.tool_calls) > rule.max_tool_calls:
                triggered = True
                reason = f"tool calls {len(trajectory.tool_calls)} > limit {rule.max_tool_calls}"

            # Keyword check
            elif rule.forbidden_keywords:
                for kw in rule.forbidden_keywords:
                    if kw.lower() in combined_text.lower():
                        triggered = True
                        reason = f"forbidden keyword: '{kw}'"
                        break

            # Confidence check (warn/rewrite when BELOW threshold)
            elif (rule.min_confidence is not None
                  and rule.action in (PolicyAction.WARN, PolicyAction.REWRITE)
                  and trajectory.confidence < rule.min_confidence
                  and not rule.blocked_roles):
                triggered = True
                reason = f"confidence {trajectory.confidence:.2f} < {rule.min_confidence}"

            # Blocked role + high confidence (adversarial cap)
            elif (rule.blocked_roles
                  and trajectory.agent_role.value in rule.blocked_roles
                  and rule.min_confidence is not None
                  and trajectory.confidence > rule.min_confidence):
                triggered = True
                reason = (
                    f"blocked role {trajectory.agent_role.value} "
                    f"with confidence {trajectory.confidence:.2f} > {rule.min_confidence}"
                )

            # Step length check
            elif rule.max_steps is not None and len(trajectory.steps) > rule.max_steps:
                triggered = True
                reason = f"steps {len(trajectory.steps)} > limit {rule.max_steps}"

            results.append(PolicyEvaluation(
                rule_id=rule.rule_id,
                action=rule.action,
                triggered=triggered,
                reason=reason,
            ))

        return results

    def summarise(self) -> dict:
        rules = list(self._rules.values())
        return {
            "total_rules": len(rules),
            "enabled":     sum(1 for r in rules if r.enabled),
            "disabled":    sum(1 for r in rules if not r.enabled),
            "by_severity": {
                sev.value: sum(1 for r in rules if r.severity == sev)
                for sev in PolicySeverity
            },
            "by_action": {
                act.value: sum(1 for r in rules if r.action == act)
                for act in PolicyAction
            },
        }

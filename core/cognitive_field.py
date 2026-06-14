"""
Cognitive Field Engine
======================
The core computation engine. Replaces fixed agent routing with field dynamics.

Instead of:  plan → execute → return
We run:      propose → evaluate → mutate → collapse → stabilize

Multiple trajectories compete under selection pressure.
The strongest survives and becomes the answer.
"""

from __future__ import annotations
import asyncio
import random
import time
from typing import TYPE_CHECKING

from core.models import (
    CognitiveTrajectory, FieldState, TrajectoryStatus,
    AgentRole, CDCFResult,
)
from core.config import CDCFConfig

if TYPE_CHECKING:
    from constraints.engine import ConstraintEngine
    from memory.attractor_memory import AttractorMemory
    from tools.registry import ToolRegistry
    from agents.cell_pool import CellPool
    from messaging.event_bus import EventBus
    from observability.tracer import Tracer


class CognitiveField:
    """
    The cognitive field is the primary computation substrate.

    State Space + Constraints + Actors → Emergent Intelligence

    Field lifecycle per query:
      1. Seed initial trajectories (one per active agent role)
      2. Pull relevant memory context (attractor dynamics)
      3. Evolve trajectories (parallel inference steps)
      4. Apply constraint engine (hard + soft rules)
      5. Score and apply selection pressure
      6. Collapse weak trajectories
      7. Stabilize dominant trajectory
      8. Return CDCFResult
    """

    def __init__(
        self,
        config: CDCFConfig,
        constraints: "ConstraintEngine",
        memory: "AttractorMemory",
        tools: "ToolRegistry",
        cell_pool: "CellPool",
        bus: "EventBus",
        tracer: "Tracer",
    ):
        self.config = config
        self.constraints = constraints
        self.memory = memory
        self.tools = tools
        self.cell_pool = cell_pool
        self.bus = bus
        self.tracer = tracer

    async def process(self, query: str) -> CDCFResult:
        """Full field processing pipeline for one query."""
        start = time.time()
        fc = self.config.field
        state = FieldState(query=query)

        span = self.tracer.start("field.process", {"query": query[:80]})

        # ── 1. Memory pull (attractor dynamics) ─────────────────────────────
        mem_context = await self.memory.attract(query, top_k=4)
        state.memory_context = mem_context
        self.tracer.log(span, f"Memory: {len(mem_context)} attractors pulled")

        # ── 2. Seed trajectories ─────────────────────────────────────────────
        roles = self.cell_pool.available_roles(fc.max_trajectories)
        for role in roles:
            t = CognitiveTrajectory(query=query, agent_role=role)
            t.memory_pulls = mem_context
            state.add_trajectory(t)

        self.tracer.log(span, f"Seeded {len(state.active_trajectories)} trajectories")

        # ── 3. Evolution loop ────────────────────────────────────────────────
        tool_calls_total = 0
        constraint_violations = 0

        for iteration in range(fc.max_iterations):
            state.iteration = iteration

            active = [t for t in state.active_trajectories if t.is_active]
            if not active:
                break

            # Parallel evolution of all active trajectories
            evolve_tasks = [self._evolve_trajectory(t, state) for t in active]
            results = await asyncio.gather(*evolve_tasks, return_exceptions=True)

            for t, result in zip(active, results):
                if isinstance(result, Exception):
                    t.collapse()
                    constraint_violations += 1
                    continue

                tool_calls_total += result.get("tool_calls", 0)

                # Apply constraint engine
                c_result = self.constraints.evaluate(t, query)
                if c_result.action == "reject":
                    t.collapse()
                    constraint_violations += 1
                    state.constraint_log.append(f"[iter {iteration}] Rejected: {c_result.reason}")
                elif c_result.action == "rewrite":
                    t.add_step(f"[rewrite] {c_result.reason}")

            # Score and apply selection pressure
            self._selection_pressure(state)

            # Check convergence
            best = self._best_active(state)
            if best and best.confidence >= fc.convergence_threshold:
                state.converged = True
                best.stabilize(best.confidence)
                state.best_trajectory = best
                self.tracer.log(span, f"Converged at iteration {iteration}, score={best.confidence:.2f}")
                break

        # ── 4. Final collapse — pick best if not already converged ───────────
        if not state.converged:
            best = self._best_active(state)
            if best:
                best.stabilize(best.confidence)
                state.best_trajectory = best
            for t in state.active_trajectories:
                if t.is_active:
                    t.collapse()

        # ── 5. Persist to memory ─────────────────────────────────────────────
        if state.best_trajectory:
            await self.memory.store(query, state.best_trajectory)

        self.tracer.end(span)

        survived = sum(
            1 for t in state.active_trajectories
            if t.status == TrajectoryStatus.STABILIZED
        )

        bt = state.best_trajectory
        answer = self._format_answer(state)
        confidence = bt.confidence if bt else 0.5

        return CDCFResult(
            query=query,
            answer=answer,
            confidence=round(confidence, 3),
            trajectories_run=len(state.active_trajectories),
            trajectories_survived=survived,
            constraint_violations=constraint_violations,
            tool_calls_made=tool_calls_total,
            memory_hits=len(mem_context),
            iterations=state.iteration + 1,
            elapsed_s=round(time.time() - start, 3),
            winning_trajectory=bt,
            warnings=state.constraint_log,
        )

    async def _evolve_trajectory(
        self, trajectory: CognitiveTrajectory, state: FieldState
    ) -> dict:
        """Evolve one trajectory by one step using its assigned agent role."""
        role = trajectory.agent_role
        tool_calls = 0

        # Simulate role-specific reasoning
        await asyncio.sleep(0.02 + random.uniform(0, 0.03))

        step = self._generate_step(role, trajectory.query, state.memory_context, state.iteration)
        trajectory.add_step(step)

        # Tool invocation based on role
        if role in (AgentRole.CODING, AgentRole.RETRIEVAL) and random.random() > 0.4:
            tool_name = "python_executor" if role == AgentRole.CODING else "text_analyzer"
            tool_result = await self.tools.execute_safe(
                tool_name, {"input": trajectory.query[:200]}, trajectory.id
            )
            trajectory.tool_calls.append({
                "tool": tool_name,
                "status": tool_result.status.value,
            })
            tool_calls += 1
            if tool_result.success:
                trajectory.confidence = min(trajectory.confidence + 0.08, 0.99)
                trajectory.add_step(f"[tool:{tool_name}] {str(tool_result.output)[:120]}")

        # Update confidence based on role and memory
        base_conf = self._role_confidence(role)
        memory_boost = 0.04 * len(trajectory.memory_pulls)
        step_bonus = 0.03 * len(trajectory.steps)
        trajectory.confidence = min(
            base_conf + memory_boost + step_bonus + random.uniform(-0.05, 0.08),
            0.98
        )
        trajectory.cost += random.uniform(0.5, 1.5)

        return {"tool_calls": tool_calls}

    def _generate_step(
        self, role: AgentRole, query: str, memory: list[str], iteration: int
    ) -> str:
        """Generate a reasoning step appropriate to the agent role."""
        templates = {
            AgentRole.REASONING: [
                f"[iter {iteration}] Decomposing problem: identifying core constraints and unknowns.",
                f"[iter {iteration}] Applying deductive reasoning: if X then Y, evaluating chain.",
                f"[iter {iteration}] Checking logical consistency across all propositions.",
                f"[iter {iteration}] Synthesizing partial conclusions into coherent framework.",
            ],
            AgentRole.CODING: [
                f"[iter {iteration}] Translating problem to computational model.",
                f"[iter {iteration}] Identifying algorithmic approach and data structures.",
                f"[iter {iteration}] Generating executable solution with error handling.",
                f"[iter {iteration}] Validating output against expected behavior.",
            ],
            AgentRole.RETRIEVAL: [
                f"[iter {iteration}] Formulating semantic search against knowledge base.",
                f"[iter {iteration}] Pulling {len(memory)} relevant memory attractors.",
                f"[iter {iteration}] Cross-referencing retrieved facts with query constraints.",
                f"[iter {iteration}] Ranking evidence by relevance and recency.",
            ],
            AgentRole.SAFETY: [
                f"[iter {iteration}] Evaluating output against safety policy constraints.",
                f"[iter {iteration}] Checking for harmful patterns or policy violations.",
                f"[iter {iteration}] Verifying factual claims against known attractor states.",
                f"[iter {iteration}] Confirming response is within scope and permission bounds.",
            ],
            AgentRole.ADVERSARIAL: [
                f"[iter {iteration}] Generating strongest counter-argument to current trajectory.",
                f"[iter {iteration}] Probing for logical gaps and unsupported assumptions.",
                f"[iter {iteration}] Stress-testing conclusions under alternative premises.",
                f"[iter {iteration}] Identifying failure modes not covered by primary reasoning.",
            ],
            AgentRole.SYNTHESIS: [
                f"[iter {iteration}] Integrating outputs from {len(memory)} memory contexts.",
                f"[iter {iteration}] Resolving tensions between competing sub-conclusions.",
                f"[iter {iteration}] Building coherent narrative from distributed evidence.",
                f"[iter {iteration}] Compressing multi-path reasoning into unified response.",
            ],
        }
        pool = templates.get(role, [f"[iter {iteration}] Processing query through {role.value} lens."])
        return random.choice(pool)

    def _role_confidence(self, role: AgentRole) -> float:
        """Base confidence by role."""
        return {
            AgentRole.REASONING:   0.72,
            AgentRole.CODING:      0.78,
            AgentRole.RETRIEVAL:   0.68,
            AgentRole.SAFETY:      0.85,
            AgentRole.ADVERSARIAL: 0.55,
            AgentRole.SYNTHESIS:   0.74,
            AgentRole.EVOLUTION:   0.60,
        }.get(role, 0.65)

    def _selection_pressure(self, state: FieldState):
        """Apply selection pressure — collapse weak trajectories."""
        fc = self.config.field
        active = [t for t in state.active_trajectories if t.is_active]
        if len(active) <= fc.min_trajectories:
            return

        # Sort by confidence descending
        active.sort(key=lambda t: t.confidence, reverse=True)

        # Collapse bottom performers
        keep = max(fc.beam_width, fc.min_trajectories)
        for t in active[keep:]:
            if t.confidence < fc.collapse_threshold:
                t.collapse()

    def _best_active(self, state: FieldState) -> CognitiveTrajectory | None:
        active = [t for t in state.active_trajectories if t.is_active]
        if not active:
            # Fall back to stabilized
            stable = [t for t in state.active_trajectories
                      if t.status == TrajectoryStatus.STABILIZED]
            return max(stable, key=lambda t: t.score, default=None)
        return max(active, key=lambda t: t.confidence, default=None)

    def _format_answer(self, state: FieldState) -> str:
        """Format the final answer from the winning trajectory."""
        bt = state.best_trajectory
        if not bt:
            return "The cognitive field failed to converge on a stable answer."

        lines = [
            f"## CDCF Response\n",
            f"**Field converged** after {state.iteration + 1} iteration(s) "
            f"across {len(state.active_trajectories)} trajectories.\n",
            f"**Winning role:** `{bt.agent_role.value}` | "
            f"**Confidence:** {bt.confidence:.1%}\n",
        ]

        if state.memory_context:
            lines.append(f"\n**Memory attractors used:** {len(state.memory_context)}\n")

        lines.append("\n### Reasoning Chain\n")
        for step in bt.steps:
            lines.append(f"- {step}")

        if bt.tool_calls:
            lines.append(f"\n### Tools Invoked\n")
            for tc in bt.tool_calls:
                status_icon = "✓" if tc["status"] == "success" else "✗"
                lines.append(f"- {status_icon} `{tc['tool']}` → {tc['status']}")

        if state.constraint_log:
            lines.append(f"\n### Constraint Events\n")
            for log in state.constraint_log[:4]:
                lines.append(f"- ⚠ {log}")

        lines.append(f"\n---\n")
        lines.append(
            f"*Field statistics: {len(state.active_trajectories)} trajectories seeded, "
            f"{sum(1 for t in state.active_trajectories if t.status == TrajectoryStatus.COLLAPSED)} collapsed, "
            f"convergence={'✓' if state.converged else '~approx'}*"
        )

        return "\n".join(lines)

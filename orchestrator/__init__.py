"""
Orchestrator: The thin controller layer of the Cellular AI organism.

KEY DESIGN RULE: The orchestrator does NOT think or reason.
It only:
  1. Decomposes tasks into routing decisions
  2. Selects which specialist cells to activate
  3. Monitors cell health and DNA fitness
  4. Triggers self-improvement (DNA mutation) when fitness drops
  5. Manages the lifecycle of the cell population

Intelligence comes FROM the cells and their DNA.
The orchestrator is the skeleton, not the brain.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

from cellular_ai.core.models import (
    AgentRole, Message, MessageType, TaskResult,
)
from cellular_ai.core.dna import DNA
from cellular_ai.agents import (
    Cell, ReasoningCell, CodingCell, SafetyCell,
    RetrievalCell, CoordinatorCell,
)
from cellular_ai.bus import EventBus
from cellular_ai.memory import MemorySystem
from cellular_ai.tools import ToolRegistry

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    The Cellular AI Organism: a managed population of specialised cells
    communicating through a shared event bus and memory system.

    Lifecycle:
        orchestrator = Orchestrator()
        await orchestrator.start()
        result = await orchestrator.process("Explain recursion with code")
        await orchestrator.stop()
    """

    # Fitness threshold below which a cell's DNA gets mutated
    MUTATION_THRESHOLD = 0.6
    # How often (seconds) to run the self-improvement check
    HEALTH_CHECK_INTERVAL = 30.0

    def __init__(self):
        self.bus = EventBus()
        self.memory = MemorySystem()
        self.tools = ToolRegistry()
        self._cells: dict[str, Cell] = {}
        self._coordinator: Optional[CoordinatorCell] = None
        self._running = False
        self._health_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Startup / shutdown
    # ------------------------------------------------------------------

    async def start(self):
        """Initialise and start the cellular organism."""
        await self.bus.start()

        # Instantiate the default cell population
        common = dict(bus=self.bus, memory=self.memory, tool_registry=self.tools)

        safety    = SafetyCell(**common)
        reasoning = ReasoningCell(**common)
        coding    = CodingCell(**common)
        retrieval = RetrievalCell(**common)

        coordinator = CoordinatorCell(
            specialist_cells=[reasoning, coding, retrieval, safety],
            **common,
        )

        for cell in [safety, reasoning, coding, retrieval, coordinator]:
            self._register_cell(cell)

        self._coordinator = coordinator

        # Subscribe cells to the event bus
        self.bus.register(safety.id,    safety.receive)
        self.bus.register(reasoning.id, reasoning.receive)
        self.bus.register(coding.id,    coding.receive)
        self.bus.register(retrieval.id, retrieval.receive)
        self.bus.subscribe(MessageType.BROADCAST, self._on_broadcast)

        # Start background health monitor
        self._running = True
        self._health_task = asyncio.create_task(self._health_loop())

        logger.info(f"Organism started: {len(self._cells)} cells active")

    async def stop(self):
        """Gracefully shut down the organism."""
        self._running = False
        if self._health_task:
            self._health_task.cancel()
        await self.bus.stop()
        logger.info("Organism stopped")

    # ------------------------------------------------------------------
    # Task processing
    # ------------------------------------------------------------------

    async def process(self, task: str, strategy: str = "auto") -> TaskResult:
        """
        Route a task through the organism and return a result.

        Strategies:
          auto        — infer best cell(s) from task content
          full        — coordinator dispatches to all specialists
          reasoning   — direct to ReasoningCell only
          coding      — direct to CodingCell only
          retrieval   — direct to RetrievalCell only
        """
        start = time.time()

        # Safety check first (always)
        safety_result = await self._safety_check(task)
        if not safety_result:
            return TaskResult(
                content="Request blocked by safety policy.",
                agent_id="safety",
                confidence=0.0,
                error="safety_blocked",
            )

        if strategy == "full" or (strategy == "auto" and len(task.split()) > 20):
            result = await self._coordinator_dispatch(task)
        else:
            cell = self._route(task, strategy)
            result = await self._dispatch_to_cell(cell, task)

        result.latency_ms = (time.time() - start) * 1000
        return result

    async def _safety_check(self, task: str) -> bool:
        safety_cell = self._get_cell_by_role(AgentRole.SAFETY)
        if not safety_cell:
            return True
        msg = Message(
            type=MessageType.SAFETY_CHECK,
            sender="orchestrator",
            receiver=safety_cell.id,
            payload={"task": task},
        )
        protein = await safety_cell.receive(msg)
        if protein is None:
            return True
        return "REJECTED" not in protein.output and "safety_blocked" not in str(protein.output)

    async def _coordinator_dispatch(self, task: str) -> TaskResult:
        """Use the coordinator to dispatch across specialists."""
        if not self._coordinator:
            return TaskResult(content="No coordinator.", agent_id="orchestrator", error="no_coordinator")

        dispatch_result = await self._coordinator.dispatch_to_specialists(task)
        results = dispatch_result.get("specialist_results", [])

        if not results:
            return TaskResult(content="No specialist results.", agent_id="orchestrator")

        # Aggregate
        combined = "\n\n".join(
            f"[{r['role'].upper()}]\n{r['output']}" for r in results
        )
        avg_conf = sum(r["confidence"] for r in results) / len(results)
        return TaskResult(
            content=combined,
            agent_id="coordinator",
            confidence=avg_conf,
        )

    async def _dispatch_to_cell(self, cell: Cell, task: str) -> TaskResult:
        msg = Message(
            type=MessageType.TASK_REQUEST,
            sender="orchestrator",
            receiver=cell.id,
            payload={"task": task},
        )
        protein = await cell.receive(msg)
        if protein is None:
            return TaskResult(content="Cell error.", agent_id=cell.id, error="null_protein")
        return cell.as_task_result(protein)

    def _route(self, task: str, strategy: str) -> Cell:
        """Simple keyword-based routing when strategy is not 'full'."""
        task_lower = task.lower()

        if strategy != "auto":
            role_map = {
                "reasoning": AgentRole.REASONING,
                "coding":    AgentRole.CODING,
                "retrieval": AgentRole.RETRIEVAL,
            }
            role = role_map.get(strategy, AgentRole.REASONING)
            cell = self._get_cell_by_role(role)
            return cell or self._fallback_cell()

        # Auto-detect
        if any(kw in task_lower for kw in ["code", "write", "python", "function", "script", "implement"]):
            return self._get_cell_by_role(AgentRole.CODING) or self._fallback_cell()
        if any(kw in task_lower for kw in ["find", "search", "lookup", "retrieve", "what is"]):
            return self._get_cell_by_role(AgentRole.RETRIEVAL) or self._fallback_cell()
        return self._get_cell_by_role(AgentRole.REASONING) or self._fallback_cell()

    # ------------------------------------------------------------------
    # Self-improvement loop
    # ------------------------------------------------------------------

    async def _health_loop(self):
        """
        Periodically check cell DNA fitness.
        Mutate underperforming cells to improve adaptation.
        """
        while self._running:
            await asyncio.sleep(self.HEALTH_CHECK_INTERVAL)
            self._run_health_check()

    def _run_health_check(self):
        for cell in self._cells.values():
            fitness = cell.dna.fitness
            if fitness < self.MUTATION_THRESHOLD and cell.dna.total_expressions > 5:
                logger.info(
                    f"Health: {cell.id} fitness={fitness:.2f} < {self.MUTATION_THRESHOLD} "
                    f"→ triggering DNA mutation"
                )
                cell.dna = cell.dna.mutate(mutation_rate=0.15)

    # ------------------------------------------------------------------
    # Cell management
    # ------------------------------------------------------------------

    def _register_cell(self, cell: Cell):
        self._cells[cell.id] = cell

    def add_cell(self, cell: Cell):
        """Dynamically add a new cell to the organism."""
        self._register_cell(cell)
        self.bus.register(cell.id, cell.receive)
        logger.info(f"Organism: added cell {cell.id}")

    def remove_cell(self, cell_id: str):
        self._cells.pop(cell_id, None)
        logger.info(f"Organism: removed cell {cell_id}")

    def _get_cell_by_role(self, role: AgentRole) -> Optional[Cell]:
        for cell in self._cells.values():
            if cell.role == role:
                return cell
        return None

    def _fallback_cell(self) -> Cell:
        return next(iter(self._cells.values()))

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    async def _on_broadcast(self, message: Message):
        logger.debug(f"Broadcast: {message.type.value} from {message.sender}")

    def status(self) -> dict:
        return {
            "cells": {cid: cell.status() for cid, cell in self._cells.items()},
            "bus_metrics": self.bus.metrics,
            "memory_status": self.memory.status(),
            "available_tools": self.tools.available_tools,
        }

    def cell_population(self) -> list[dict]:
        return [
            {"id": c.id, "role": c.role.value, "fitness": round(c.dna.fitness, 3)}
            for c in self._cells.values()
        ]

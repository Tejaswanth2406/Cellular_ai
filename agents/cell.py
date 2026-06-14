"""
Cell: The fundamental autonomous unit of the Cellular AI Architecture.

Each cell:
  - Carries a DNA blueprint that encodes its behaviour
  - Uses a Ribosome to translate DNA → action sequence
  - Listens for messages on the Event Bus
  - Produces Proteins (results) and signals back on the bus

The cell does NOT call other cells directly.
All communication is through signal emission on the EventBus.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from cellular_ai.core.models import (
    AgentRole, CellState, Message, MessageType, TaskResult,
)
from cellular_ai.core.dna import DNA, Ribosome, Protein, CodonType, Codon, DNAFactory

logger = logging.getLogger(__name__)


@dataclass
class CellMetrics:
    """Runtime statistics for a single cell."""
    tasks_received: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    total_latency_ms: float = 0.0
    proteins_produced: int = 0
    mutations: int = 0

    @property
    def avg_latency_ms(self) -> float:
        n = self.tasks_completed + self.tasks_failed
        return self.total_latency_ms / n if n > 0 else 0.0

    @property
    def success_rate(self) -> float:
        total = self.tasks_completed + self.tasks_failed
        return self.tasks_completed / total if total > 0 else 1.0


class Cell(ABC):
    """
    Abstract base class for all cognitive cells.

    Subclass and implement `_build_codon_handlers` to register
    what each CodonType actually does in this cell.
    """

    def __init__(
        self,
        role: AgentRole,
        dna: Optional[DNA] = None,
        cell_id: Optional[str] = None,
        bus=None,
        memory=None,
        tool_registry=None,
    ):
        self.id = cell_id or f"{role.value}-{str(uuid.uuid4())[:6]}"
        self.role = role
        self.state = CellState.IDLE
        self.dna: DNA = dna or self._default_dna()
        self.ribosome = Ribosome()
        self.metrics = CellMetrics()
        self._bus = bus
        self._memory = memory
        self._tool_registry = tool_registry
        self._context: dict[str, Any] = {}  # Shared execution context

        # Register codon handlers
        self._build_codon_handlers()
        logger.info(f"Cell {self.id} initialised | DNA: {self.dna}")

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    @abstractmethod
    def _default_dna(self) -> DNA:
        """Return the default DNA for this cell role."""
        ...

    def _build_codon_handlers(self):
        """
        Register handlers for each CodonType this cell can execute.
        Override in subclasses to add specialised behaviour.
        """
        self.ribosome.register_handler(CodonType.THINK,       self._handle_think)
        self.ribosome.register_handler(CodonType.RECALL,      self._handle_recall)
        self.ribosome.register_handler(CodonType.STORE,       self._handle_store)
        self.ribosome.register_handler(CodonType.USE_TOOL,    self._handle_use_tool)
        self.ribosome.register_handler(CodonType.VALIDATE,    self._handle_validate)
        self.ribosome.register_handler(CodonType.EMIT_SIGNAL, self._handle_emit_signal)
        self.ribosome.register_handler(CodonType.BRANCH,      self._handle_branch)
        self.ribosome.register_handler(CodonType.SYNTHESIZE,  self._handle_synthesize)
        self.ribosome.register_handler(CodonType.MUTATE_SELF, self._handle_mutate_self)

    # ------------------------------------------------------------------
    # Main entry: receive a task message and act
    # ------------------------------------------------------------------

    async def receive(self, message: Message) -> Optional[Protein]:
        """
        Entry point: a message arrives → cell activates its DNA → produces a Protein.
        """
        self.state = CellState.ACTIVE
        self.metrics.tasks_received += 1
        start = time.time()

        # Seed the shared context with the incoming task
        self._context = {
            "task": message.payload.get("task", ""),
            "message_id": message.id,
            "sender": message.sender,
            "history": message.payload.get("history", []),
        }

        try:
            # Step 1: Transcription — DNA → codon sequence
            sequence = self.dna.transcribe()
            logger.debug(f"{self.id}: transcribed {len(sequence)} codons")

            # Step 2: Translation — Ribosome executes codons → Protein
            protein = await self.ribosome.translate(sequence, self._context)

            latency = (time.time() - start) * 1000
            protein.latency_ms = latency
            self.metrics.proteins_produced += 1
            self.metrics.total_latency_ms += latency

            if protein.success:
                self.metrics.tasks_completed += 1
                self.dna.record_outcome(True)
            else:
                self.metrics.tasks_failed += 1
                self.dna.record_outcome(False)

            self.state = CellState.IDLE

            # Optionally send result back on the bus
            if self._bus and message.receiver != "broadcast":
                reply = message.reply(
                    MessageType.TASK_RESULT,
                    {"result": protein.output, "confidence": protein.confidence},
                )
                await self._bus.publish(reply)

            return protein

        except Exception as e:
            self.state = CellState.ERROR
            self.metrics.tasks_failed += 1
            self.dna.record_outcome(False)
            logger.error(f"{self.id} fatal error: {e}")
            return None

    def as_task_result(self, protein: Protein) -> TaskResult:
        return TaskResult(
            content=protein.output,
            agent_id=self.id,
            confidence=protein.confidence,
            latency_ms=protein.latency_ms,
            error=None if protein.success else f"{len(protein.errors)} codon errors",
        )

    # ------------------------------------------------------------------
    # Default codon handlers (can be overridden in subclasses)
    # ------------------------------------------------------------------

    async def _handle_think(self, codon: Codon, context: dict) -> str:
        """Default THINK: return a placeholder. Override with LLM call."""
        prompt_key = codon.params.get("prompt_key", "default")
        task = context.get("task", "")
        return f"[{self.role.value}] thinking about '{task[:60]}' via prompt '{prompt_key}'"

    async def _handle_recall(self, codon: Codon, context: dict) -> list[str]:
        """Retrieve entries from memory."""
        if not self._memory:
            return []
        query = context.get("task", "")
        top_k = codon.params.get("top_k", 5)
        return await self._memory.search(query, top_k=top_k)

    async def _handle_store(self, codon: Codon, context: dict) -> str:
        """Store current context output to memory."""
        if not self._memory:
            return "no_memory"
        content = context.get("task", "") + " → " + str(context.get("output", ""))
        tags = codon.params.get("tags", [self.role.value])
        entry_id = await self._memory.store(content, agent_id=self.id, tags=tags)
        return entry_id

    async def _handle_use_tool(self, codon: Codon, context: dict) -> Any:
        """Execute a sandboxed tool."""
        if not self._tool_registry:
            return {"status": "no_tool_registry"}
        tool_name = codon.params.get("tool", "noop")
        sandbox = codon.params.get("sandbox", True)
        payload = {"code": context.get("task", ""), **codon.params}
        return await self._tool_registry.execute(tool_name, payload, sandboxed=sandbox)

    async def _handle_validate(self, codon: Codon, context: dict) -> bool:
        """Run a constraint / safety check."""
        check = codon.params.get("check", "default")
        # Default: pass all checks (override in SafetyCell)
        logger.debug(f"{self.id}: validate check='{check}' → PASS")
        return True

    async def _handle_emit_signal(self, codon: Codon, context: dict) -> str:
        """Publish a signal on the event bus."""
        if not self._bus:
            return "no_bus"
        signal = codon.params.get("signal", "generic_signal")
        msg = Message(
            type=MessageType.BROADCAST,
            sender=self.id,
            receiver="broadcast",
            payload={"signal": signal, "context": context},
        )
        await self._bus.publish(msg)
        return signal

    async def _handle_branch(self, codon: Codon, context: dict) -> str:
        """
        Evaluate a condition and activate/silence genes accordingly.
        Condition is evaluated against context values.
        """
        condition = codon.params.get("condition", "False")
        true_gene = codon.params.get("true_gene")
        false_gene = codon.params.get("false_gene")

        # Simple eval: replace variable names with context values
        try:
            result = bool(eval(  # noqa: S307
                condition,
                {"__builtins__": {}},
                {k: v for k, v in context.items() if isinstance(v, (int, float, bool, str))},
            ))
        except Exception:
            result = False

        if result and true_gene:
            self.dna.activate_gene(true_gene)
            if false_gene:
                self.dna.silence_gene(false_gene)
            return f"branch→{true_gene}"
        elif not result and false_gene:
            self.dna.activate_gene(false_gene)
            if true_gene:
                self.dna.silence_gene(true_gene)
            return f"branch→{false_gene}"
        return "branch→no_change"

    async def _handle_synthesize(self, codon: Codon, context: dict) -> str:
        """Merge multiple recalled results into a single output."""
        strategy = codon.params.get("strategy", "concat")
        recalled = context.get("recalled", [])
        if not recalled:
            return context.get("task", "")
        if strategy == "concat":
            return "\n".join(str(r) for r in recalled)
        return str(recalled[0]) if recalled else ""

    async def _handle_mutate_self(self, codon: Codon, context: dict) -> str:
        """Trigger a DNA mutation for adaptive behaviour."""
        rate = codon.params.get("rate", 0.1)
        self.dna = self.dna.mutate(mutation_rate=rate)
        self.metrics.mutations += 1
        logger.info(f"{self.id}: DNA mutated → gen {self.dna.generation}")
        return f"mutated:gen{self.dna.generation}"

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def status(self) -> dict:
        return {
            "id": self.id,
            "role": self.role.value,
            "state": self.state.value,
            "dna": repr(self.dna),
            "metrics": {
                "tasks_received": self.metrics.tasks_received,
                "tasks_completed": self.metrics.tasks_completed,
                "tasks_failed": self.metrics.tasks_failed,
                "avg_latency_ms": round(self.metrics.avg_latency_ms, 2),
                "success_rate": round(self.metrics.success_rate, 3),
                "mutations": self.metrics.mutations,
            },
        }

    def __repr__(self):
        return f"Cell({self.id} state={self.state.value} dna_fit={self.dna.fitness:.2f})"

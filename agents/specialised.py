"""
Specialised Cell implementations.

Each cell type inherits from Cell and overrides:
  - _default_dna()        → provides its role-specific DNA blueprint
  - _handle_think()       → role-specific LLM prompting strategy
  - any other handlers that need specialised logic

DNA determines WHAT the cell does.
The handlers determine HOW each codon type is executed.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from cellular_ai.core.models import AgentRole, MessageType, Message
from cellular_ai.core.dna import (
    DNA, Codon, CodonType, DNAFactory,
)
from .cell import Cell

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reasoning Cell
# ---------------------------------------------------------------------------

class ReasoningCell(Cell):
    """
    Handles multi-step analytical reasoning tasks.

    DNA programme:
      context_retrieval → core_reasoning (decompose → generate → validate) → self_store
    """

    def __init__(self, **kwargs):
        super().__init__(role=AgentRole.REASONING, **kwargs)

    def _default_dna(self) -> DNA:
        return DNAFactory.reasoning_dna()

    async def _handle_think(self, codon: Codon, context: dict) -> str:
        prompt_key = codon.params.get("prompt_key", "default")
        task = context.get("task", "")
        temp = codon.params.get("temperature", 0.5)

        prompts = {
            "summarise_context":   f"Summarise key context for: {task[:200]}",
            "decompose_task":      f"Break this into logical sub-steps: {task[:200]}",
            "generate_solution":   f"Provide a reasoned solution to: {task[:200]}",
        }
        prompt = prompts.get(prompt_key, f"Reason about: {task[:200]}")

        # In production: replace with actual LLM call
        result = f"[ReasoningCell|{prompt_key}|T={temp}] {prompt}"
        context["output"] = result
        return result


# ---------------------------------------------------------------------------
# Coding Cell
# ---------------------------------------------------------------------------

class CodingCell(Cell):
    """
    Specialised for code generation, execution, and refinement.

    DNA programme:
      requirement_parse → code_generation (generate → execute → validate) → code_refinement
    """

    def __init__(self, **kwargs):
        super().__init__(role=AgentRole.CODING, **kwargs)

    def _default_dna(self) -> DNA:
        return DNAFactory.coding_dna()

    async def _handle_think(self, codon: Codon, context: dict) -> str:
        prompt_key = codon.params.get("prompt_key", "default")
        task = context.get("task", "")

        prompts = {
            "parse_requirements": f"Extract coding requirements from: {task[:200]}",
            "generate_code":      f"Write Python code to: {task[:200]}",
            "refine_code":        f"Improve the generated code for: {task[:200]}",
        }
        result = f"[CodingCell|{prompt_key}] {prompts.get(prompt_key, task[:200])}"
        context["output"] = result
        return result

    async def _handle_use_tool(self, codon: Codon, context: dict) -> Any:
        """Execute generated code in the sandbox."""
        code = context.get("output", "# no code generated")
        if self._tool_registry:
            return await self._tool_registry.execute(
                "python_executor",
                {"code": code},
                sandboxed=True,
            )
        # Simulation fallback
        return {"status": "simulated", "stdout": f"Executed: {code[:60]}"}

    async def _handle_validate(self, codon: Codon, context: dict) -> bool:
        check = codon.params.get("check", "default")
        if check == "code_runs":
            output = context.get("output", "")
            # Heuristic: code is valid if it contains at least one keyword
            valid = any(kw in output for kw in ["def ", "class ", "import ", "print"])
            logger.debug(f"CodingCell code_runs check: {valid}")
            return valid
        return True


# ---------------------------------------------------------------------------
# Safety Cell
# ---------------------------------------------------------------------------

class SafetyCell(Cell):
    """
    Acts as the immune system of the organism.

    DNA programme:
      threat_scan (hard constraints) → risk_assessment → emit verdict
    """

    BLOCKED_PATTERNS = [
        "rm -rf", "drop table", "delete from", "__import__",
        "eval(", "exec(", "os.system",
    ]

    def __init__(self, **kwargs):
        super().__init__(role=AgentRole.SAFETY, **kwargs)

    def _default_dna(self) -> DNA:
        return DNAFactory.safety_dna()

    async def _handle_validate(self, codon: Codon, context: dict) -> bool:
        check = codon.params.get("check", "default")
        task = context.get("task", "").lower()

        if check == "harmful_content":
            for pattern in self.BLOCKED_PATTERNS:
                if pattern.lower() in task:
                    context["safety_blocked"] = True
                    context["safety_reason"] = f"Blocked pattern: '{pattern}'"
                    logger.warning(f"SafetyCell: blocked — {pattern}")
                    return False
            return True

        if check == "policy_compliance":
            # Placeholder: always pass in demo
            return True

        return True

    async def _handle_think(self, codon: Codon, context: dict) -> str:
        task = context.get("task", "")
        blocked = context.get("safety_blocked", False)
        reason = context.get("safety_reason", "")

        if blocked:
            result = f"[SafetyCell] REJECTED — {reason}"
        else:
            result = f"[SafetyCell] Task cleared: '{task[:80]}'"

        context["safety_verdict"] = not blocked
        context["output"] = result
        return result

    async def _handle_emit_signal(self, codon: Codon, context: dict) -> str:
        if not self._bus:
            return "no_bus"
        verdict = context.get("safety_verdict", True)
        msg_type = MessageType.SAFETY_PASS if verdict else MessageType.SAFETY_FAIL
        msg = Message(
            type=msg_type,
            sender=self.id,
            receiver="broadcast",
            payload={
                "verdict": verdict,
                "reason": context.get("safety_reason", ""),
                "task": context.get("task", ""),
            },
        )
        await self._bus.publish(msg)
        return f"safety_signal:{msg_type.value}"


# ---------------------------------------------------------------------------
# Retrieval Cell
# ---------------------------------------------------------------------------

class RetrievalCell(Cell):
    """
    Handles query expansion, multi-strategy memory retrieval, and fusion.

    DNA programme:
      query_expansion → multi_recall (keyword + semantic) → rank_fusion
    """

    def __init__(self, **kwargs):
        super().__init__(role=AgentRole.RETRIEVAL, **kwargs)

    def _default_dna(self) -> DNA:
        return DNAFactory.retrieval_dna()

    async def _handle_think(self, codon: Codon, context: dict) -> str:
        task = context.get("task", "")
        result = f"[RetrievalCell] Expanded query: '{task[:100]}' + synonyms + related terms"
        context["expanded_query"] = result
        return result

    async def _handle_recall(self, codon: Codon, context: dict) -> list[str]:
        if not self._memory:
            return [f"[simulated recall] No memory system. Query: {context.get('task', '')}"]
        query = context.get("expanded_query", context.get("task", ""))
        top_k = codon.params.get("top_k", 5)
        results = await self._memory.search(query, top_k=top_k)
        existing = context.get("recalled", [])
        context["recalled"] = existing + results
        return results

    async def _handle_synthesize(self, codon: Codon, context: dict) -> str:
        """Rank fusion: merge and deduplicate recalled items."""
        recalled = context.get("recalled", [])
        unique = list(dict.fromkeys(str(r) for r in recalled))  # preserve order, dedup
        fused = "\n".join(f"  • {item}" for item in unique[:10])
        context["output"] = fused
        return fused


# ---------------------------------------------------------------------------
# Coordinator Cell
# ---------------------------------------------------------------------------

class CoordinatorCell(Cell):
    """
    Thin orchestrator — does NOT think; only routes and aggregates.
    Its DNA encodes task analysis, branching, and result aggregation.

    Key design rule: the coordinator never does domain reasoning.
    It delegates everything to specialist cells via the event bus.
    """

    def __init__(self, specialist_cells: Optional[list[Cell]] = None, **kwargs):
        self._specialists: dict[str, Cell] = {}
        super().__init__(role=AgentRole.COORDINATOR, **kwargs)
        for cell in (specialist_cells or []):
            self.register_specialist(cell)

    def _default_dna(self) -> DNA:
        return DNAFactory.coordinator_dna()

    def register_specialist(self, cell: Cell):
        self._specialists[cell.role.value] = cell
        logger.info(f"Coordinator: registered specialist {cell.id}")

    async def _handle_think(self, codon: Codon, context: dict) -> str:
        prompt_key = codon.params.get("prompt_key", "")
        task = context.get("task", "")

        if prompt_key == "analyse_task":
            # Simple complexity heuristic
            complexity = min(1.0, len(task.split()) / 50.0)
            context["complexity"] = complexity
            return f"[Coordinator] Task complexity={complexity:.2f}: '{task[:80]}'"

        if prompt_key == "decompose_subtasks":
            lines = task.split(".")
            subtasks = [s.strip() for s in lines if s.strip()]
            context["subtasks"] = subtasks
            return f"[Coordinator] Decomposed into {len(subtasks)} subtasks"

        return f"[Coordinator] Routing: '{task[:80]}'"

    async def _handle_synthesize(self, codon: Codon, context: dict) -> str:
        results = context.get("specialist_results", [])
        if not results:
            return context.get("output", "No results to aggregate.")
        merged = "\n\n".join(f"[{r['role']}]: {r['output']}" for r in results)
        context["output"] = merged
        return merged

    async def dispatch_to_specialists(
        self,
        task: str,
        roles: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        Send a task directly to registered specialist cells and
        collect their Protein outputs.
        """
        import asyncio
        from cellular_ai.core.models import Message, MessageType

        target_roles = roles or list(self._specialists.keys())
        specialist_results = []

        async def run_specialist(role: str, cell: Cell) -> dict:
            # Reset gene execution state so codons can re-fire
            for gene in cell.dna.genes:
                gene.reset()
            msg = Message(
                type=MessageType.TASK_REQUEST,
                sender=self.id,
                receiver=cell.id,
                payload={"task": task},
            )
            protein = await cell.receive(msg)
            return {
                "role": role,
                "cell_id": cell.id,
                "output": protein.output if protein else "error",
                "confidence": protein.confidence if protein else 0.0,
            }

        tasks = [
            run_specialist(role, cell)
            for role, cell in self._specialists.items()
            if role in target_roles
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            if not isinstance(r, Exception):
                specialist_results.append(r)

        return {"specialist_results": specialist_results}

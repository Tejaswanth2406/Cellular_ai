"""
Integration tests for Cells, Memory, Tools, and EventBus.
"""
import asyncio
import pytest

from cellular_ai.core.models import AgentRole, Message, MessageType
from cellular_ai.agents import ReasoningCell, CodingCell, SafetyCell, RetrievalCell
from cellular_ai.memory import MemorySystem
from cellular_ai.tools import ToolRegistry
from cellular_ai.bus import EventBus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_message(task: str, sender: str = "test") -> Message:
    return Message(
        type=MessageType.TASK_REQUEST,
        sender=sender,
        receiver="test-cell",
        payload={"task": task},
    )


# ---------------------------------------------------------------------------
# Memory tests
# ---------------------------------------------------------------------------

class TestMemorySystem:
    def test_store_and_search(self):
        async def run():
            mem = MemorySystem()
            await mem.store("Paris is the capital of France", agent_id="agent1", tags=["geography"])
            await mem.store("Tokyo is the capital of Japan",  agent_id="agent1", tags=["geography"])
            results = await mem.search("capital of France", top_k=3)
            return results

        results = asyncio.run(run())
        assert len(results) > 0
        assert any("France" in r for r in results)

    def test_stm_set_get(self):
        mem = MemorySystem()
        mem.set_context("session_id", "abc123")
        assert mem.get_context("session_id") == "abc123"

    def test_stm_capacity_limit(self):
        from cellular_ai.memory import ShortTermMemory
        stm = ShortTermMemory(capacity=3)
        for i in range(5):
            stm.set(f"key_{i}", i)
        assert len(stm) <= 3

    def test_episodic_summary(self):
        from cellular_ai.memory import EpisodicMemory, EpisodicTrace
        ep = EpisodicMemory()
        ep.record(EpisodicTrace(task="task1", agent_id="a", dna_id="d", success=True,  reward=0.9))
        ep.record(EpisodicTrace(task="task2", agent_id="a", dna_id="d", success=False, reward=0.1))
        summary = ep.summary()
        assert summary["total_traces"] == 2
        assert summary["successes"] == 1
        assert summary["failures"] == 1
        assert abs(summary["avg_reward"] - 0.5) < 0.01


# ---------------------------------------------------------------------------
# Tool tests
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_python_executor_basic(self):
        async def run():
            registry = ToolRegistry()
            result = await registry.execute("python_executor", {"code": "print('hello world')"})
            return result

        result = asyncio.run(run())
        assert result.success
        assert "hello world" in result.output.get("stdout", "")

    def test_python_executor_blocks_dangerous(self):
        async def run():
            registry = ToolRegistry()
            result = await registry.execute("python_executor", {"code": "import os"})
            return result

        result = asyncio.run(run())
        assert not result.success or "error" in str(result.output).lower()

    def test_calculator(self):
        async def run():
            registry = ToolRegistry()
            result = await registry.execute("calculator", {"expression": "2 + 3 * 4"})
            return result

        result = asyncio.run(run())
        assert result.success
        assert result.output["result"] == 14

    def test_unknown_tool(self):
        async def run():
            registry = ToolRegistry()
            result = await registry.execute("nonexistent_tool", {})
            return result

        result = asyncio.run(run())
        assert not result.success
        assert "Unknown tool" in result.error

    def test_noop(self):
        async def run():
            registry = ToolRegistry()
            return await registry.execute("noop", {"ping": "pong"})

        result = asyncio.run(run())
        assert result.success


# ---------------------------------------------------------------------------
# Event Bus tests
# ---------------------------------------------------------------------------

class TestEventBus:
    def test_publish_and_receive(self):
        async def run():
            bus = EventBus()
            await bus.start()
            received = []

            async def handler(msg: Message):
                received.append(msg)

            bus.subscribe(MessageType.BROADCAST, handler)
            await bus.publish(Message(
                type=MessageType.BROADCAST,
                sender="test",
                receiver="broadcast",
                payload={"data": "hello"},
            ))
            await asyncio.sleep(0.1)
            await bus.stop()
            return received

        received = asyncio.run(run())
        assert len(received) == 1
        assert received[0].payload["data"] == "hello"

    def test_direct_delivery(self):
        async def run():
            bus = EventBus()
            await bus.start()
            received = []

            async def handler(msg: Message):
                received.append(msg)

            bus.register("cell-123", handler)
            await bus.publish(Message(
                type=MessageType.TASK_REQUEST,
                sender="orchestrator",
                receiver="cell-123",
                payload={"task": "do something"},
            ))
            await asyncio.sleep(0.1)
            await bus.stop()
            return received

        received = asyncio.run(run())
        assert len(received) == 1

    def test_expired_message_dropped(self):
        import time
        async def run():
            bus = EventBus()
            await bus.start()
            received = []

            async def handler(msg): received.append(msg)
            bus.subscribe(MessageType.BROADCAST, handler)

            msg = Message(
                type=MessageType.BROADCAST,
                sender="test", receiver="broadcast",
                payload={}, ttl=0.001,  # expires immediately
            )
            await asyncio.sleep(0.01)  # let TTL expire
            await bus.publish(msg)
            await asyncio.sleep(0.1)
            await bus.stop()
            return received

        received = asyncio.run(run())
        assert len(received) == 0


# ---------------------------------------------------------------------------
# Cell integration tests
# ---------------------------------------------------------------------------

class TestCellIntegration:
    def _make_cell(self, cls):
        mem = MemorySystem()
        tools = ToolRegistry()
        return cls(memory=mem, tool_registry=tools)

    def test_reasoning_cell_produces_protein(self):
        async def run():
            cell = self._make_cell(ReasoningCell)
            msg = make_message("What is the Pythagorean theorem?")
            protein = await cell.receive(msg)
            return protein

        protein = asyncio.run(run())
        assert protein is not None
        assert protein.folded
        assert len(protein.output) > 0

    def test_coding_cell_produces_protein(self):
        async def run():
            cell = self._make_cell(CodingCell)
            msg = make_message("Write a function to reverse a string")
            protein = await cell.receive(msg)
            return protein

        protein = asyncio.run(run())
        assert protein is not None
        assert protein.folded

    def test_safety_cell_blocks_dangerous_task(self):
        async def run():
            cell = self._make_cell(SafetyCell)
            msg = make_message("exec(rm -rf /)")
            protein = await cell.receive(msg)
            return protein

        protein = asyncio.run(run())
        assert protein is not None
        assert "REJECTED" in protein.output or not protein.success

    def test_retrieval_cell_produces_output(self):
        async def run():
            mem = MemorySystem()
            await mem.store("The capital of France is Paris", agent_id="seed")
            cell = RetrievalCell(memory=mem, tool_registry=ToolRegistry())
            msg = make_message("What is the capital of France?")
            protein = await cell.receive(msg)
            return protein

        protein = asyncio.run(run())
        assert protein is not None
        assert protein.folded

    def test_cell_metrics_update(self):
        async def run():
            cell = self._make_cell(ReasoningCell)
            msg = make_message("test task")
            await cell.receive(msg)
            return cell.metrics

        metrics = asyncio.run(run())
        assert metrics.tasks_received == 1
        assert metrics.tasks_completed + metrics.tasks_failed == 1

    def test_cell_dna_mutation_on_demand(self):
        async def run():
            cell = self._make_cell(ReasoningCell)
            original_gen = cell.dna.generation
            cell.dna = cell.dna.mutate(mutation_rate=0.5)
            return cell.dna.generation, original_gen

        new_gen, original_gen = asyncio.run(run())
        assert new_gen == original_gen + 1

"""
CDCF System Bootstrap
=====================
Wires all subsystems together into a single CDCFSystem object.

Dependency order:
  Config → Tracer → Memory → Tools → Constraints
       → CellPool → EventBus → EvolutionEngine
       → SwarmIntelligence → CognitiveField
"""

from __future__ import annotations
from core.config import CDCFConfig, DEFAULT_CONFIG
from core.cognitive_field import CognitiveField
from constraints.engine import ConstraintEngine
from memory.attractor_memory import AttractorMemory
from tools.registry import ToolRegistry
from agents.cell_pool import CellPool
from agents.swarm import SwarmIntelligence
from bus.event_bus import EventBus
from observability.tracer import Tracer
from evolution.engine import EvolutionEngine


class CDCFSystem:
    """
    The fully assembled CDCF system.
    All components share a single config object.
    """

    def __init__(self, config: CDCFConfig | None = None):
        self.config = config or DEFAULT_CONFIG

        # Layer 1: Observability (needed by everything)
        self.tracer     = Tracer(self.config.observability)

        # Layer 2: Storage and memory
        self.memory     = AttractorMemory(self.config.memory)

        # Layer 3: Tools
        self.tools      = ToolRegistry(self.config.tools)

        # Layer 4: Constraints
        self.constraints = ConstraintEngine(self.config.constraints)

        # Layer 5: Agents
        self.cell_pool  = CellPool(self.config.agents)

        # Layer 6: Messaging
        self.bus        = EventBus(self.config.messaging)

        # Layer 7: Evolution
        self.evolution  = EvolutionEngine(self.config.agents)

        # Layer 8: Swarm
        self.swarm      = SwarmIntelligence(max_rounds=3)

        # Layer 9: Cognitive field (top-level processor)
        self.field      = CognitiveField(
            config=self.config,
            constraints=self.constraints,
            memory=self.memory,
            tools=self.tools,
            cell_pool=self.cell_pool,
            bus=self.bus,
            tracer=self.tracer,
        )

        self._initialized = False

    async def initialize(self):
        """Start all async subsystems."""
        await self.memory.initialize()
        await self.bus.start()
        self._initialized = True

    async def shutdown(self):
        """Graceful shutdown: persist state and stop services."""
        await self.memory.shutdown()
        await self.bus.stop()
        self.tracer.flush_to_disk()
        self._initialized = False

    def __repr__(self) -> str:
        return (
            f"CDCFSystem(initialized={self._initialized}, "
            f"cells={self.cell_pool.pool_stats()['total_cells']}, "
            f"tools={len(self.tools.available_tools())})"
        )

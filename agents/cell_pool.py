"""
Cell Pool
=========
Manages the population of cognitive cells (agents).

Each cell has:
  - Role (reasoning, coding, retrieval, safety, adversarial, synthesis)
  - Energy (consumed per task, replenished over time)
  - Fitness (derived from success rate)
  - Status (idle | busy | failed)

Cells with low fitness can be replaced by the evolution engine.
Cells compete for energy in a market-like economy.
"""

from __future__ import annotations
import random
import time
import uuid
from core.models import CellDescriptor, AgentRole
from core.config import AgentConfig


class CellPool:
    """
    Manages a population of cognitive cells.
    Provides role-based cell selection for the field engine.
    """

    DEFAULT_ROLE_DISTRIBUTION = [
        AgentRole.REASONING,
        AgentRole.CODING,
        AgentRole.RETRIEVAL,
        AgentRole.SAFETY,
        AgentRole.ADVERSARIAL,
        AgentRole.SYNTHESIS,
    ]

    def __init__(self, config: AgentConfig):
        self.config = config
        self._cells: dict[str, CellDescriptor] = {}
        self._task_history: list[dict] = []
        self._task_count = 0
        self._initialize_pool()

    def _initialize_pool(self):
        """Seed the pool with one cell per default role."""
        for role in self.DEFAULT_ROLE_DISTRIBUTION:
            self._spawn_cell(role)

    def _spawn_cell(self, role: AgentRole) -> CellDescriptor:
        cell = CellDescriptor(
            id=f"cell_{role.value}_{str(uuid.uuid4())[:4]}",
            role=role,
            energy=self.config.energy_start,
        )
        self._cells[cell.id] = cell
        return cell

    # ── Public API ────────────────────────────────────────────────────────────

    def available_roles(self, max_count: int = 6) -> list[AgentRole]:
        """Return roles of viable cells, up to max_count."""
        viable = [c for c in self._cells.values() if c.is_viable]
        # Deduplicate by role — prefer highest energy per role
        role_to_cell: dict[AgentRole, CellDescriptor] = {}
        for cell in viable:
            if cell.role not in role_to_cell or cell.energy > role_to_cell[cell.role].energy:
                role_to_cell[cell.role] = cell
        return list(role_to_cell.keys())[:max_count]

    def get_cell_by_role(self, role: AgentRole) -> CellDescriptor | None:
        viable = [c for c in self._cells.values() if c.role == role and c.is_viable]
        if not viable:
            return None
        return max(viable, key=lambda c: c.energy)

    def record_task(self, role: AgentRole, success: bool, confidence: float):
        """Record a task outcome and update cell fitness."""
        cell = self.get_cell_by_role(role)
        if not cell:
            return
        cell.task_count += 1
        cell.consume(self.config.energy_per_task)
        if success:
            cell.fitness = min(cell.fitness + 0.05, 2.0)
        else:
            cell.error_count += 1
            cell.fitness = max(cell.fitness - 0.10, 0.0)

        self._task_history.append({
            "cell_id": cell.id, "role": role.value,
            "success": success, "confidence": confidence,
            "timestamp": time.time(),
        })
        self._task_count += 1

        # Periodic replenishment
        if self._task_count % 3 == 0:
            self._replenish_all()

        # Trigger evolution if interval reached
        if self._task_count % self.config.evolution_interval == 0:
            self._evolve()

    def pool_stats(self) -> dict:
        cells = list(self._cells.values())
        return {
            "total_cells": len(cells),
            "viable_cells": sum(1 for c in cells if c.is_viable),
            "roles": {role.value: 0 for role in AgentRole} | {
                c.role.value: sum(1 for x in cells if x.role == c.role)
                for c in cells
            },
            "avg_energy": round(sum(c.energy for c in cells) / max(len(cells), 1), 2),
            "avg_fitness": round(sum(c.fitness for c in cells) / max(len(cells), 1), 3),
            "total_tasks": self._task_count,
        }

    # ── Evolution ─────────────────────────────────────────────────────────────

    def _evolve(self):
        """
        Evolutionary step:
          1. Kill cells below survival threshold
          2. Replicate high-fitness cells
          3. Mutate (randomly reassign role of one cell)
        """
        cells = list(self._cells.values())
        threshold = self.config.survival_threshold

        # Cull weak cells (but keep at least one per role)
        roles_alive: dict[AgentRole, int] = {}
        for c in cells:
            roles_alive[c.role] = roles_alive.get(c.role, 0) + 1

        for cell in cells:
            if (cell.fitness < threshold
                    and roles_alive.get(cell.role, 0) > 1):
                cell.status = "failed"
                roles_alive[cell.role] -= 1

        # Replicate top performers
        sorted_cells = sorted(
            [c for c in cells if c.is_viable],
            key=lambda c: c.fitness, reverse=True
        )
        for cell in sorted_cells[:2]:
            if len(self._cells) < self.config.pool_size * 2:
                self._spawn_cell(cell.role)

        # Mutation: one random cell gets a new role
        viable = [c for c in self._cells.values() if c.is_viable]
        if viable and random.random() < self.config.mutation_rate:
            mutant = random.choice(viable)
            mutant.role = random.choice(list(AgentRole))

    def _replenish_all(self):
        """Restore some energy to all cells."""
        for cell in self._cells.values():
            cell.replenish(self.config.energy_replenish)

    def __repr__(self) -> str:
        stats = self.pool_stats()
        return (
            f"CellPool(cells={stats['total_cells']}, "
            f"viable={stats['viable_cells']}, "
            f"avg_energy={stats['avg_energy']})"
        )

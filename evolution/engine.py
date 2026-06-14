"""
Evolution Engine
================
Self-improving agent loop. The system researches its own performance
and generates improvements automatically.

Pipeline:
  Observe failures
       ↓
  Analyze traces
       ↓
  Generate improvements
       ↓
  Simulate in sandbox
       ↓
  Deploy if better

This is the research-grade tier of the CDCF architecture.
"""

from __future__ import annotations
import random
import time
import uuid
from dataclasses import dataclass, field
from core.models import AgentRole, CognitiveTrajectory
from core.config import AgentConfig


@dataclass
class Genome:
    """
    Genetic encoding of a cell's reasoning strategy.
    Successful genomes reproduce; failed ones disappear.
    """
    genome_id:          str
    role:               AgentRole
    confidence_bias:    float       # shift applied to base confidence
    exploration_rate:   float       # probability of trying new approach
    tool_affinity:      float       # likelihood of invoking tools
    memory_weight:      float       # how heavily to weight memory context
    step_depth:         int         # max reasoning steps
    generation:         int         = 0
    fitness_score:      float       = 1.0
    survived_rounds:    int         = 0
    mutations:          list[str]   = field(default_factory=list)

    def mutate(self, rate: float = 0.10) -> "Genome":
        """Produce a mutated offspring genome."""
        child = Genome(
            genome_id=str(uuid.uuid4())[:8],
            role=self.role,
            confidence_bias=self._mutate_float(self.confidence_bias, rate, -0.3, 0.3),
            exploration_rate=self._mutate_float(self.exploration_rate, rate, 0.0, 1.0),
            tool_affinity=self._mutate_float(self.tool_affinity, rate, 0.0, 1.0),
            memory_weight=self._mutate_float(self.memory_weight, rate, 0.0, 2.0),
            step_depth=max(1, self.step_depth + random.randint(-1, 1)),
            generation=self.generation + 1,
            fitness_score=self.fitness_score,
        )
        child.mutations.append(
            f"gen{child.generation}: conf_bias={child.confidence_bias:.3f}, "
            f"explore={child.exploration_rate:.2f}"
        )
        return child

    @staticmethod
    def _mutate_float(val: float, rate: float, lo: float, hi: float) -> float:
        delta = random.gauss(0, rate * (hi - lo))
        return round(max(lo, min(val + delta, hi)), 4)

    def crossover(self, other: "Genome") -> "Genome":
        """Produce offspring by crossing two parent genomes."""
        return Genome(
            genome_id=str(uuid.uuid4())[:8],
            role=random.choice([self.role, other.role]),
            confidence_bias=(self.confidence_bias + other.confidence_bias) / 2,
            exploration_rate=random.choice([self.exploration_rate, other.exploration_rate]),
            tool_affinity=(self.tool_affinity + other.tool_affinity) / 2,
            memory_weight=random.choice([self.memory_weight, other.memory_weight]),
            step_depth=random.choice([self.step_depth, other.step_depth]),
            generation=max(self.generation, other.generation) + 1,
            fitness_score=(self.fitness_score + other.fitness_score) / 2,
        )

    def to_dict(self) -> dict:
        return {
            "genome_id": self.genome_id,
            "role": self.role.value,
            "confidence_bias": self.confidence_bias,
            "exploration_rate": self.exploration_rate,
            "tool_affinity": self.tool_affinity,
            "memory_weight": self.memory_weight,
            "step_depth": self.step_depth,
            "generation": self.generation,
            "fitness_score": round(self.fitness_score, 4),
            "survived_rounds": self.survived_rounds,
        }


@dataclass
class EvolutionReport:
    generation:         int
    population_size:    int
    survivors:          int
    new_offspring:      int
    best_fitness:       float
    avg_fitness:        float
    dominant_role:      str
    improvements:       list[str]
    timestamp:          float = field(default_factory=time.time)


class EvolutionEngine:
    """
    Manages genome population and drives evolutionary improvement.

    Each cell in the pool has an associated genome.
    After each evaluation cycle:
      - Low-fitness genomes are culled
      - High-fitness genomes reproduce (with mutation)
      - Crossover between top performers generates novel strategies
    """

    SURVIVAL_THRESHOLD = 0.40
    POPULATION_CAP     = 20

    def __init__(self, config: AgentConfig):
        self.config  = config
        self._population: list[Genome] = []
        self._history:    list[EvolutionReport] = []
        self._generation  = 0
        self._initialize_population()

    def _initialize_population(self):
        """Seed one genome per agent role."""
        for role in AgentRole:
            genome = Genome(
                genome_id=str(uuid.uuid4())[:8],
                role=role,
                confidence_bias=round(random.uniform(-0.05, 0.10), 4),
                exploration_rate=round(random.uniform(0.10, 0.40), 4),
                tool_affinity=round(random.uniform(0.20, 0.70), 4),
                memory_weight=round(random.uniform(0.50, 1.50), 4),
                step_depth=random.randint(3, 8),
            )
            self._population.append(genome)

    # ── Public API ────────────────────────────────────────────────────────────

    def record_outcome(self, role: AgentRole, confidence: float, success: bool):
        """Update fitness of the genome for a given role based on outcome."""
        genome = self._get_genome(role)
        if genome is None:
            return
        delta = 0.08 if success else -0.12
        genome.fitness_score = round(
            max(0.0, min(genome.fitness_score + delta * confidence, 2.0)), 4
        )
        if success:
            genome.survived_rounds += 1

    def evolve(self) -> EvolutionReport:
        """Run one evolutionary generation."""
        self._generation += 1
        initial_size = len(self._population)

        # 1. Cull weak genomes (but keep at least one per role)
        survivors = self._cull()

        # 2. Reproduce top performers
        offspring = self._reproduce(survivors)

        # 3. Add offspring to population (capped)
        self._population.extend(offspring)
        if len(self._population) > self.POPULATION_CAP:
            self._population.sort(key=lambda g: g.fitness_score, reverse=True)
            self._population = self._population[:self.POPULATION_CAP]

        # 4. Detect improvements
        improvements = self._detect_improvements()

        report = EvolutionReport(
            generation=self._generation,
            population_size=len(self._population),
            survivors=len(survivors),
            new_offspring=len(offspring),
            best_fitness=max((g.fitness_score for g in self._population), default=0.0),
            avg_fitness=round(
                sum(g.fitness_score for g in self._population) / max(len(self._population), 1), 4
            ),
            dominant_role=self._dominant_role(),
            improvements=improvements,
        )
        self._history.append(report)
        return report

    def best_genome(self, role: AgentRole | None = None) -> Genome | None:
        pool = self._population
        if role:
            pool = [g for g in pool if g.role == role]
        return max(pool, key=lambda g: g.fitness_score, default=None)

    def population_summary(self) -> list[dict]:
        return [g.to_dict() for g in sorted(
            self._population, key=lambda g: g.fitness_score, reverse=True
        )]

    def history(self) -> list[dict]:
        return [
            {
                "generation": r.generation,
                "population_size": r.population_size,
                "survivors": r.survivors,
                "new_offspring": r.new_offspring,
                "best_fitness": r.best_fitness,
                "avg_fitness": r.avg_fitness,
                "dominant_role": r.dominant_role,
                "improvements": r.improvements,
            }
            for r in self._history
        ]

    # ── Internal ──────────────────────────────────────────────────────────────

    def _cull(self) -> list[Genome]:
        """Remove low-fitness genomes, preserving at least one per role."""
        role_survivors: dict[AgentRole, list[Genome]] = {}
        for g in self._population:
            role_survivors.setdefault(g.role, []).append(g)

        survivors = []
        for role, genomes in role_survivors.items():
            genomes.sort(key=lambda g: g.fitness_score, reverse=True)
            # Always keep the best per role
            survivors.append(genomes[0])
            # Keep others if above threshold
            survivors.extend(
                g for g in genomes[1:]
                if g.fitness_score >= self.SURVIVAL_THRESHOLD
            )

        self._population = survivors
        return survivors

    def _reproduce(self, survivors: list[Genome]) -> list[Genome]:
        """Generate offspring from top survivors."""
        if not survivors:
            return []

        top = sorted(survivors, key=lambda g: g.fitness_score, reverse=True)[:4]
        offspring = []

        # Mutation of top performers
        for genome in top[:2]:
            child = genome.mutate(self.config.mutation_rate)
            offspring.append(child)

        # Crossover between top pair
        if len(top) >= 2:
            cross = top[0].crossover(top[1])
            offspring.append(cross)

        return offspring

    def _get_genome(self, role: AgentRole) -> Genome | None:
        candidates = [g for g in self._population if g.role == role]
        return max(candidates, key=lambda g: g.fitness_score, default=None)

    def _dominant_role(self) -> str:
        if not self._population:
            return "none"
        best = max(self._population, key=lambda g: g.fitness_score)
        return best.role.value

    def _detect_improvements(self) -> list[str]:
        improvements = []
        if len(self._history) >= 2:
            prev = self._history[-2]
            curr_avg = sum(g.fitness_score for g in self._population) / max(len(self._population), 1)
            if curr_avg > prev.avg_fitness + 0.02:
                improvements.append(
                    f"Average fitness improved {prev.avg_fitness:.3f} → {curr_avg:.3f}"
                )
            best = self.best_genome()
            if best and best.generation > 1:
                improvements.append(
                    f"Best genome gen {best.generation} (role={best.role.value}, "
                    f"fitness={best.fitness_score:.3f})"
                )
        return improvements

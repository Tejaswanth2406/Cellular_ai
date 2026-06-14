"""
DNA Architecture for Cellular AI

Biological analogy → AI mapping:
  DNA         → Master plan / strategy for a cell
  Gene        → A named sub-plan (e.g. "gather_context", "verify_safety")
  Codon       → A single atomic action step within a gene
  Ribosome    → The runtime that reads DNA and executes codons
  Protein     → The produced output/effect of a gene expression
  Mutation    → Adaptive modification of a gene based on feedback
  Transcription → Converting a gene into a runnable action sequence

A Cell receives a task → its DNA is transcribed by the Ribosome
→ genes are expressed in order → codons fire actions
→ a Protein (result) is produced.
"""
from __future__ import annotations

import copy
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Codon — the smallest unit of action
# ---------------------------------------------------------------------------

class CodonType(str, Enum):
    """Atomic action types a codon can encode."""
    THINK        = "think"          # LLM reasoning step
    RECALL       = "recall"         # Fetch from memory
    STORE        = "store"          # Write to memory
    USE_TOOL     = "use_tool"       # Execute a sandboxed tool
    VALIDATE     = "validate"       # Safety / constraint check
    EMIT_SIGNAL  = "emit_signal"    # Publish a message on the event bus
    BRANCH       = "branch"         # Conditional fork
    SYNTHESIZE   = "synthesize"     # Merge multiple inputs into one output
    MUTATE_SELF  = "mutate_self"    # Trigger self-adaptation


@dataclass
class Codon:
    """
    A single, indivisible instruction encoded in a Gene.

    Analogous to a biological codon (triplet of nucleotides)
    that maps to a specific amino-acid / action.
    """
    type: CodonType
    params: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""

    # Runtime metrics (filled in after execution)
    executed: bool = False
    result: Any = None
    error: Optional[str] = None
    latency_ms: float = 0.0

    def mark_executed(self, result: Any, latency_ms: float = 0.0):
        self.executed = True
        self.result = result
        self.latency_ms = latency_ms

    def mark_failed(self, error: str):
        self.executed = True
        self.error = error

    def clone(self) -> "Codon":
        c = copy.deepcopy(self)
        c.id = str(uuid.uuid4())[:8]
        c.executed = False
        c.result = None
        c.error = None
        return c

    def __repr__(self):
        return f"Codon({self.type.value}:{self.id} params={list(self.params.keys())})"


# ---------------------------------------------------------------------------
# Gene — a named sequence of codons forming a sub-plan
# ---------------------------------------------------------------------------

@dataclass
class Gene:
    """
    A named plan composed of ordered Codons.

    Analogous to a biological gene: a segment of DNA that encodes
    a specific functional capability (e.g. 'context_retrieval',
    'adversarial_check', 'tool_execution').

    Genes can be expressed (run) independently or as part of the
    full DNA sequence.
    """
    name: str
    codons: list[Codon] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    priority: float = 0.5          # Higher = expressed first
    active: bool = True            # Silenced genes are skipped
    expression_count: int = 0      # How many times this gene has been run
    fitness: float = 1.0           # Adaptation score (0–1)

    def add_codon(self, codon: Codon) -> "Gene":
        self.codons.append(codon)
        return self

    def express(self) -> list[Codon]:
        """Return the ordered list of codons to execute (gene expression)."""
        self.expression_count += 1
        return [c for c in self.codons if not c.executed]

    def reset(self):
        """Reset execution state so the gene can be re-expressed."""
        for c in self.codons:
            c.executed = False
            c.result = None
            c.error = None

    def mutate(self, mutation_rate: float = 0.1) -> "Gene":
        """
        Randomly mutate codon params to adapt behaviour.
        Returns a new mutated Gene (original unchanged).
        """
        mutant = copy.deepcopy(self)
        mutant.id = str(uuid.uuid4())[:8]
        mutant.name = f"{self.name}_v{self.expression_count}"
        mutant.expression_count = 0

        for codon in mutant.codons:
            if random.random() < mutation_rate:
                # Flip temperature-like float params slightly
                for k, v in codon.params.items():
                    if isinstance(v, float):
                        codon.params[k] = max(0.0, min(1.0, v + random.gauss(0, 0.05)))

        return mutant

    def clone(self) -> "Gene":
        g = copy.deepcopy(self)
        g.id = str(uuid.uuid4())[:8]
        g.reset()
        return g

    def __repr__(self):
        return f"Gene({self.name}:{self.id} codons={len(self.codons)} fit={self.fitness:.2f})"


# ---------------------------------------------------------------------------
# DNA — the complete genetic programme of a cell
# ---------------------------------------------------------------------------

@dataclass
class DNA:
    """
    The master blueprint that fully determines a Cell's behaviour.

    A DNA is an ordered collection of Genes.  When the cell receives
    a task, its Ribosome transcribes the DNA, expresses each active
    Gene in priority order, and executes the resulting codon sequence.

    DNA can evolve:
      - silent mutations (param tweaks)
      - gene insertion / deletion
      - crossover with another DNA (experimental)
    """
    cell_role: str
    genes: list[Gene] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    generation: int = 0            # How many times this DNA has mutated
    created_at: float = field(default_factory=time.time)

    # Fitness tracking
    total_expressions: int = 0
    success_count: int = 0
    failure_count: int = 0

    @property
    def fitness(self) -> float:
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 1.0

    # ------------------------------------------------------------------
    # Gene management
    # ------------------------------------------------------------------

    def add_gene(self, gene: Gene) -> "DNA":
        self.genes.append(gene)
        self.genes.sort(key=lambda g: g.priority, reverse=True)
        return self

    def remove_gene(self, gene_name: str) -> "DNA":
        self.genes = [g for g in self.genes if g.name != gene_name]
        return self

    def silence_gene(self, gene_name: str):
        for g in self.genes:
            if g.name == gene_name:
                g.active = False

    def activate_gene(self, gene_name: str):
        for g in self.genes:
            if g.name == gene_name:
                g.active = True

    def get_gene(self, name: str) -> Optional[Gene]:
        return next((g for g in self.genes if g.name == name), None)

    # ------------------------------------------------------------------
    # Transcription — convert DNA into an executable codon sequence
    # ------------------------------------------------------------------

    def transcribe(self) -> list[tuple[str, Codon]]:
        """
        Transcription: read active genes in priority order and
        return a flat list of (gene_name, codon) tuples.
        This is what the Ribosome will execute.
        """
        self.total_expressions += 1
        sequence: list[tuple[str, Codon]] = []
        for gene in self.genes:
            if gene.active:
                for codon in gene.express():
                    sequence.append((gene.name, codon))
        return sequence

    # ------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------

    def mutate(self, mutation_rate: float = 0.1) -> "DNA":
        """Produce a mutated copy of this DNA."""
        child = copy.deepcopy(self)
        child.id = str(uuid.uuid4())[:8]
        child.generation = self.generation + 1
        child.total_expressions = 0
        child.success_count = 0
        child.failure_count = 0

        child.genes = [
            g.mutate(mutation_rate) if random.random() < mutation_rate else g.clone()
            for g in self.genes
        ]
        return child

    def crossover(self, other: "DNA") -> "DNA":
        """
        Produce offspring by combining genes from two parent DNAs.
        Genes are selected by fitness weighting.
        """
        child = DNA(cell_role=self.cell_role, generation=max(self.generation, other.generation) + 1)
        all_genes = self.genes + other.genes
        # Deduplicate by name, keep higher-fitness version
        seen: dict[str, Gene] = {}
        for g in all_genes:
            if g.name not in seen or g.fitness > seen[g.name].fitness:
                seen[g.name] = g
        child.genes = [g.clone() for g in seen.values()]
        child.genes.sort(key=lambda g: g.priority, reverse=True)
        return child

    def record_outcome(self, success: bool):
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1

    def __repr__(self):
        return (
            f"DNA(role={self.cell_role} gen={self.generation} "
            f"genes={len(self.genes)} fit={self.fitness:.2f})"
        )


# ---------------------------------------------------------------------------
# Ribosome — the runtime that reads DNA and executes codons
# ---------------------------------------------------------------------------

class Ribosome:
    """
    The Ribosome translates a DNA transcription into real effects.

    Biological analogy:
      Ribosome reads mRNA (transcribed DNA) codon-by-codon
      and assembles amino-acids into a protein.

    Here the Ribosome:
      1. Receives the transcribed codon sequence from DNA
      2. Resolves each CodonType to a registered handler function
      3. Executes handlers in order, passing context between them
      4. Returns a Protein (the aggregated result)

    Handler signature:
        async def handler(codon: Codon, context: dict) -> Any
    """

    def __init__(self):
        self._handlers: dict[CodonType, Callable] = {}

    def register_handler(self, codon_type: CodonType, handler: Callable):
        """Bind a coroutine handler to a CodonType."""
        self._handlers[codon_type] = handler
        logger.debug(f"Ribosome: registered handler for {codon_type.value}")

    async def translate(
        self,
        sequence: list[tuple[str, Codon]],
        context: dict[str, Any],
    ) -> "Protein":
        """
        Execute a transcribed codon sequence and produce a Protein.
        Context is passed through and mutated in-place by each codon.
        """
        protein = Protein()
        start_total = time.time()

        for gene_name, codon in sequence:
            handler = self._handlers.get(codon.type)
            if handler is None:
                logger.warning(f"No handler for codon type {codon.type.value} — skipping")
                codon.mark_failed(f"no_handler:{codon.type.value}")
                continue

            start = time.time()
            try:
                result = await handler(codon, context)
                codon.mark_executed(result, latency_ms=(time.time() - start) * 1000)
                protein.add_amino_acid(gene_name, codon.type, result)
                logger.debug(f"Codon {codon.type.value} → {str(result)[:60]}")

                # Allow codons to push data into shared context
                if isinstance(result, dict) and "_ctx" in result:
                    context.update(result["_ctx"])

            except Exception as e:
                codon.mark_failed(str(e))
                protein.add_error(gene_name, codon.type, str(e))
                logger.error(f"Codon {codon.type.value} failed: {e}")
                # Non-fatal: continue with next codon

        protein.latency_ms = (time.time() - start_total) * 1000
        protein.fold()  # Determine final shape/output
        return protein


# ---------------------------------------------------------------------------
# Protein — the product of gene expression
# ---------------------------------------------------------------------------

@dataclass
class AminoAcid:
    """A single unit of a Protein — one executed codon's contribution."""
    gene_name: str
    codon_type: CodonType
    value: Any


@dataclass
class Protein:
    """
    The functional output produced when a Ribosome translates DNA.

    Collects the results of all executed codons and folds them
    into a final output (analogous to protein folding).
    """
    amino_acids: list[AminoAcid] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    output: str = ""
    confidence: float = 1.0
    latency_ms: float = 0.0
    folded: bool = False

    def add_amino_acid(self, gene_name: str, codon_type: CodonType, value: Any):
        self.amino_acids.append(AminoAcid(gene_name, codon_type, value))

    def add_error(self, gene_name: str, codon_type: CodonType, error: str):
        self.errors.append({"gene": gene_name, "codon": codon_type.value, "error": error})

    def fold(self):
        """
        Combine amino-acids into the final protein output.
        THINK codons contribute text; confidence degrades with errors.
        """
        texts = [
            str(aa.value)
            for aa in self.amino_acids
            if aa.codon_type == CodonType.THINK and aa.value
        ]
        self.output = "\n".join(texts) if texts else self._summarise_all()
        error_rate = len(self.errors) / max(len(self.amino_acids) + len(self.errors), 1)
        self.confidence = max(0.0, 1.0 - error_rate)
        self.folded = True

    def _summarise_all(self) -> str:
        parts = []
        for aa in self.amino_acids:
            if aa.value is not None:
                parts.append(f"[{aa.gene_name}:{aa.codon_type.value}] {str(aa.value)[:120]}")
        return "\n".join(parts) if parts else "(no output produced)"

    @property
    def success(self) -> bool:
        return self.folded and len(self.errors) == 0

    def __repr__(self):
        return (
            f"Protein(aa={len(self.amino_acids)} errors={len(self.errors)} "
            f"conf={self.confidence:.2f} folded={self.folded})"
        )


# ---------------------------------------------------------------------------
# DNA Factory — pre-built DNA blueprints for common cell roles
# ---------------------------------------------------------------------------

class DNAFactory:
    """
    Factory that produces role-specific DNA blueprints.
    Each blueprint encodes the standard operating procedure for that role.
    """

    @staticmethod
    def reasoning_dna() -> DNA:
        dna = DNA(cell_role="reasoning")
        dna.add_gene(
            Gene(name="context_retrieval", priority=0.9, description="Pull relevant memory").
            add_codon(Codon(CodonType.RECALL, {"strategy": "semantic", "top_k": 5})).
            add_codon(Codon(CodonType.THINK,  {"prompt_key": "summarise_context"}))
        )
        dna.add_gene(
            Gene(name="core_reasoning", priority=0.8, description="Main reasoning chain").
            add_codon(Codon(CodonType.THINK,  {"prompt_key": "decompose_task", "temperature": 0.3})).
            add_codon(Codon(CodonType.THINK,  {"prompt_key": "generate_solution", "temperature": 0.5})).
            add_codon(Codon(CodonType.VALIDATE, {"check": "factual_consistency"}))
        )
        dna.add_gene(
            Gene(name="self_store", priority=0.3, description="Store reasoning trace").
            add_codon(Codon(CodonType.STORE, {"tags": ["reasoning", "trace"]}))
        )
        return dna

    @staticmethod
    def coding_dna() -> DNA:
        dna = DNA(cell_role="coding")
        dna.add_gene(
            Gene(name="requirement_parse", priority=0.9).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "parse_requirements"})).
            add_codon(Codon(CodonType.RECALL, {"strategy": "code_examples", "top_k": 3}))
        )
        dna.add_gene(
            Gene(name="code_generation", priority=0.8).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "generate_code", "temperature": 0.2})).
            add_codon(Codon(CodonType.USE_TOOL, {"tool": "python_executor", "sandbox": True})).
            add_codon(Codon(CodonType.VALIDATE, {"check": "code_runs"}))
        )
        dna.add_gene(
            Gene(name="code_refinement", priority=0.6).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "refine_code", "temperature": 0.1})).
            add_codon(Codon(CodonType.SYNTHESIZE, {"strategy": "best_of"}))
        )
        return dna

    @staticmethod
    def safety_dna() -> DNA:
        dna = DNA(cell_role="safety")
        dna.add_gene(
            Gene(name="threat_scan", priority=1.0, description="Hard constraint check").
            add_codon(Codon(CodonType.VALIDATE, {"check": "harmful_content"})).
            add_codon(Codon(CodonType.VALIDATE, {"check": "policy_compliance"}))
        )
        dna.add_gene(
            Gene(name="risk_assessment", priority=0.9).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "assess_risk", "temperature": 0.0})).
            add_codon(Codon(CodonType.EMIT_SIGNAL, {"signal": "safety_verdict"}))
        )
        return dna

    @staticmethod
    def retrieval_dna() -> DNA:
        dna = DNA(cell_role="retrieval")
        dna.add_gene(
            Gene(name="query_expansion", priority=0.9).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "expand_query"}))
        )
        dna.add_gene(
            Gene(name="multi_recall", priority=0.8).
            add_codon(Codon(CodonType.RECALL, {"strategy": "keyword", "top_k": 10})).
            add_codon(Codon(CodonType.RECALL, {"strategy": "semantic", "top_k": 10})).
            add_codon(Codon(CodonType.SYNTHESIZE, {"strategy": "rank_fusion"}))
        )
        return dna

    @staticmethod
    def coordinator_dna() -> DNA:
        dna = DNA(cell_role="coordinator")
        dna.add_gene(
            Gene(name="task_analysis", priority=1.0).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "analyse_task"})).
            add_codon(Codon(CodonType.BRANCH, {"condition": "complexity > 0.7",
                                                "true_gene": "full_decompose",
                                                "false_gene": "simple_route"}))
        )
        dna.add_gene(
            Gene(name="full_decompose", priority=0.9, active=False).
            add_codon(Codon(CodonType.THINK, {"prompt_key": "decompose_subtasks"})).
            add_codon(Codon(CodonType.EMIT_SIGNAL, {"signal": "subtask_ready"}))
        )
        dna.add_gene(
            Gene(name="simple_route", priority=0.9, active=False).
            add_codon(Codon(CodonType.EMIT_SIGNAL, {"signal": "route_to_agent"}))
        )
        dna.add_gene(
            Gene(name="aggregate_results", priority=0.5).
            add_codon(Codon(CodonType.SYNTHESIZE, {"strategy": "merge_responses"})).
            add_codon(Codon(CodonType.STORE, {"tags": ["session", "final"]}))
        )
        return dna

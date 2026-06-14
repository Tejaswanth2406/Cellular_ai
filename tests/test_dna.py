"""
Tests for the DNA / Ribosome / Protein system.
Run with: python -m pytest tests/ -v
"""
import asyncio
import pytest

from cellular_ai.core.dna import (
    Codon, CodonType, Gene, DNA, Ribosome, Protein, DNAFactory,
)
from cellular_ai.core.models import AgentRole


# ---------------------------------------------------------------------------
# Codon tests
# ---------------------------------------------------------------------------

class TestCodon:
    def test_creation(self):
        c = Codon(CodonType.THINK, {"prompt_key": "foo"})
        assert c.type == CodonType.THINK
        assert not c.executed

    def test_mark_executed(self):
        c = Codon(CodonType.THINK)
        c.mark_executed("result", latency_ms=12.0)
        assert c.executed
        assert c.result == "result"
        assert c.latency_ms == 12.0

    def test_mark_failed(self):
        c = Codon(CodonType.USE_TOOL)
        c.mark_failed("timeout")
        assert c.executed
        assert c.error == "timeout"

    def test_clone_resets_state(self):
        c = Codon(CodonType.THINK)
        c.mark_executed("done")
        clone = c.clone()
        assert not clone.executed
        assert clone.id != c.id


# ---------------------------------------------------------------------------
# Gene tests
# ---------------------------------------------------------------------------

class TestGene:
    def test_add_codons(self):
        g = Gene("test_gene")
        g.add_codon(Codon(CodonType.THINK)).add_codon(Codon(CodonType.STORE))
        assert len(g.codons) == 2

    def test_express_returns_unexecuted(self):
        g = Gene("test_gene")
        c1 = Codon(CodonType.THINK)
        c2 = Codon(CodonType.STORE)
        c1.mark_executed("done")
        g.add_codon(c1).add_codon(c2)

        expressed = g.express()
        assert len(expressed) == 1
        assert expressed[0].type == CodonType.STORE

    def test_reset_clears_execution(self):
        g = Gene("test_gene")
        c = Codon(CodonType.THINK)
        c.mark_executed("result")
        g.add_codon(c)
        g.reset()
        assert not g.codons[0].executed

    def test_mutate_produces_new_gene(self):
        g = Gene("original")
        g.add_codon(Codon(CodonType.THINK, {"temperature": 0.5}))
        mutant = g.mutate(mutation_rate=1.0)
        assert mutant.id != g.id
        assert mutant.name != g.name


# ---------------------------------------------------------------------------
# DNA tests
# ---------------------------------------------------------------------------

class TestDNA:
    def test_transcription_order(self):
        dna = DNA(cell_role="test")
        g1 = Gene("low_priority",  priority=0.3).add_codon(Codon(CodonType.STORE))
        g2 = Gene("high_priority", priority=0.9).add_codon(Codon(CodonType.THINK))
        dna.add_gene(g1).add_gene(g2)

        sequence = dna.transcribe()
        assert sequence[0][0] == "high_priority"

    def test_silenced_gene_excluded(self):
        dna = DNA(cell_role="test")
        g1 = Gene("active_gene",  priority=0.8).add_codon(Codon(CodonType.THINK))
        g2 = Gene("silent_gene",  priority=0.5, active=False).add_codon(Codon(CodonType.STORE))
        dna.add_gene(g1).add_gene(g2)

        sequence = dna.transcribe()
        gene_names = [s[0] for s in sequence]
        assert "silent_gene" not in gene_names
        assert "active_gene" in gene_names

    def test_fitness_calculation(self):
        dna = DNA(cell_role="test")
        dna.record_outcome(True)
        dna.record_outcome(True)
        dna.record_outcome(False)
        assert abs(dna.fitness - 2/3) < 0.01

    def test_mutation_increments_generation(self):
        dna = DNA(cell_role="test")
        dna.add_gene(Gene("g").add_codon(Codon(CodonType.THINK)))
        child = dna.mutate()
        assert child.generation == 1

    def test_crossover(self):
        dna_a = DNA(cell_role="test")
        dna_a.add_gene(Gene("gene_a").add_codon(Codon(CodonType.THINK)))

        dna_b = DNA(cell_role="test")
        dna_b.add_gene(Gene("gene_b").add_codon(Codon(CodonType.STORE)))

        child = dna_a.crossover(dna_b)
        gene_names = {g.name for g in child.genes}
        assert "gene_a" in gene_names
        assert "gene_b" in gene_names


# ---------------------------------------------------------------------------
# Ribosome + Protein tests
# ---------------------------------------------------------------------------

class TestRibosome:
    def _make_ribosome(self):
        r = Ribosome()

        async def think_handler(codon, ctx):
            return f"thought:{ctx.get('task','?')}"

        async def store_handler(codon, ctx):
            return "stored"

        r.register_handler(CodonType.THINK, think_handler)
        r.register_handler(CodonType.STORE, store_handler)
        return r

    def test_translate_produces_protein(self):
        async def run():
            r = self._make_ribosome()
            gene = Gene("g").add_codon(Codon(CodonType.THINK)).add_codon(Codon(CodonType.STORE))
            dna = DNA(cell_role="test")
            dna.add_gene(gene)
            sequence = dna.transcribe()
            protein = await r.translate(sequence, {"task": "hello"})
            return protein

        protein = asyncio.run(run())
        assert protein.folded
        assert "thought:hello" in protein.output
        assert len(protein.errors) == 0

    def test_unknown_codon_is_skipped(self):
        async def run():
            r = Ribosome()  # No handlers registered
            gene = Gene("g").add_codon(Codon(CodonType.THINK))
            dna = DNA(cell_role="test")
            dna.add_gene(gene)
            sequence = dna.transcribe()
            protein = await r.translate(sequence, {})
            return protein

        protein = asyncio.run(run())
        assert protein.folded  # Doesn't crash


# ---------------------------------------------------------------------------
# DNA Factory tests
# ---------------------------------------------------------------------------

class TestDNAFactory:
    @pytest.mark.parametrize("factory_method,role", [
        (DNAFactory.reasoning_dna,   "reasoning"),
        (DNAFactory.coding_dna,      "coding"),
        (DNAFactory.safety_dna,      "safety"),
        (DNAFactory.retrieval_dna,   "retrieval"),
        (DNAFactory.coordinator_dna, "coordinator"),
    ])
    def test_factory_produces_valid_dna(self, factory_method, role):
        dna = factory_method()
        assert dna.cell_role == role
        assert len(dna.genes) > 0
        sequence = dna.transcribe()
        assert len(sequence) > 0

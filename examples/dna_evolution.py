"""
examples/dna_evolution.py — Demonstrates DNA mutation, crossover, and
fitness-based selection over multiple generations.

Run with:
    python examples/dna_evolution.py
"""
import asyncio
import random
from cellular_ai.core.dna import DNA, Gene, Codon, CodonType, DNAFactory, Ribosome


async def simulate_generation(dna: DNA, tasks: list[str]) -> float:
    """
    Simulate a population's performance on a set of tasks.
    Returns a synthetic fitness score (0–1).
    """
    ribosome = Ribosome()
    successes = 0

    async def think(codon, ctx):
        # Simulate: higher temperature = more creative but less reliable
        temp = codon.params.get("temperature", 0.5)
        reliability = 1.0 - (temp * 0.3)
        return "thought" if random.random() < reliability else None

    async def validate(codon, ctx):
        return random.random() > 0.2

    async def store(codon, ctx):
        return "stored"

    async def recall(codon, ctx):
        return ["memory_item"]

    ribosome.register_handler(CodonType.THINK,    think)
    ribosome.register_handler(CodonType.VALIDATE, validate)
    ribosome.register_handler(CodonType.STORE,    store)
    ribosome.register_handler(CodonType.RECALL,   recall)

    for task in tasks:
        dna_copy = dna.mutate(mutation_rate=0.0)  # fresh copy
        sequence = dna_copy.transcribe()
        protein = await ribosome.translate(sequence, {"task": task})
        if protein.success:
            successes += 1
            dna.record_outcome(True)
        else:
            dna.record_outcome(False)

    return successes / len(tasks)


async def main():
    print("=" * 60)
    print("  DNA Evolution Simulation")
    print("=" * 60)

    TASKS = [f"task_{i}" for i in range(20)]
    GENERATIONS = 5
    POPULATION_SIZE = 4

    # Initial population from factory
    population: list[DNA] = [DNAFactory.reasoning_dna() for _ in range(POPULATION_SIZE)]

    for gen in range(GENERATIONS):
        print(f"\n── Generation {gen} ──")

        # Evaluate fitness
        scores = []
        for dna in population:
            score = await simulate_generation(dna, TASKS)
            scores.append((score, dna))
            print(f"  DNA {dna.id}  gen={dna.generation}  score={score:.2f}  fit={dna.fitness:.2f}")

        # Selection: keep top half
        scores.sort(key=lambda x: x[0], reverse=True)
        survivors = [dna for _, dna in scores[:POPULATION_SIZE // 2]]

        # Reproduction: fill population via mutation + crossover
        next_gen: list[DNA] = list(survivors)
        while len(next_gen) < POPULATION_SIZE:
            if len(survivors) >= 2 and random.random() > 0.5:
                parent_a, parent_b = random.sample(survivors, 2)
                child = parent_a.crossover(parent_b)
            else:
                parent = random.choice(survivors)
                child = parent.mutate(mutation_rate=0.15)
            next_gen.append(child)

        population = next_gen

    print(f"\n── Final Population ──")
    for dna in population:
        print(f"  DNA {dna.id}  gen={dna.generation}  fitness={dna.fitness:.2f}")
    print("\nEvolution complete.")


if __name__ == "__main__":
    asyncio.run(main())

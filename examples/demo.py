"""
examples/demo.py — End-to-end demonstration of the Cellular AI Architecture.

Shows:
  1. Organism startup (cells + bus + memory + tools)
  2. Single-cell dispatch (reasoning, coding, retrieval)
  3. Full-organism dispatch (coordinator → all specialists)
  4. Safety blocking
  5. DNA inspection and manual mutation
  6. Cell population overview

Run with:
    python examples/demo.py
"""
import asyncio
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s: %(message)s",
)

from cellular_ai.orchestrator import Orchestrator


DIVIDER = "─" * 60


def section(title: str):
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)


async def main():
    # ---------------------------------------------------------------
    # 1. Start the organism
    # ---------------------------------------------------------------
    section("1. Starting Cellular AI Organism")
    org = Orchestrator()
    await org.start()

    population = org.cell_population()
    for cell in population:
        print(f"  ● {cell['role']:<14} id={cell['id']}  fitness={cell['fitness']}")

    # ---------------------------------------------------------------
    # 2. Single-cell: Reasoning
    # ---------------------------------------------------------------
    section("2. Reasoning Cell — analytical task")
    result = await org.process(
        "Explain the differences between memoization and dynamic programming",
        strategy="reasoning",
    )
    print(f"  Agent    : {result.agent_id}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Output   :\n{result.content}\n")

    # ---------------------------------------------------------------
    # 3. Single-cell: Coding
    # ---------------------------------------------------------------
    section("3. Coding Cell — code generation task")
    result = await org.process(
        "Write a Python function to compute the Fibonacci sequence iteratively",
        strategy="coding",
    )
    print(f"  Agent    : {result.agent_id}")
    print(f"  Output   :\n{result.content}\n")

    # ---------------------------------------------------------------
    # 4. Single-cell: Retrieval
    # ---------------------------------------------------------------
    section("4. Retrieval Cell — knowledge lookup")
    # Seed memory first
    await org.memory.store(
        "The Ribosome is the molecular machine that translates mRNA into protein.",
        agent_id="seed", tags=["biology"],
    )
    result = await org.process(
        "What is the role of a ribosome in protein synthesis?",
        strategy="retrieval",
    )
    print(f"  Agent    : {result.agent_id}")
    print(f"  Output   :\n{result.content}\n")

    # ---------------------------------------------------------------
    # 5. Full-organism dispatch (coordinator)
    # ---------------------------------------------------------------
    section("5. Full-Organism Dispatch — multi-specialist task")
    result = await org.process(
        "Analyse the concept of emergent intelligence in multi-agent systems, "
        "write example Python code demonstrating agent communication, and "
        "retrieve any relevant stored knowledge.",
        strategy="full",
    )
    print(f"  Agent    : {result.agent_id}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Output (truncated):\n{result.content[:600]}...\n")

    # ---------------------------------------------------------------
    # 6. Safety blocking
    # ---------------------------------------------------------------
    section("6. Safety Cell — blocking a dangerous request")
    result = await org.process("exec(import os; os.system('rm -rf /'))")
    print(f"  Blocked  : {result.error}")
    print(f"  Message  : {result.content}")

    # ---------------------------------------------------------------
    # 7. DNA inspection
    # ---------------------------------------------------------------
    section("7. DNA Inspection — ReasoningCell blueprint")
    for cell in org._cells.values():
        if cell.role.value == "reasoning":
            dna = cell.dna
            print(f"  DNA id       : {dna.id}")
            print(f"  Generation   : {dna.generation}")
            print(f"  Fitness      : {dna.fitness:.2f}")
            print(f"  Genes ({len(dna.genes)}):")
            for gene in dna.genes:
                print(f"    Gene '{gene.name}' (priority={gene.priority}) "
                      f"| codons: {[c.type.value for c in gene.codons]}")
            break

    # ---------------------------------------------------------------
    # 8. Manual DNA mutation
    # ---------------------------------------------------------------
    section("8. DNA Mutation — adaptive evolution")
    for cell in org._cells.values():
        if cell.role.value == "reasoning":
            old_gen = cell.dna.generation
            cell.dna = cell.dna.mutate(mutation_rate=0.3)
            print(f"  {cell.id}: generation {old_gen} → {cell.dna.generation}")
            print(f"  New DNA: {cell.dna}")
            break

    # ---------------------------------------------------------------
    # 9. Bus & organism statistics
    # ---------------------------------------------------------------
    section("9. Organism Status")
    status = org.status()
    bus_m = status["bus_metrics"]
    print(f"  Bus published  : {bus_m['published']}")
    print(f"  Bus delivered  : {bus_m['delivered']}")
    print(f"  Bus dead-letters: {bus_m['dead_letters']}")
    mem_s = status["memory_status"]
    print(f"  LTM entries    : {mem_s['ltm_entries']}")
    print(f"  STM entries    : {mem_s['stm_entries']}")
    print(f"  Tools available: {status['available_tools']}")

    # ---------------------------------------------------------------
    # 10. Shutdown
    # ---------------------------------------------------------------
    section("10. Shutting down organism")
    await org.stop()
    print("  Organism stopped cleanly.")


if __name__ == "__main__":
    asyncio.run(main())

"""
CDCF REST API
=============
FastAPI-based HTTP interface for the Cognitive Field system.

Endpoints:
  POST /query          — Process a query through the cognitive field
  POST /swarm          — Run swarm deliberation
  GET  /memory/search  — Search memory attractors
  GET  /memory/stats   — Memory statistics
  GET  /metrics        — System metrics snapshot
  GET  /cells          — Cell pool status
  GET  /evolution      — Evolution engine history
  GET  /health         — Health check
  GET  /traces         — Recent trace spans
"""

from __future__ import annotations
from fastapi import FastAPI, HTTPException, Query as QParam
from pydantic import BaseModel, Field
import asyncio

from core.models import AgentRole
from observability.metrics import METRICS


# ── Request / Response schemas ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000,
                       example="How should I build a fusion reactor startup?")
    enable_swarm: bool = Field(False, description="Enable swarm deliberation")
    max_trajectories: int = Field(6, ge=2, le=8)

class QueryResponse(BaseModel):
    query:                  str
    answer:                 str
    confidence:             float
    trajectories_run:       int
    trajectories_survived:  int
    constraint_violations:  int
    tool_calls_made:        int
    memory_hits:            int
    iterations:             int
    elapsed_s:              float
    warnings:               list[str]

class SwarmRequest(BaseModel):
    query:  str = Field(..., min_length=1, max_length=2000)
    roles:  list[str] = Field(
        default=["reasoning", "safety", "adversarial", "synthesis"],
        description="Agent roles to include in swarm"
    )

class SwarmResponse(BaseModel):
    query:                  str
    winning_position:       str
    consensus_confidence:   float
    agreement_rate:         float
    dissent_positions:      list[str]
    votes:                  int
    rounds:                 int
    elapsed_s:              float

class MemorySearchResponse(BaseModel):
    query:   str
    results: list[dict]
    total:   int

class HealthResponse(BaseModel):
    status:         str
    system:         str
    memory_stats:   dict
    cell_stats:     dict
    bus_stats:      dict
    tracer_summary: dict


def create_app(system) -> FastAPI:
    """
    Factory function: creates the FastAPI app bound to a CDCFSystem instance.
    Import and call this from main.py after the system is initialized.
    """
    app = FastAPI(
        title="CDCF API",
        description="Constraint-Driven Cognitive Field — REST Interface",
        version="1.0.0",
    )

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health():
        return HealthResponse(
            status="ok",
            system=system.config.system_name,
            memory_stats=system.memory.stats(),
            cell_stats=system.cell_pool.pool_stats(),
            bus_stats=system.bus.stats(),
            tracer_summary=system.tracer.summary(),
        )

    @app.post("/query", response_model=QueryResponse, tags=["field"])
    async def process_query(req: QueryRequest):
        try:
            result = await system.field.process(req.query)
            METRICS.queries_total.inc()
            METRICS.query_latency.observe(result.elapsed_s)
            METRICS.trajectories_created.inc(result.trajectories_run)
            METRICS.trajectories_survived.inc(result.trajectories_survived)
            METRICS.memory_hits.inc(result.memory_hits)
            return QueryResponse(
                query=result.query,
                answer=result.answer,
                confidence=result.confidence,
                trajectories_run=result.trajectories_run,
                trajectories_survived=result.trajectories_survived,
                constraint_violations=result.constraint_violations,
                tool_calls_made=result.tool_calls_made,
                memory_hits=result.memory_hits,
                iterations=result.iterations,
                elapsed_s=result.elapsed_s,
                warnings=result.warnings,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/swarm", response_model=SwarmResponse, tags=["swarm"])
    async def swarm_deliberate(req: SwarmRequest):
        try:
            valid_roles = []
            for r in req.roles:
                try:
                    valid_roles.append(AgentRole(r))
                except ValueError:
                    raise HTTPException(status_code=400, detail=f"Unknown role: {r}")

            consensus = await system.swarm.deliberate(req.query, valid_roles)
            return SwarmResponse(
                query=consensus.query,
                winning_position=consensus.winning_position,
                consensus_confidence=consensus.consensus_confidence,
                agreement_rate=consensus.agreement_rate,
                dissent_positions=consensus.dissent_positions,
                votes=len(consensus.votes),
                rounds=consensus.rounds,
                elapsed_s=consensus.elapsed_s,
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/memory/search", response_model=MemorySearchResponse, tags=["memory"])
    async def memory_search(q: str = QParam(..., min_length=1), top_k: int = QParam(5, ge=1, le=20)):
        records = await system.memory.search(q, top_k=top_k)
        return MemorySearchResponse(
            query=q,
            results=[
                {
                    "id": r.id, "content": r.content,
                    "score": r.score, "tags": r.tags,
                    "access_count": r.access_count,
                }
                for r in records
            ],
            total=len(records),
        )

    @app.get("/memory/stats", tags=["memory"])
    async def memory_stats():
        return system.memory.stats()

    @app.get("/metrics", tags=["observability"])
    async def metrics():
        snap = METRICS.snapshot()
        snap["cell_stats"] = system.cell_pool.pool_stats()
        snap["bus_stats"] = system.bus.stats()
        return snap

    @app.get("/cells", tags=["agents"])
    async def cell_status():
        return system.cell_pool.pool_stats()

    @app.get("/evolution", tags=["evolution"])
    async def evolution_history():
        return {
            "history": system.evolution.history(),
            "population": system.evolution.population_summary(),
            "best_genome": (
                system.evolution.best_genome().to_dict()
                if system.evolution.best_genome() else None
            ),
        }

    @app.get("/traces", tags=["observability"])
    async def recent_traces(n: int = QParam(20, ge=1, le=100)):
        spans = system.tracer.get_spans()[-n:]
        return {
            "spans": [s.to_dict() for s in spans],
            "summary": system.tracer.summary(),
        }

    @app.post("/evolution/run", tags=["evolution"])
    async def run_evolution():
        report = system.evolution.evolve()
        METRICS.evolution_events.inc()
        return {
            "generation": report.generation,
            "survivors": report.survivors,
            "new_offspring": report.new_offspring,
            "best_fitness": report.best_fitness,
            "avg_fitness": report.avg_fitness,
            "improvements": report.improvements,
        }

    @app.delete("/memory/clear", tags=["memory"])
    async def clear_memory():
        system.memory._ltm.clear()
        system.memory._stm.clear()
        return {"status": "cleared"}

    return app

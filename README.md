<img width="1634" height="962" alt="image" src="https://github.com/user-attachments/assets/11c12e02-b25f-4a80-8b2b-08046ce76b5a" />
# Constraint-Driven Cognitive Field (CDCF)

A production-grade cellular AI architecture where intelligence emerges from **field dynamics** — not fixed agents, not rigid orchestration, not a single model.

---

## Core Idea

Instead of:
```
User → LLM → Tools → Response
```

CDCF runs:
```
User Query
    ↓
Cognitive Field (N parallel trajectories)
    ↓
Constraint Engine (continuous validation)
    ↓
Selection Pressure (beam collapse)
    ↓
Attractor Memory (pulls field toward stable past solutions)
    ↓
Verified Consensus Answer
```

Multiple cognitive trajectories compete under constraint pressure. The strongest survives and becomes the answer. Intelligence is a **property of the field**, not of any individual cell.

---

## Architecture

```
                    API Gateway (FastAPI)
                           ↓
                    CDCFSystem (bootstrap)
                           ↓
        ┌──────────────────┼──────────────────┐
        ↓                  ↓                  ↓
  CognitiveField     AttractorMemory      ToolRegistry
  (field engine)     (pull dynamics)      (sandboxed)
        ↓                  ↓                  ↓
  PathSelector       EpisodicStore        SandboxManager
        ↓                  ↓                  ↓
  ConstraintEngine   CellPool             EventBus
        ↓                  ↓                  ↓
  PolicyDSL          SwarmIntelligence    EvolutionEngine
        ↓                  ↓                  ↓
     Tracer            DebateEngine         Metrics
```

---

## Modules

| Module | Purpose |
|---|---|
| `field/cognitive_field.py` | Core field engine: seed → evolve → collapse → stabilize |
| `field/path_selector.py` | Multi-path beam selection with composite scoring |
| `field/reality_simulator.py` | Parallel reality branches (pocket universe pattern) |
| `constraints/engine.py` | Hard + soft constraint evaluation |
| `constraints/policy_dsl.py` | Declarative policy rules (OPA-inspired) |
| `memory/attractor_memory.py` | Gravitational memory: pull not retrieval |
| `memory/episodic_store.py` | Full trajectory history and replay |
| `tools/registry.py` | Sandboxed tool executor |
| `tools/sandbox.py` | Resource-limited execution environments |
| `agents/cell_pool.py` | Cell lifecycle: energy, fitness, evolution |
| `agents/swarm.py` | Multi-agent swarm deliberation |
| `agents/debate.py` | Adversarial proposition/opposition debate |
| `evolution/engine.py` | Genome-based cell evolution |
| `messaging/event_bus.py` | Async publish/subscribe signal bus |
| `observability/tracer.py` | Distributed span tracing |
| `observability/metrics.py` | Prometheus-style counters/gauges/histograms |
| `api/routes.py` | FastAPI REST interface |
| `core/system.py` | System bootstrap (wires all components) |

---

## Quick Start

### Install
```bash
pip install -r requirements.txt
```

### Interactive CLI
```bash
python main.py
```

### Demo mode (4 preset queries)
```bash
python main.py --demo
```

### Swarm deliberation
```bash
python main.py --swarm "How should I build a fusion reactor startup?"
```

### Evolution cycle
```bash
python main.py --evolve
```

### REST API server
```bash
python main.py --api
# Docs: http://localhost:8000/docs
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | Process query through cognitive field |
| `POST` | `/swarm` | Run swarm deliberation |
| `GET` | `/memory/search` | Search memory attractors |
| `GET` | `/memory/stats` | Memory statistics |
| `GET` | `/metrics` | System metrics snapshot |
| `GET` | `/cells` | Cell pool status |
| `GET` | `/evolution` | Evolution history & population |
| `POST` | `/evolution/run` | Trigger evolution cycle |
| `GET` | `/traces` | Recent trace spans |
| `GET` | `/health` | Health check |

---

## Run Tests

```bash
# All tests
python -m pytest tests/ -v

# Core models, config, constraints, memory, tools
python -m pytest tests/test_core.py -v

# Agents, evolution, swarm, messaging, observability
python -m pytest tests/test_agents.py -v

# Field engine, path selector, reality simulator
python -m pytest tests/test_field.py -v

# Full pipeline integration
python -m pytest tests/test_integration.py -v
```

---

## Deploy

### Docker
```bash
docker build -f deployment/Dockerfile -t cdcf:latest .
docker run -p 8000:8000 cdcf:latest
```

### Docker Compose (with NATS)
```bash
docker-compose -f deployment/docker-compose.yml up
```

### Kubernetes
```bash
kubectl apply -f deployment/k8s.yaml
```

---

## Key Concepts

### Cognitive Field
Not agents calling agents. A field of parallel reasoning trajectories that evolve, compete, and collapse under selection pressure. The dominant trajectory becomes the answer.

### Attractor Memory
Memory is not storage — it is **pull**. Well-verified memories have mass and attract the current field toward stable past solutions. Weak memories decay.

### Constraint Engine
Constraints are evaluated **continuously**, not just at the end. Hard rules reject; soft rules penalise and rewrite. Every action passes through the constraint layer.

### Cell Pool
Each cell has energy, fitness, and a role. Cells with low fitness are replaced by the evolution engine. The pool self-organises toward the best role distribution.

### Swarm Intelligence
Instead of single routing: broadcast → N agents vote → competition → best response wins. Used for high-stakes decisions.

### Debate Engine
Adversarial proposition/opposition debate with judge verdict. Used for red-team / blue-team analysis and decision validation.

### Evolution Engine
Genome-based evolution of cell reasoning strategies. Successful genomes reproduce (with mutation); failed ones disappear. The system self-improves.

### Policy DSL
Constraints are declarative rules, not scattered code. Auditable, version-controllable, hot-reloadable.

---

## Production Stack

| Layer | Technology |
|---|---|
| API | FastAPI + uvicorn |
| Field Engine | asyncio, custom |
| Message Bus | In-process EventBus → NATS (prod) |
| Memory | JSON (dev) → Qdrant / Weaviate (prod) |
| Tool Sandbox | In-process → Docker / Firecracker (prod) |
| Orchestration | Kubernetes |
| Observability | Custom tracer → OpenTelemetry (prod) |
| Metrics | Custom → Prometheus + Grafana (prod) |

---

## Project Structure

```
cdcf/
├── main.py
├── setup.py
├── requirements.txt
├── .env.example
├── README.md
├── core/
│   ├── models.py          # All shared data models
│   ├── config.py          # System configuration
│   └── system.py          # Bootstrap / dependency wiring
├── field/
│   ├── cognitive_field.py  # Field engine (core processor)
│   ├── path_selector.py    # Multi-path beam selection
│   └── reality_simulator.py # Parallel reality branches
├── constraints/
│   ├── engine.py           # Hard + soft constraint evaluation
│   └── policy_dsl.py       # Declarative policy rules
├── memory/
│   ├── attractor_memory.py # Pull-based gravitational memory
│   └── episodic_store.py   # Trajectory history and replay
├── tools/
│   ├── registry.py         # Sandboxed tool executor
│   └── sandbox.py          # Resource-limited execution
├── agents/
│   ├── cell_pool.py        # Cell lifecycle management
│   ├── swarm.py            # Swarm deliberation
│   └── debate.py           # Adversarial debate engine
├── evolution/
│   └── engine.py           # Genome-based evolution
├── messaging/
│   └── event_bus.py        # Async publish/subscribe bus
├── observability/
│   ├── tracer.py           # Distributed span tracing
│   └── metrics.py          # Prometheus-style metrics
├── api/
│   └── routes.py           # FastAPI REST interface
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── k8s.yaml
└── tests/
    ├── test_core.py
    ├── test_agents.py
    ├── test_field.py
    └── test_integration.py
```

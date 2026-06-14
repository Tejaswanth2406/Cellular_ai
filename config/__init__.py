"""
Configuration for the Cellular AI framework.
Override via environment variables or by passing a Config object.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class MemoryConfig:
    stm_capacity: int = int(os.getenv("CAI_STM_CAPACITY", "256"))
    ltm_backend: str = os.getenv("CAI_LTM_BACKEND", "in_memory")   # "qdrant" in production
    qdrant_url: str = os.getenv("CAI_QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("CAI_QDRANT_COLLECTION", "cellular_ai_memory")


@dataclass
class BusConfig:
    backend: str = os.getenv("CAI_BUS_BACKEND", "asyncio")   # "nats" | "kafka" | "redis"
    nats_url: str = os.getenv("CAI_NATS_URL", "nats://localhost:4222")
    redis_url: str = os.getenv("CAI_REDIS_URL", "redis://localhost:6379")


@dataclass
class DNAConfig:
    mutation_rate: float = float(os.getenv("CAI_MUTATION_RATE", "0.1"))
    fitness_threshold: float = float(os.getenv("CAI_FITNESS_THRESHOLD", "0.6"))
    max_generations: int = int(os.getenv("CAI_MAX_GENERATIONS", "100"))


@dataclass
class OrchestratorConfig:
    health_check_interval_s: float = float(os.getenv("CAI_HEALTH_INTERVAL", "30"))
    default_strategy: str = os.getenv("CAI_DEFAULT_STRATEGY", "auto")
    max_cells: int = int(os.getenv("CAI_MAX_CELLS", "64"))


@dataclass
class CellularAIConfig:
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    bus: BusConfig = field(default_factory=BusConfig)
    dna: DNAConfig = field(default_factory=DNAConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    log_level: str = os.getenv("CAI_LOG_LEVEL", "INFO")
    debug: bool = os.getenv("CAI_DEBUG", "false").lower() == "true"


# Default global config
DEFAULT_CONFIG = CellularAIConfig()

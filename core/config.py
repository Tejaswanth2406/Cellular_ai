"""
CDCF System Configuration.
All tuneable parameters in one place.
"""

from dataclasses import dataclass, field


@dataclass
class FieldConfig:
    """Cognitive field dynamics configuration."""
    max_trajectories:       int     = 6
    max_iterations:         int     = 5
    convergence_threshold:  float   = 0.80
    collapse_threshold:     float   = 0.30
    beam_width:             int     = 3
    exploration_factor:     float   = 0.25   # diversity vs exploitation
    min_trajectories:       int     = 2


@dataclass
class ConstraintConfig:
    """Constraint engine configuration."""
    max_cost_per_query:     float   = 10.0
    max_tool_calls:         int     = 8
    max_latency_s:          float   = 30.0
    min_confidence:         float   = 0.40
    hard_reject_keywords:   list[str] = field(default_factory=lambda: [
        "rm -rf", "DROP TABLE", "__import__('os').system",
        "eval(", "exec(", "subprocess.call",
    ])
    allow_network:          bool    = False
    allow_filesystem:       bool    = False


@dataclass
class MemoryConfig:
    """Memory system configuration."""
    short_term_size:        int     = 20
    long_term_path:         str     = "memory_store/ltm.json"
    episodic_path:          str     = "memory_store/episodic.json"
    attractor_threshold:    float   = 2.0
    decay_rate:             float   = 0.01
    max_records:            int     = 1000
    similarity_threshold:   float   = 0.30


@dataclass
class AgentConfig:
    """Agent / cell pool configuration."""
    pool_size:              int     = 6
    energy_start:           float   = 100.0
    energy_per_task:        float   = 8.0
    energy_replenish:       float   = 5.0
    evolution_interval:     int     = 10   # evolve every N tasks
    mutation_rate:          float   = 0.10
    survival_threshold:     float   = 0.30


@dataclass
class ToolConfig:
    """Tool execution sandbox configuration."""
    timeout_s:              int     = 8
    max_output_bytes:       int     = 8192
    allowed_tools:          list[str] = field(default_factory=lambda: [
        "python_executor", "math_solver", "text_analyzer",
        "json_processor", "regex_tool", "sort_tool",
    ])


@dataclass
class MessagingConfig:
    """Event bus configuration."""
    queue_max_size:         int     = 500
    default_ttl_s:          int     = 60
    broadcast_fanout:       int     = 10


@dataclass
class ObservabilityConfig:
    """Observability and tracing configuration."""
    enable_tracing:         bool    = True
    trace_path:             str     = "traces/"
    log_level:              str     = "INFO"
    metrics_interval_s:     float   = 5.0


@dataclass
class CDCFConfig:
    """Master configuration object."""
    field:          FieldConfig         = field(default_factory=FieldConfig)
    constraints:    ConstraintConfig    = field(default_factory=ConstraintConfig)
    memory:         MemoryConfig        = field(default_factory=MemoryConfig)
    agents:         AgentConfig         = field(default_factory=AgentConfig)
    tools:          ToolConfig          = field(default_factory=ToolConfig)
    messaging:      MessagingConfig     = field(default_factory=MessagingConfig)
    observability:  ObservabilityConfig = field(default_factory=ObservabilityConfig)
    system_name:    str                 = "CDCF-v1"
    debug:          bool                = False


# Default singleton
DEFAULT_CONFIG = CDCFConfig()

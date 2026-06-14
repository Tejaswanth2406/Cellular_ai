"""
Core data models shared across the entire CDCF system.
"""

from __future__ import annotations
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Enumerations ──────────────────────────────────────────────────────────────

class TrajectoryStatus(Enum):
    ACTIVE      = "active"
    COLLAPSED   = "collapsed"
    STABILIZED  = "stabilized"
    REJECTED    = "rejected"

class ConstraintResult(Enum):
    ACCEPT  = "accept"
    REJECT  = "reject"
    REWRITE = "rewrite"

class MessageType(Enum):
    TASK        = "task"
    TOOL_CALL   = "tool_call"
    TOOL_RESULT = "tool_result"
    MEMORY_GET  = "memory_get"
    MEMORY_PUT  = "memory_put"
    SIGNAL      = "signal"
    ERROR       = "error"
    HEARTBEAT   = "heartbeat"
    BROADCAST   = "broadcast"

class AgentRole(Enum):
    REASONING   = "reasoning"
    CODING      = "coding"
    RETRIEVAL   = "retrieval"
    SAFETY      = "safety"
    ADVERSARIAL = "adversarial"
    SYNTHESIS   = "synthesis"
    EVOLUTION   = "evolution"

class ToolStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"
    SANDBOX_VIOLATION = "sandbox_violation"


# ── Messages ──────────────────────────────────────────────────────────────────

@dataclass
class Message:
    """Inter-agent / inter-cell message on the event bus."""
    sender:    str
    receiver:  str          # agent id OR "broadcast"
    type:      MessageType
    payload:   dict[str, Any]
    id:        str          = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float        = field(default_factory=time.time)
    priority:  float        = 1.0
    ttl:       int          = 60      # seconds

    def is_expired(self) -> bool:
        return (time.time() - self.timestamp) > self.ttl

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sender": self.sender,
            "receiver": self.receiver,
            "type": self.type.value,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "priority": self.priority,
        }


# ── Cognitive trajectory ──────────────────────────────────────────────────────

@dataclass
class CognitiveTrajectory:
    """
    One reasoning path through the cognitive field.
    Multiple trajectories compete; the strongest survives.
    """
    id:             str             = field(default_factory=lambda: str(uuid.uuid4())[:8])
    query:          str             = ""
    steps:          list[str]       = field(default_factory=list)
    tool_calls:     list[dict]      = field(default_factory=list)
    score:          float           = 0.0
    confidence:     float           = 0.5
    cost:           float           = 0.0
    status:         TrajectoryStatus = TrajectoryStatus.ACTIVE
    agent_role:     AgentRole       = AgentRole.REASONING
    memory_pulls:   list[str]       = field(default_factory=list)
    created_at:     float           = field(default_factory=time.time)
    stabilized_at:  float | None    = None

    def add_step(self, step: str):
        self.steps.append(step)

    def stabilize(self, score: float):
        self.score = score
        self.status = TrajectoryStatus.STABILIZED
        self.stabilized_at = time.time()

    def collapse(self):
        self.status = TrajectoryStatus.COLLAPSED

    @property
    def age(self) -> float:
        return time.time() - self.created_at

    @property
    def is_active(self) -> bool:
        return self.status == TrajectoryStatus.ACTIVE


# ── Field state ───────────────────────────────────────────────────────────────

@dataclass
class FieldState:
    """Snapshot of the cognitive field at one moment."""
    query:          str
    active_trajectories: list[CognitiveTrajectory] = field(default_factory=list)
    memory_context: list[str]                       = field(default_factory=list)
    constraint_log: list[str]                       = field(default_factory=list)
    iteration:      int                             = 0
    converged:      bool                            = False
    best_trajectory: CognitiveTrajectory | None     = None

    def add_trajectory(self, t: CognitiveTrajectory):
        self.active_trajectories.append(t)

    def best_score(self) -> float:
        active = [t for t in self.active_trajectories if t.status == TrajectoryStatus.STABILIZED]
        return max((t.score for t in active), default=0.0)


# ── Tool call / result ────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    tool_name:  str
    arguments:  dict[str, Any]
    caller_id:  str
    call_id:    str  = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timeout_s:  int  = 10

@dataclass
class ToolResult:
    call_id:    str
    tool_name:  str
    status:     ToolStatus
    output:     Any
    stderr:     str         = ""
    elapsed_ms: float       = 0.0

    @property
    def success(self) -> bool:
        return self.status == ToolStatus.SUCCESS


# ── Memory record ─────────────────────────────────────────────────────────────

@dataclass
class MemoryRecord:
    id:          str
    content:     str
    embedding:   list[float]    = field(default_factory=list)
    tags:        list[str]      = field(default_factory=list)
    score:       float          = 1.0   # attractor strength
    access_count: int           = 0
    created_at:  float          = field(default_factory=time.time)

    def strengthen(self, delta: float = 0.1):
        self.score = min(self.score + delta, 10.0)
        self.access_count += 1

    def weaken(self, delta: float = 0.05):
        self.score = max(self.score - delta, 0.0)


# ── Cell / Agent descriptor ───────────────────────────────────────────────────

@dataclass
class CellDescriptor:
    id:         str
    role:       AgentRole
    status:     str             = "idle"    # idle | busy | failed
    energy:     float           = 100.0
    task_count: int             = 0
    error_count: int            = 0
    fitness:    float           = 1.0

    def consume(self, cost: float):
        self.energy = max(self.energy - cost, 0.0)

    def replenish(self, amount: float = 5.0):
        self.energy = min(self.energy + amount, 100.0)

    @property
    def is_viable(self) -> bool:
        return self.energy > 5.0 and self.status != "failed"


# ── CDCF system result ────────────────────────────────────────────────────────

@dataclass
class CDCFResult:
    query:              str
    answer:             str
    confidence:         float
    trajectories_run:   int
    trajectories_survived: int
    constraint_violations: int
    tool_calls_made:    int
    memory_hits:        int
    iterations:         int
    elapsed_s:          float
    winning_trajectory: CognitiveTrajectory | None = None
    warnings:           list[str] = field(default_factory=list)

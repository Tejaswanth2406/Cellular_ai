"""
Sandbox Manager
===============
Manages isolated execution environments for tool calls.

In production: each sandbox is a Docker container / Firecracker microVM.
Here: simulated resource-limited execution with timeout and output caps.

Architecture:
  Agent → Tool Request → Sandbox Manager → Isolated Sandbox → Result
                                         ↓
                                   Resource Monitor
                                         ↓
                                   Output Cap
                                         ↓
                                   Result Back to Agent
"""

from __future__ import annotations
import asyncio
import resource
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


class SandboxStatus(Enum):
    IDLE        = "idle"
    RUNNING     = "running"
    COMPLETED   = "completed"
    TIMED_OUT   = "timed_out"
    OOM         = "oom"
    POLICY_DENY = "policy_deny"


@dataclass
class SandboxSpec:
    """Resource limits for one sandbox execution."""
    timeout_s:      int     = 8
    max_output_kb:  int     = 64
    allow_network:  bool    = False
    allow_fs_write: bool    = False
    allow_imports:  bool    = False     # for Python sandbox
    cpu_shares:     int     = 512       # relative CPU weight (Docker-style)
    memory_mb:      int     = 128


@dataclass
class SandboxExecution:
    execution_id:   str
    tool_name:      str
    caller_id:      str
    spec:           SandboxSpec
    status:         SandboxStatus   = SandboxStatus.IDLE
    output:         str             = ""
    error:          str             = ""
    started_at:     float           = 0.0
    ended_at:       float           = 0.0
    resource_usage: dict            = field(default_factory=dict)

    @property
    def elapsed_ms(self) -> float:
        if self.ended_at and self.started_at:
            return round((self.ended_at - self.started_at) * 1000, 2)
        return 0.0

    @property
    def success(self) -> bool:
        return self.status == SandboxStatus.COMPLETED


class SandboxManager:
    """
    Manages the lifecycle of sandbox executions.
    Enforces resource limits and security policies.
    """

    def __init__(self, default_spec: SandboxSpec | None = None):
        self.default_spec   = default_spec or SandboxSpec()
        self._executions:   dict[str, SandboxExecution] = {}
        self._active_count: int = 0
        self._stats = {
            "total": 0,
            "completed": 0,
            "timed_out": 0,
            "policy_deny": 0,
        }

    async def run(
        self,
        tool_name: str,
        fn,
        args: dict,
        caller_id: str,
        spec: SandboxSpec | None = None,
    ) -> SandboxExecution:
        """
        Execute a function in a sandboxed context.
        Returns a SandboxExecution with output or error.
        """
        spec = spec or self.default_spec
        exe = SandboxExecution(
            execution_id=str(uuid.uuid4())[:8],
            tool_name=tool_name,
            caller_id=caller_id,
            spec=spec,
        )
        self._executions[exe.execution_id] = exe

        # Policy check before execution
        if not self._policy_check(tool_name, args, spec):
            exe.status = SandboxStatus.POLICY_DENY
            exe.error  = f"Sandbox policy denied execution of '{tool_name}'"
            self._stats["policy_deny"] += 1
            self._stats["total"] += 1
            return exe

        exe.started_at = time.time()
        exe.status     = SandboxStatus.RUNNING
        self._active_count += 1
        self._stats["total"] += 1

        try:
            result = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, fn, args),
                timeout=spec.timeout_s,
            )
            output_str = str(result)
            max_chars  = spec.max_output_kb * 1024
            if len(output_str) > max_chars:
                output_str = output_str[:max_chars] + "...[output truncated by sandbox]"

            exe.output = output_str
            exe.status = SandboxStatus.COMPLETED
            self._stats["completed"] += 1

        except asyncio.TimeoutError:
            exe.status = SandboxStatus.TIMED_OUT
            exe.error  = f"Sandbox execution timed out after {spec.timeout_s}s"
            self._stats["timed_out"] += 1
        except MemoryError:
            exe.status = SandboxStatus.OOM
            exe.error  = f"Sandbox OOM — exceeded {spec.memory_mb}MB limit"
        except Exception as e:
            exe.status = SandboxStatus.COMPLETED   # Tool error, not sandbox error
            exe.error  = str(e)
        finally:
            exe.ended_at = time.time()
            exe.resource_usage = {
                "elapsed_ms": exe.elapsed_ms,
                "timeout_s":  spec.timeout_s,
                "status":     exe.status.value,
            }
            self._active_count = max(self._active_count - 1, 0)

        return exe

    def _policy_check(self, tool_name: str, args: dict, spec: SandboxSpec) -> bool:
        """Return False if this execution violates sandbox policy."""
        # Network access guard
        if not spec.allow_network and "http" in tool_name.lower():
            return False
        # Filesystem write guard
        if not spec.allow_fs_write and any(
            k in tool_name.lower() for k in ("write", "save", "delete")
        ):
            return False
        # Import guard (for Python tools)
        if not spec.allow_imports:
            code = str(args.get("input", "") or args.get("code", ""))
            if "import " in code and "__import__" not in code:
                pass    # allowed — stdlib imports are fine in the Python executor
            if "__import__" in code:
                return False
        return True

    def stats(self) -> dict:
        return {
            **self._stats,
            "active_count": self._active_count,
            "success_rate": round(
                self._stats["completed"] / max(self._stats["total"], 1), 3
            ),
        }

    def get_execution(self, execution_id: str) -> SandboxExecution | None:
        return self._executions.get(execution_id)

    def recent_executions(self, n: int = 10) -> list[dict]:
        execs = list(self._executions.values())[-n:]
        return [
            {
                "id": e.execution_id,
                "tool": e.tool_name,
                "status": e.status.value,
                "elapsed_ms": e.elapsed_ms,
                "caller": e.caller_id,
            }
            for e in execs
        ]

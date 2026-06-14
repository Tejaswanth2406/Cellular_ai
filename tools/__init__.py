"""
Tool Layer: Sandboxed execution of external capabilities.

Tools are not "called" by cells — they are activated as
field perturbations through the USE_TOOL codon.

Each tool is:
  - registered with a name and schema
  - executed in isolation (simulated sandbox here)
  - guarded by resource limits
  - audited via the event bus

In production: back each tool with Docker/Firecracker microVM.
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, Optional

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    latency_ms: float = 0.0
    sandboxed: bool = True

    def to_dict(self) -> dict:
        return {
            "tool": self.tool_name,
            "success": self.success,
            "output": str(self.output)[:500] if self.output else None,
            "error": self.error,
            "latency_ms": round(self.latency_ms, 2),
        }


ToolHandler = Callable[[dict], Awaitable[Any]]


@dataclass
class ToolSpec:
    name: str
    description: str
    handler: ToolHandler
    requires_sandbox: bool = True
    cpu_limit_ms: int = 5000    # Max execution time
    memory_limit_mb: int = 128


class SandboxViolation(Exception):
    pass


class ToolRegistry:
    """
    Central registry for all tools available to cells.

    Usage:
        registry = ToolRegistry()
        registry.register(ToolSpec("my_tool", "...", my_handler))
        result = await registry.execute("my_tool", {"param": "value"})
    """

    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}
        self._audit_log: list[dict] = []
        self._register_builtins()

    def register(self, spec: ToolSpec):
        self._tools[spec.name] = spec
        logger.info(f"ToolRegistry: registered '{spec.name}'")

    def unregister(self, name: str):
        self._tools.pop(name, None)

    async def execute(
        self,
        tool_name: str,
        payload: dict,
        sandboxed: bool = True,
        timeout_s: float = 10.0,
    ) -> ToolResult:
        spec = self._tools.get(tool_name)
        if not spec:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}",
            )

        start = time.time()
        try:
            result = await asyncio.wait_for(
                spec.handler(payload),
                timeout=timeout_s,
            )
            latency = (time.time() - start) * 1000
            tool_result = ToolResult(
                tool_name=tool_name,
                success=True,
                output=result,
                latency_ms=latency,
                sandboxed=sandboxed,
            )
        except asyncio.TimeoutError:
            tool_result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Timeout after {timeout_s}s",
                latency_ms=(time.time() - start) * 1000,
            )
        except SandboxViolation as e:
            tool_result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Sandbox violation: {e}",
                latency_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            tool_result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=str(e),
                latency_ms=(time.time() - start) * 1000,
            )

        self._audit_log.append({
            "tool": tool_name,
            "success": tool_result.success,
            "latency_ms": tool_result.latency_ms,
            "timestamp": start,
        })
        return tool_result

    @property
    def available_tools(self) -> list[str]:
        return list(self._tools.keys())

    @property
    def audit_log(self) -> list[dict]:
        return list(self._audit_log)

    # ------------------------------------------------------------------
    # Built-in tools
    # ------------------------------------------------------------------

    def _register_builtins(self):
        self.register(ToolSpec(
            name="python_executor",
            description="Execute Python code in a sandboxed environment",
            handler=self._python_executor,
            requires_sandbox=True,
        ))
        self.register(ToolSpec(
            name="text_search",
            description="Search text for keywords and return matches",
            handler=self._text_search,
            requires_sandbox=False,
        ))
        self.register(ToolSpec(
            name="calculator",
            description="Evaluate a mathematical expression",
            handler=self._calculator,
            requires_sandbox=True,
        ))
        self.register(ToolSpec(
            name="noop",
            description="No-operation tool for testing",
            handler=self._noop,
            requires_sandbox=False,
        ))

    @staticmethod
    async def _python_executor(payload: dict) -> dict:
        """
        Execute Python code with restricted builtins.
        Production: run in Firecracker / gVisor microVM.
        """
        code = payload.get("code", "")

        # Block dangerous patterns
        BLOCKED = ["import os", "import sys", "open(", "__import__",
                   "subprocess", "eval(", "exec(", "shutil"]
        for pattern in BLOCKED:
            if pattern in code:
                raise SandboxViolation(f"Blocked: '{pattern}'")

        stdout_capture = io.StringIO()
        local_ns: dict = {}
        safe_builtins = {
            "print": print, "len": len, "range": range,
            "str": str, "int": int, "float": float,
            "list": list, "dict": dict, "set": set,
            "sum": sum, "min": min, "max": max, "abs": abs,
            "round": round, "sorted": sorted, "enumerate": enumerate,
            "zip": zip, "map": map, "filter": filter,
        }

        try:
            with redirect_stdout(stdout_capture):
                exec(code, {"__builtins__": safe_builtins}, local_ns)  # noqa: S102
            return {
                "stdout": stdout_capture.getvalue(),
                "locals": {k: str(v) for k, v in local_ns.items() if not k.startswith("_")},
                "status": "ok",
            }
        except Exception:
            return {"stdout": "", "error": traceback.format_exc(), "status": "error"}

    @staticmethod
    async def _text_search(payload: dict) -> dict:
        text = payload.get("text", "")
        query = payload.get("query", "")
        lines = [line for line in text.split("\n") if query.lower() in line.lower()]
        return {"matches": lines, "count": len(lines)}

    @staticmethod
    async def _calculator(payload: dict) -> dict:
        expr = payload.get("expression", "0")
        BLOCKED = ["import", "open", "eval", "exec", "__"]
        for b in BLOCKED:
            if b in expr:
                raise SandboxViolation(f"Blocked in expression: '{b}'")
        try:
            result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            return {"result": result, "expression": expr}
        except Exception as e:
            return {"error": str(e), "expression": expr}

    @staticmethod
    async def _noop(payload: dict) -> dict:
        return {"status": "noop", "received": payload}

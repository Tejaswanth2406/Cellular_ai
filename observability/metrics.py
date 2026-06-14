"""
Metrics Collector
=================
Prometheus-style counters, gauges, and histograms for CDCF.
In production: export via prometheus_client or OpenTelemetry.
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class Counter:
    name: str
    description: str
    _value: float = 0.0

    def inc(self, amount: float = 1.0):
        self._value += amount

    @property
    def value(self) -> float:
        return self._value


@dataclass
class Gauge:
    name: str
    description: str
    _value: float = 0.0

    def set(self, value: float):
        self._value = value

    def inc(self, amount: float = 1.0):
        self._value += amount

    def dec(self, amount: float = 1.0):
        self._value -= amount

    @property
    def value(self) -> float:
        return self._value


@dataclass
class Histogram:
    name: str
    description: str
    buckets: list[float] = field(default_factory=lambda: [
        0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0
    ])
    _observations: list[float] = field(default_factory=list)

    def observe(self, value: float):
        self._observations.append(value)
        if len(self._observations) > 10000:
            self._observations = self._observations[-10000:]

    def summary(self) -> dict:
        if not self._observations:
            return {"count": 0}
        obs = sorted(self._observations)
        n = len(obs)
        return {
            "count": n,
            "sum": round(sum(obs), 4),
            "mean": round(sum(obs) / n, 4),
            "p50": round(obs[int(n * 0.50)], 4),
            "p90": round(obs[int(n * 0.90)], 4),
            "p99": round(obs[min(int(n * 0.99), n - 1)], 4),
            "max": round(obs[-1], 4),
            "min": round(obs[0], 4),
        }


class MetricsRegistry:
    """Central registry for all CDCF metrics."""

    def __init__(self):
        # Counters
        self.queries_total          = Counter("cdcf_queries_total", "Total queries processed")
        self.trajectories_created   = Counter("cdcf_trajectories_created", "Trajectories spawned")
        self.trajectories_collapsed = Counter("cdcf_trajectories_collapsed", "Trajectories collapsed")
        self.trajectories_survived  = Counter("cdcf_trajectories_survived", "Trajectories survived")
        self.constraint_violations  = Counter("cdcf_constraint_violations", "Constraint violations")
        self.tool_calls_total       = Counter("cdcf_tool_calls_total", "Tool invocations")
        self.tool_call_errors       = Counter("cdcf_tool_call_errors", "Tool invocation errors")
        self.memory_hits            = Counter("cdcf_memory_hits", "Memory attractor hits")
        self.evolution_events       = Counter("cdcf_evolution_events", "Cell evolution events")
        self.messages_published     = Counter("cdcf_messages_published", "Event bus messages published")

        # Gauges
        self.active_cells           = Gauge("cdcf_active_cells", "Active cells in pool")
        self.ltm_size               = Gauge("cdcf_ltm_size", "Long-term memory records")
        self.queue_depth            = Gauge("cdcf_queue_depth", "Event bus queue depth")

        # Histograms
        self.query_latency          = Histogram("cdcf_query_latency_seconds", "End-to-end query latency")
        self.trajectory_confidence  = Histogram("cdcf_trajectory_confidence", "Trajectory confidence scores")
        self.field_iterations       = Histogram("cdcf_field_iterations", "Field iterations to convergence",
                                                buckets=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    def snapshot(self) -> dict:
        """Return a full metrics snapshot."""
        return {
            "counters": {
                "queries_total":          self.queries_total.value,
                "trajectories_created":   self.trajectories_created.value,
                "trajectories_collapsed": self.trajectories_collapsed.value,
                "trajectories_survived":  self.trajectories_survived.value,
                "constraint_violations":  self.constraint_violations.value,
                "tool_calls_total":       self.tool_calls_total.value,
                "tool_call_errors":       self.tool_call_errors.value,
                "memory_hits":            self.memory_hits.value,
                "evolution_events":       self.evolution_events.value,
                "messages_published":     self.messages_published.value,
            },
            "gauges": {
                "active_cells":           self.active_cells.value,
                "ltm_size":               self.ltm_size.value,
                "queue_depth":            self.queue_depth.value,
            },
            "histograms": {
                "query_latency":          self.query_latency.summary(),
                "trajectory_confidence":  self.trajectory_confidence.summary(),
                "field_iterations":       self.field_iterations.summary(),
            },
        }


# Global singleton
METRICS = MetricsRegistry()

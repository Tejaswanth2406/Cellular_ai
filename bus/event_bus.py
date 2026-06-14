"""
Event Bus
=========
In-process publish/subscribe message bus for inter-cell communication.
Replaces direct agent calls with signal-based communication.

  Cell A publishes signal
       ↓
  Bus routes to subscribers
       ↓
  Cell B, C, D receive signal
       ↓
  Threshold-based activation

In production: replace with NATS / Kafka / Redis Streams.
This in-process implementation has the same interface.
"""

from __future__ import annotations
import asyncio
import time
from collections import defaultdict, deque
from typing import Callable, Awaitable
from core.models import Message, MessageType
from core.config import MessagingConfig


Handler = Callable[[Message], Awaitable[None]]


class EventBus:
    """
    Async publish/subscribe event bus.

    Pattern: every cell listens to signals.
    Thousands of cells may respond to the same signal.
    This resembles neurons responding to action potentials.
    """

    def __init__(self, config: MessagingConfig):
        self.config = config
        self._subscribers: dict[str, list[Handler]] = defaultdict(list)
        self._queue: deque[Message] = deque(maxlen=config.queue_max_size)
        self._message_log: list[Message] = []
        self._running = False
        self._stats = {
            "published": 0,
            "delivered": 0,
            "dropped_expired": 0,
            "dropped_queue_full": 0,
        }

    async def start(self):
        self._running = True

    async def stop(self):
        self._running = False

    # ── Core API ──────────────────────────────────────────────────────────────

    def subscribe(self, topic: str, handler: Handler):
        """Subscribe a handler to a topic (message type or 'broadcast')."""
        self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Handler):
        self._subscribers[topic] = [
            h for h in self._subscribers[topic] if h != handler
        ]

    async def publish(self, message: Message) -> int:
        """
        Publish a message. Returns the number of handlers notified.
        Expired messages are silently dropped.
        """
        if message.is_expired():
            self._stats["dropped_expired"] += 1
            return 0

        self._queue.append(message)
        self._message_log.append(message)
        if len(self._message_log) > 1000:
            self._message_log = self._message_log[-1000:]

        self._stats["published"] += 1
        return await self._dispatch(message)

    async def send(
        self, sender: str, receiver: str,
        msg_type: MessageType, payload: dict,
        priority: float = 1.0,
    ) -> int:
        """Convenience wrapper."""
        msg = Message(
            sender=sender, receiver=receiver,
            type=msg_type, payload=payload, priority=priority,
            ttl=self.config.default_ttl_s,
        )
        return await self.publish(msg)

    async def broadcast(
        self, sender: str, msg_type: MessageType, payload: dict
    ) -> int:
        """Broadcast to all subscribers of a type."""
        return await self.send(sender, "broadcast", msg_type, payload, priority=0.5)

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _dispatch(self, message: Message) -> int:
        """Dispatch to matching subscribers."""
        topics = set()
        topics.add(message.type.value)     # e.g. "task"
        if message.receiver != "broadcast":
            topics.add(message.receiver)   # specific receiver id
        topics.add("broadcast")            # always fanout to broadcast listeners

        handlers: list[Handler] = []
        for topic in topics:
            handlers.extend(self._subscribers.get(topic, []))

        if not handlers:
            return 0

        # Limit fanout on broadcasts
        if message.receiver == "broadcast":
            handlers = handlers[:self.config.broadcast_fanout]

        tasks = [asyncio.create_task(h(message)) for h in handlers]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        delivered = sum(1 for r in results if not isinstance(r, Exception))
        self._stats["delivered"] += delivered
        return delivered

    # ── Observability ─────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return dict(self._stats) | {
            "queue_depth": len(self._queue),
            "subscriber_topics": len(self._subscribers),
            "total_subscribers": sum(len(v) for v in self._subscribers.values()),
        }

    def recent_messages(self, n: int = 10) -> list[dict]:
        return [m.to_dict() for m in self._message_log[-n:]]

    def clear_log(self):
        self._message_log.clear()

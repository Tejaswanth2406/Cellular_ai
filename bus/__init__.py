"""
Event Bus: The nervous system of the Cellular AI Architecture.
Cells communicate exclusively through signals on this bus.
No cell directly calls another — only signals and subscriptions.

In production this would back onto NATS, Kafka, or Redis Streams.
Here we use asyncio queues for a zero-dependency implementation.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from typing import Callable, Awaitable

from cellular_ai.core.models import Message, MessageType

logger = logging.getLogger(__name__)

Handler = Callable[[Message], Awaitable[None]]


class EventBus:
    """
    Publish/subscribe message bus for inter-cell communication.

    Features:
    - Topic-based routing (by MessageType)
    - Direct addressing (by receiver ID)
    - Broadcast support
    - Dead-letter queue for undelivered messages
    - Basic metrics
    """

    def __init__(self):
        self._subscribers: dict[str, list[Handler]] = defaultdict(list)
        self._direct: dict[str, list[Handler]] = defaultdict(list)  # receiver_id → handlers
        self._dead_letters: list[Message] = []
        self._metrics = {
            "published": 0,
            "delivered": 0,
            "dead_letters": 0,
            "expired": 0,
        }
        self._running = False
        self._queue: asyncio.Queue[Message] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    async def start(self):
        """Start the event loop processor."""
        self._running = True
        self._task = asyncio.create_task(self._process_loop())
        logger.info("EventBus started")

    async def stop(self):
        """Gracefully shut down the bus."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("EventBus stopped")

    def subscribe(self, msg_type: MessageType, handler: Handler):
        """Subscribe to all messages of a given type."""
        self._subscribers[msg_type.value].append(handler)
        logger.debug(f"Subscribed to {msg_type.value}")

    def register(self, receiver_id: str, handler: Handler):
        """Register a direct-address handler for a cell."""
        self._direct[receiver_id].append(handler)
        logger.debug(f"Registered receiver: {receiver_id}")

    async def publish(self, message: Message):
        """Publish a message to the bus."""
        self._metrics["published"] += 1
        await self._queue.put(message)

    async def _process_loop(self):
        """Main dispatch loop."""
        while self._running:
            try:
                message = await asyncio.wait_for(self._queue.get(), timeout=0.1)
                await self._dispatch(message)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Bus dispatch error: {e}")

    async def _dispatch(self, message: Message):
        """Route a message to appropriate handlers."""
        if message.is_expired():
            self._metrics["expired"] += 1
            logger.warning(f"Dropped expired message {message.id[:8]}")
            return

        handlers: list[Handler] = []

        # Direct handlers by receiver ID
        if message.receiver != "broadcast":
            handlers.extend(self._direct.get(message.receiver, []))

        # Broadcast and type-based handlers
        handlers.extend(self._subscribers.get(message.type.value, []))

        if not handlers:
            self._dead_letters.append(message)
            self._metrics["dead_letters"] += 1
            logger.debug(f"Dead letter: {message.type.value} → {message.receiver}")
            return

        tasks = [asyncio.create_task(h(message)) for h in handlers]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Handler error: {r}")
            else:
                self._metrics["delivered"] += 1

    @property
    def metrics(self) -> dict:
        return dict(self._metrics)

    @property
    def dead_letters(self) -> list[Message]:
        return list(self._dead_letters)

"""Preemptive priority audio queue and manager for Smart Sight.

Ensures critical safety warnings (P0) preempt assistant answers (P2) within milliseconds.
Guarantees non-overlapping audio streams.
"""
from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

P0_HAZARD = 0      # Critical danger (stairs down, pothole, approaching vehicle)
P1_OBSTACLE = 1    # Navigation obstacle (chair, table, wall, crowd)
P2_ASSISTANT = 2   # Dexter conversational responses
P3_INFO = 3        # Long status / OCR


@dataclass(order=True)
class Utterance:
    priority: int
    created_at: float = field(compare=True)
    text: str = field(compare=False)
    language: str = field(default="en", compare=False)
    tag: str = field(default="", compare=False)
    ttl_s: float = field(default=3.0, compare=False)
    retries: int = field(default=1, compare=False)

    def is_stale(self, now: Optional[float] = None) -> bool:
        t = now if now is not None else time.time()
        return (t - self.created_at) > self.ttl_s


class AudioManager:
    def __init__(
        self,
        tts_engine,
        max_queue_size: int = 8,
        on_spoken: Optional[Callable[[str, int], None]] = None,
    ):
        self.tts = tts_engine
        self.max_queue_size = max_queue_size
        self.on_spoken = on_spoken or (lambda txt, prio: None)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: List[Utterance] = []
        self._current: Optional[Utterance] = None
        self._cancel_event = threading.Event()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self.last_spoken_text: Optional[str] = None
        self.spoken_count = 0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker, daemon=True, name="audio-arbiter")
        self._worker_thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._queue.clear()
            self._cancel_event.set()
            self._cv.notify_all()
        try:
            self.tts.stop()
        except Exception:
            pass
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)

    def speak(
        self,
        text: str,
        priority: int = P1_OBSTACLE,
        language: str = "en",
        tag: str = "",
        ttl_s: float = 3.0,
    ) -> bool:
        """Queue an utterance. Preempts current lower-priority playback if priority is higher."""
        if not text:
            return False

        utt = Utterance(
            priority=priority,
            created_at=time.time(),
            text=text,
            language=language,
            tag=tag,
            ttl_s=ttl_s,
        )

        with self._lock:
            # If same tag already queued, replace with newest (latest wins)
            if tag:
                self._queue = [q for q in self._queue if q.tag != tag]

            heapq.heappush(self._queue, utt)

            # Evict lowest-priority if queue exceeds max size
            while len(self._queue) > self.max_queue_size:
                # Remove item with highest priority number (least urgent)
                self._queue.sort()
                self._queue.pop()

            # Check preemption of current active speech
            if self._current is not None and priority < self._current.priority:
                # Urgent hazard arrived while assistant was talking: abort current speech!
                self._cancel_event.set()
                self.tts.stop()

            self._cv.notify_all()
        return True

    def interrupt(self, min_priority: int = P2_ASSISTANT) -> None:
        """User barge-in: silence assistant/info speech (P2+). Safety alerts (P0/P1) continue."""
        with self._lock:
            self._queue = [q for q in self._queue if q.priority < min_priority]
            if self._current is not None and self._current.priority >= min_priority:
                self._cancel_event.set()
                self.tts.stop()

    def wait_idle(self, timeout_s: float = 10.0) -> bool:
        """Block until all queued audio finishes playing."""
        deadline = time.time() + timeout_s
        with self._lock:
            while self._queue or self._current is not None:
                rem = deadline - time.time()
                if rem <= 0:
                    return False
                self._cv.wait(min(rem, 0.05))
        return True

    def _worker(self) -> None:
        while True:
            with self._lock:
                while self._running and not self._queue:
                    self._cv.wait(0.2)
                if not self._running:
                    return

                # Get next highest-priority utterance that is not stale
                now = time.time()
                utt: Optional[Utterance] = None
                while self._queue:
                    candidate = heapq.heappop(self._queue)
                    if not candidate.is_stale(now):
                        utt = candidate
                        break

                if utt is None:
                    continue

                self._current = utt
                self._cancel_event.clear()

            # Execute speech synthesis and playback
            interrupted = False
            try:
                completed = self.tts.speak(
                    text=utt.text,
                    lang=utt.language,
                    cancel_event=self._cancel_event,
                )
                if not completed or self._cancel_event.is_set():
                    interrupted = True
            except Exception:
                interrupted = True

            with self._lock:
                cur = self._current
                self._current = None

                if not interrupted and cur:
                    self.last_spoken_text = cur.text
                    self.spoken_count += 1
                    self.on_spoken(cur.text, cur.priority)
                elif interrupted and cur and cur.priority >= P2_ASSISTANT and cur.retries > 0:
                    # Re-queue interrupted conversational answer once so user hears it after danger warning
                    cur.retries -= 1
                    cur.created_at = time.time()  # reset TTL
                    heapq.heappush(self._queue, cur)

                self._cv.notify_all()


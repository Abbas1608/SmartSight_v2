"""Preemptive priority audio arbiter  (P0 critical > P1 navigation > P2 assistant > P3 long info).

Rules
  * a more urgent utterance interrupts the one being spoken (audio is cut within ~10-30 ms)
  * the same hazard replaces its own queued message (latest wins) - no backlog of stale warnings
  * every utterance has a ttl; anything that waited too long is dropped, never spoken late
  * an interrupted P2/P3 answer is re-queued once, so the user still hears it after the warning
  * quiet mode silences chatty messages but NEVER P0
"""
from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

from .models import P0, P2, Utterance


class AudioArbiter:
    def __init__(self, tts, log: Optional[Callable[..., None]] = None, max_queue: int = 8):
        self.tts = tts
        self._log = log or (lambda *a, **k: None)
        self.max_queue = max_queue
        self._cv = threading.Condition()
        self._queue: List[Utterance] = []
        self._current: Optional[Utterance] = None
        self._cancel = threading.Event()
        self._cancel_reason = ""
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.quiet = False
        self.last_spoken: Optional[Utterance] = None
        self.spoken_count = 0

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker, name="audio-arbiter", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._running = False
            self._queue.clear()
            self._cancel.set()
            self._cv.notify_all()
        try:
            self.tts.stop()
        except Exception:
            pass
        if self._thread:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------ public API
    def say(self, utt: Utterance) -> bool:
        """Queue an utterance. Returns False if it was dropped (quiet mode / queue policy)."""
        with self._cv:
            if self.quiet and (utt.chatty or utt.priority >= P2):
                return False
            if utt.tag:
                self._queue = [q for q in self._queue if q.tag != utt.tag]   # latest wins
            self._queue.append(utt)
            self._queue.sort(key=lambda u: (u.priority, u.created))
            while len(self._queue) > self.max_queue:
                self._queue.pop()                                            # drop least urgent / newest-of-lowest
            cur = self._current
            if cur is not None and utt.priority < cur.priority:
                self._cancel_reason = "preempted"
                self._cancel.set()
                self._stop_tts()
            self._cv.notify_all()
        return True

    def interrupt(self, min_priority: int = P2) -> None:
        """User barge-in / PTT press: silence assistant speech (P2+). Safety warnings keep playing."""
        with self._cv:
            self._queue = [u for u in self._queue if u.priority < min_priority]
            if self._current is not None and self._current.priority >= min_priority:
                self._cancel_reason = "barge-in"
                self._cancel.set()
                self._stop_tts()

    def set_quiet(self, quiet: bool) -> None:
        with self._cv:
            self.quiet = quiet
            if quiet:
                self._queue = [u for u in self._queue if not (u.chatty or u.priority >= P2)]
                if self._current is not None and (self._current.chatty or self._current.priority >= P2):
                    self._cancel_reason = "quiet"
                    self._cancel.set()
                    self._stop_tts()

    def wait_idle(self, timeout: float = 30.0) -> bool:
        end = time.monotonic() + timeout
        with self._cv:
            while self._queue or self._current is not None:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(min(left, 0.1))
        return True

    @property
    def busy(self) -> bool:
        with self._cv:
            return bool(self._queue) or self._current is not None

    # ------------------------------------------------------------ internals
    def _stop_tts(self) -> None:
        try:
            self.tts.stop()
        except Exception:
            pass

    def _next(self) -> Optional[Utterance]:
        now = time.monotonic()
        while self._queue:
            u = self._queue.pop(0)
            if now - u.created <= u.ttl:
                return u
            self._log("dropped_stale", text=u.text, waited=round(now - u.created, 2))
        return None

    def _worker(self) -> None:
        while True:
            with self._cv:
                while self._running and not self._queue:
                    self._cv.wait(0.5)
                if not self._running:
                    return
                utt = self._next()
                if utt is None:
                    self._cv.notify_all()
                    continue
                self._current = utt
                self._cancel = threading.Event()
                self._cancel_reason = ""
                cancel = self._cancel
            ok = False
            try:
                ok = bool(self.tts.speak(utt.text, cancel))
            except Exception as e:                       # never let TTS kill the safety loop
                self._log("tts_error", error=repr(e), text=utt.text)
            with self._cv:
                reason = self._cancel_reason
                self._current = None
                if ok and not cancel.is_set():
                    self.last_spoken = utt
                    self.spoken_count += 1
                    self._log("spoken", text=utt.text, priority=utt.priority)
                elif reason == "preempted" and utt.priority >= P2 and utt.retries > 0:
                    utt.retries -= 1
                    utt.created = time.monotonic()      # fresh ttl; speak it after the warning
                    self._queue.append(utt)
                    self._queue.sort(key=lambda u: (u.priority, u.created))
                    self._log("requeued", text=utt.text)
                else:
                    self._log("interrupted", text=utt.text, reason=reason)
                self._cv.notify_all()

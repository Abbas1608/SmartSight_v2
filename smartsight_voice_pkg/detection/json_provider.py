"""JSON file and UDP socket detection provider."""
from __future__ import annotations

import json
import os
import socket
import threading
from typing import Callable, Iterator, List, Optional
from .schema import DetectionEvent


class JsonDetectionProvider:
    @staticmethod
    def load_from_file(file_path: str) -> List[DetectionEvent]:
        """Load detection events from a JSON or JSONL file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Detection fixture not found: {file_path}")

        events = []
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        # Try JSON array first
        if content.startswith("["):
            data = json.loads(content)
            for item in data:
                events.append(DetectionEvent.from_dict(item))
        else:
            # Try JSON lines
            for line in content.splitlines():
                if line.strip():
                    item = json.loads(line.strip())
                    events.append(DetectionEvent.from_dict(item))

        return events


class UdpDetectionListener:
    """Listens on a local UDP port for external detection JSON datagrams."""
    def __init__(self, callback: Callable[[DetectionEvent], None], host: str = "127.0.0.1", port: int = 5005):
        self.callback = callback
        self.host = host
        self.port = port
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self._thread = threading.Thread(target=self._worker, daemon=True, name="udp-detector")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=1.0)

    def _worker(self) -> None:
        while self._running:
            try:
                data, _ = self._sock.recvfrom(65535)
                payload = json.loads(data.decode("utf-8"))
                evt = DetectionEvent.from_dict(payload)
                self.callback(evt)
            except Exception:
                if not self._running:
                    break


"""Ways to get detections into the assistant when YOLO runs in a different process / machine.

Message format (one JSON object per line / datagram):
  {"t": 12.34, "frame": [640, 640],
   "detections": [{"class": "stairs_down", "conf": 0.81, "bbox": [0.40, 0.55, 0.70, 0.98], "track_id": 3}]}
bbox may be normalised (0..1) or pixels (then "frame": [w, h] is required). Optional per detection:
"distance_m" (from a depth model / ToF) and "approaching" (true/false from your tracker).
"""
from __future__ import annotations

import json
import socket
import sys
import threading
from typing import Any, Callable, Dict, Iterable, Optional


def handle_message(va, msg: Dict[str, Any]) -> None:
    va.update(msg.get("detections", []), now=msg.get("t"), frame_size=msg.get("frame"))


class UdpSource(threading.Thread):
    """Listens on 127.0.0.1:<port> for JSON datagrams from your YOLO process."""

    def __init__(self, va, port: int = 5005, host: str = "127.0.0.1"):
        super().__init__(daemon=True, name="udp-source")
        self.va, self.addr = va, (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(self.addr)
        self._sock.settimeout(0.5)
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                handle_message(self.va, json.loads(data.decode("utf-8")))
            except Exception as e:
                print("[smartsight.udp] bad message: %r" % e, file=sys.stderr)

    def stop(self) -> None:
        self._halt.set()
        self._sock.close()


def read_jsonl(va, lines: Iterable[str]) -> None:
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            handle_message(va, json.loads(line))
        except Exception as e:
            print("[smartsight.jsonl] bad line: %r" % e, file=sys.stderr)

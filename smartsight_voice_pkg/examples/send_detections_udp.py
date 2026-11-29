"""Use this if YOLO runs in ANOTHER process: send one JSON datagram per frame to the voice service
(started with: python -m smartsight_voice run --source udp)."""
import json
import socket
import time

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send(detections, frame_w=640, frame_h=640):
    msg = {"t": time.monotonic(), "frame": [frame_w, frame_h], "detections": detections}
    sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", 5005))


if __name__ == "__main__":
    for i in range(30):          # a table approaching
        s = 100 + i * 12
        send([{"class": "dining table", "conf": 0.88, "track_id": 1, "bbox": [320 - s, 640 - s, 320 + s, 640]}])
        time.sleep(0.1)

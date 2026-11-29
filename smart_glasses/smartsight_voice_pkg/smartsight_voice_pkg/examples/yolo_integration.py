"""How to plug the assistant into your YOLO loop (single-process orchestrator from SmarSight_V2.pdf).

Replace `run_yolo()` with your rknnlite inference + tracker. All you must give the assistant per frame is a
list of detections: class name, confidence, box (normalised 0..1 or pixels + frame size), optional track id.
"""
import time

from smartsight_voice import VoiceAssistant

va = VoiceAssistant.from_config("config.yaml")
va.start()


def run_yolo(frame):
    """Your code. Return e.g. [(class_name, conf, (x1, y1, x2, y2), track_id), ...] in PIXELS of `frame`."""
    return []


def on_ptt_pressed():          # GPIO button: short press
    va.interrupt()             # stop Dexter talking (safety warnings keep playing)


def on_stt_text(text: str):    # from sherpa-onnx Moonshine / SenseVoice
    va.ask(text)


def main_loop(camera):
    while True:
        frame = camera.read()                       # 640x640 from the shared ring buffer
        h, w = frame.shape[:2]
        dets = [{"class": c, "conf": s, "bbox": box, "track_id": tid} for c, s, box, tid in run_yolo(frame)]
        va.update(dets, frame_size=(w, h))          # <1 ms; speech happens on its own thread
        # optional: va.notify_battery(max17048.percent()); va.notify_temperature(cpu_temp_c)
        time.sleep(0)

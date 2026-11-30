from pathlib import Path
import time, queue, threading, subprocess, base64
import cv2
import pyttsx3
from ultralytics import YOLO

# ---------------- CONFIG ----------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_CANDIDATE_PATHS = [
    _SCRIPT_DIR / "runs" / "yolov8n_smartglasses_640_v1" / "weights" / "best.pt",
    _SCRIPT_DIR / "backup_epoch80" / "best.pt",
    _SCRIPT_DIR / "pack" / "best.pt",
    _SCRIPT_DIR / "rknn_pack" / "best.pt",
    _SCRIPT_DIR / "yolov8n.pt",
]
MODEL_PATH    = str(next((p for p in _CANDIDATE_PATHS if p.exists()), _SCRIPT_DIR / "runs" / "yolov8n_smartglasses_640_v1" / "weights" / "best.pt"))
CAMERA_INDEX  = 0          # starting camera: Camo is usually 1 or 2 (press 'n' in the window to try the next one)
MAX_INDEX     = 5          # highest camera index to try when switching
BACKEND_FIRST = "MSMF"    # "DSHOW" or "MSMF"; the other one is tried automatically if this fails
FLIP_VIEW     = False      # False for Camo / glasses (rear camera); True only for a laptop selfie-style test
DEVICE        = 0          # 0 = GPU, "cpu" = CPU
IMG_SIZE      = 640
CONF_MIN      = 0.65
DEFAULT_CONF  = 0.40
CONF_BY_CLASS = {"downstairs": 0.25, "upstairs": 0.25, "pothole": 0.25, "car": 0.25,
                 "truck": 0.25, "bus": 0.25, "road_divider": 0.30, "person": 0.35}
IGNORE = {"streetlight", "two_wheeler", "animal"}           # too little data to trust
DANGER = {"downstairs", "upstairs", "pothole", "car", "truck", "bus"}
SPEECH = {"zebracrossing": "zebra crossing", "road_divider": "road divider",
          "downstairs": "stairs going down", "upstairs": "stairs going up"}
MIN_FRAMES, REPEAT_SECONDS, CLOSE_HEIGHT_FRAC = 3, 6.0, 0.60

LINE_COLOR, TEXT_COLOR, BOX_COLOR = (255, 255, 255), (0, 0, 255), (0, 255, 0)
BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}


def pretty(name):
    return SPEECH.get(name, name.replace("_", " "))


# ---------------- TTS (PowerShell speech, pyttsx3 as fallback) ----------------
PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
  Add-Type -AssemblyName System.Speech
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  [Console]::Out.WriteLine('READY')
  while ($true) {
    $l = [Console]::In.ReadLine()
    if ($l -eq $null) { break }
    $s.Speak($l)
    [Console]::Out.WriteLine('DONE')
  }
} catch { [Console]::Out.WriteLine('ERR ' + $_.Exception.Message) }
"""


class Speaker:
    def __init__(self):
        self.q = queue.Queue(maxsize=1)
        self.ps = None
        self.mode = None
        threading.Thread(target=self._run, daemon=True).start()

    def _start_powershell(self):
        try:
            enc = base64.b64encode(PS_SCRIPT.encode("utf-16-le")).decode()
            p = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            first = p.stdout.readline().strip()
            if first == "READY":
                return p
            print("PowerShell TTS not available:", first)
            p.kill()
        except Exception as e:
            print("PowerShell TTS failed:", e)
        return None

    def _speak_pyttsx3(self, text):
        try:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                try:
                    import comtypes
                    comtypes.CoInitialize()
                except Exception:
                    pass
            engine = pyttsx3.init()      # fresh engine per message avoids the "speaks once, then silent" bug
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print("pyttsx3 TTS error:", e)

    def _speak_ps(self, text):
        try:
            self.ps.stdin.write(text.replace("\n", " ") + "\n")
            self.ps.stdin.flush()
            reply = self.ps.stdout.readline().strip()
            if reply != "DONE":
                raise RuntimeError(reply or "PowerShell closed")
        except Exception as e:
            print("PowerShell TTS stopped, switching to pyttsx3:", e)
            self.mode = "pyttsx3"
            self._speak_pyttsx3(text)

    def _run(self):
        self.ps = self._start_powershell()
        self.mode = "powershell" if self.ps else "pyttsx3"
        print("TTS backend:", self.mode)
        while True:
            text = self.q.get()
            if self.mode == "powershell":
                self._speak_ps(text)
            else:
                self._speak_pyttsx3(text)

    def say(self, text):
        print("TTS:", text)
        try:
            self.q.get_nowait()          # keep only the newest pending message
        except queue.Empty:
            pass
        try:
            self.q.put_nowait(text)
        except queue.Full:
            pass


# ---------------- camera (always returns the newest frame, so no growing lag) ----------------
class LatestFrameCapture:
    def __init__(self, cap, index, backend):
        self.cap, self.index, self.backend = cap, index, backend
        self.frame, self.seq, self.last_seq = None, 0, 0
        self.alive = True
        self.lock = threading.Lock()
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok or f is None:
                self.alive = False
                break
            with self.lock:
                self.frame, self.seq = f, self.seq + 1

    def read(self):
        t0 = time.time()
        while self.alive and self.seq == self.last_seq:
            if time.time() - t0 > 5:
                return False, None
            time.sleep(0.003)
        with self.lock:
            if self.frame is None or self.seq == self.last_seq:
                return False, None
            self.last_seq = self.seq
            return True, self.frame.copy()

    def release(self):
        self.alive = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def open_camera(index):
    """Try the preferred backend, then the other one. Skips cameras that only give black frames."""
    order = [BACKEND_FIRST] + [b for b in BACKENDS if b != BACKEND_FIRST]
    for bname in order:
        cap = cv2.VideoCapture(index, BACKENDS[bname])
        if cap.isOpened():
            for _ in range(15):                       # some cameras need a moment to warm up
                ok, f = cap.read()
                if ok and f is not None and f.mean() > 2:
                    print(f"Camera {index} opened with {bname}, {f.shape[1]}x{f.shape[0]}")
                    return LatestFrameCapture(cap, index, bname)
                time.sleep(0.05)
        cap.release()
    return None


def switch_camera(current):
    for step in range(1, MAX_INDEX + 1):
        idx = (current.index + step) % (MAX_INDEX + 1)
        cam = open_camera(idx)
        if cam:
            current.release()
            return cam
    print("No other working camera found, keeping the current one.")
    return current


# ---------------- main ----------------
def main():
    model = YOLO(MODEL_PATH)
    names = model.names
    print("Loaded:", MODEL_PATH, "| classes:", len(names))

    cam = open_camera(CAMERA_INDEX)
    if cam is None:
        print(f"Camera {CAMERA_INDEX} did not work, scanning other indexes...")
        for i in range(MAX_INDEX + 1):
            if i != CAMERA_INDEX:
                cam = open_camera(i)
                if cam:
                    break
    if cam is None:
        raise SystemExit("No working camera found. Is Camo Studio showing the phone's picture? "
                         "Close other apps that use the camera and try again.")

    speaker = Speaker()
    speaker.say("Smart sight started. Scanning now.")
    streak, last_said = {}, {}
    t_prev = time.time()
    print("Keys in the video window:  q = quit   n = next camera")

    while True:
        ok, frame = cam.read()
        if not ok:
            print("No frame received from the camera (disconnected or blocked).")
            break
        if FLIP_VIEW:
            frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        W_25, W_75 = int(W * 0.25), int(W * 0.75)

        r = model.predict(frame, imgsz=IMG_SIZE, conf=CONF_MIN, device=DEVICE, verbose=False)[0]
        cv2.line(frame, (W_25, 0), (W_25, H), LINE_COLOR, 2)
        cv2.line(frame, (W_75, 0), (W_75, H), LINE_COLOR, 2)

        dets, rows = [], {"left": 0, "front": 0, "right": 0}
        for x1, y1, x2, y2, score, cid in r.boxes.data.tolist():
            name = names[int(cid)]
            if name in IGNORE or score < CONF_BY_CLASS.get(name, DEFAULT_CONF):
                continue
            xc = (x1 + x2) / 2
            loc = "left" if xc < W_25 else "right" if xc > W_75 else "front"
            close = (y2 - y1) / H >= CLOSE_HEIGHT_FRAC
            dets.append({"name": name, "loc": loc, "close": close, "score": score,
                         "area": (x2 - x1) * (y2 - y1)})

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), BOX_COLOR, 3)
            cv2.putText(frame, f"{pretty(name)} {score:.2f}", (int(x1), max(20, int(y1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOR, 2, cv2.LINE_AA)
            x0 = {"left": 10, "front": W_25 + 10, "right": W_75 + 10}[loc]
            cv2.putText(frame, f"{pretty(name)}{' - CLOSE' if close else ''}",
                        (x0, 40 + 32 * rows[loc]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
            rows[loc] += 1

        # speak only detections that are stable for MIN_FRAMES and not repeated within REPEAT_SECONDS
        keys = {(d["name"], d["loc"]) for d in dets}
        for k in keys:
            streak[k] = streak.get(k, 0) + 1
        for k in list(streak):
            if k not in keys:
                del streak[k]

        now = time.time()
        ready = [d for d in dets
                 if streak[(d["name"], d["loc"])] >= MIN_FRAMES
                 and now - last_said.get((d["name"], d["loc"]), 0) > REPEAT_SECONDS]
        ready.sort(key=lambda d: (d["name"] in DANGER, d["close"], d["area"]), reverse=True)

        phrases, used = [], set()
        for d in ready:
            k = (d["name"], d["loc"])
            if k in used:
                continue
            used.add(k)
            last_said[k] = now
            where = {"left": "on the left", "right": "on the right", "front": "ahead"}[d["loc"]]
            phrases.append(f"{'Close ' if d['close'] else ''}{pretty(d['name'])} {where}")
            if len(phrases) == 2:
                break
        if phrases:
            speaker.say(", ".join(phrases))

        fps = 1 / max(time.time() - t_prev, 1e-6)
        t_prev = time.time()
        cv2.putText(frame, f"{fps:.0f} FPS | cam {cam.index} ({cam.backend})", (10, H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, LINE_COLOR, 2)
        cv2.imshow("SmartGlasses YOLOv8n test", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            cam = switch_camera(cam)
            streak.clear()

    cam.release()
    cv2.destroyAllWindows()
    speaker.say("Session ended. Goodbye.")
    time.sleep(2.5)


if __name__ == "__main__":
    main()
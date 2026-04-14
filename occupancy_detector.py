"""
╔══════════════════════════════════════════════════════════════════════╗
║         SCRIPT 2: REAL-TIME PARKING OCCUPANCY DETECTOR              ║
║  Automated Real-Time Parking Occupancy & Reservation System          ║
║  Dataset: PKLot — https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
╚══════════════════════════════════════════════════════════════════════╝

USAGE:
    python occupancy_detector.py --slots data/slots/parking_slots.pkl --source parking.mp4
    python occupancy_detector.py --slots data/slots/parking_slots.pkl --source 0   (webcam)

Detection pipeline:
  1. Load slot coordinates from pickle
  2. For each frame → crop each slot ROI
  3. Classify via Canny edge density  (fast, no GPU required)
  4. Fallback: MobileNetV2 CNN classifier if --use-cnn flag set
  5. Write occupancy state to shared JSON for Flask to read
"""

import cv2
import pickle
import argparse
import json
import os
import time
import threading
import numpy as np
from datetime import datetime
from collections import deque

# ── Shared state file (Flask reads this) ────────────────────────────────────
STATE_FILE    = "data/parking_state.json"
HISTORY_FILE  = "data/historical/occupancy_log.json"

# ── Canny thresholds ─────────────────────────────────────────────────────────
CANNY_LOW     = 50
CANNY_HIGH    = 150
EDGE_THRESHOLD = 0.08   # fraction of pixels that are edges → occupied if above

# ── Visual colours ───────────────────────────────────────────────────────────
CLR_VACANT    = (50, 220, 90)
CLR_OCCUPIED  = (30, 30, 220)
CLR_RESERVED  = (0, 165, 255)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                     CANNY-BASED CLASSIFIER                          ║
# ╚══════════════════════════════════════════════════════════════════════╝
class CannyClassifier:
    """Lightweight edge-density classifier. No GPU, no model weights needed."""

    def __init__(self, low=CANNY_LOW, high=CANNY_HIGH, threshold=EDGE_THRESHOLD):
        self.low       = low
        self.high      = high
        self.threshold = threshold

    def predict(self, roi: np.ndarray) -> str:
        """Returns 'occupied' or 'vacant'."""
        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.low, self.high)
        density = edges.sum() / (edges.size * 255)
        return "occupied" if density > self.threshold else "vacant"


# ╔══════════════════════════════════════════════════════════════════════╗
# ║              OPTIONAL: MobileNetV2 CNN CLASSIFIER                   ║
# ╚══════════════════════════════════════════════════════════════════════╝
class CNNClassifier:
    """
    Thin wrapper around a fine-tuned MobileNetV2 for occupied/vacant classification.
    Train with: python train_cnn.py  (see models/train_cnn.py)
    Falls back to Canny if model weights not found.
    """

    MODEL_PATH = "models/mobilenet_parking.h5"

    def __init__(self):
        self._model   = None
        self._fallback = CannyClassifier()
        self._load()

    def _load(self):
        if not os.path.exists(self.MODEL_PATH):
            print(f"[WARN] CNN model not found at '{self.MODEL_PATH}'. Using Canny fallback.")
            return
        try:
            import tensorflow as tf
            self._model = tf.keras.models.load_model(self.MODEL_PATH)
            print(f"[INFO] CNN model loaded: {self.MODEL_PATH}")
        except Exception as e:
            print(f"[WARN] Could not load CNN model ({e}). Using Canny fallback.")

    def predict(self, roi: np.ndarray) -> str:
        if self._model is None:
            return self._fallback.predict(roi)
        resized = cv2.resize(roi, (224, 224))
        tensor  = resized.astype("float32") / 255.0
        tensor  = np.expand_dims(tensor, axis=0)
        prob    = float(self._model.predict(tensor, verbose=0)[0][0])
        return "occupied" if prob > 0.5 else "vacant"


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                      HISTORY LOGGER                                 ║
# ╚══════════════════════════════════════════════════════════════════════╝
class HistoryLogger:
    """Appends occupancy snapshots to a rolling JSON log for predictive analytics."""

    FLUSH_INTERVAL = 60   # seconds between disk writes

    def __init__(self, path=HISTORY_FILE):
        self.path      = path
        self._buf      = []
        self._lock     = threading.Lock()
        self._last_flush = time.time()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Load existing log
        if os.path.exists(path):
            with open(path) as f:
                try:
                    self._buf = json.load(f)
                except json.JSONDecodeError:
                    self._buf = []

    def log(self, total: int, occupied: int, reserved: int):
        record = {
            "ts"       : datetime.now().isoformat(),
            "hour"     : datetime.now().hour,
            "weekday"  : datetime.now().weekday(),
            "total"    : total,
            "occupied" : occupied,
            "reserved" : reserved,
            "vacant"   : total - occupied - reserved,
        }
        with self._lock:
            self._buf.append(record)
            # Keep last 10 000 records (~1 week at 1/min)
            if len(self._buf) > 10_000:
                self._buf = self._buf[-10_000:]

        if time.time() - self._last_flush > self.FLUSH_INTERVAL:
            self.flush()

    def flush(self):
        with self._lock:
            with open(self.path, "w") as f:
                json.dump(self._buf, f)
        self._last_flush = time.time()


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                     MAIN DETECTOR                                   ║
# ╚══════════════════════════════════════════════════════════════════════╝
class ParkingDetector:

    def __init__(self, slots_pkl: str, source, use_cnn: bool = False,
                 display: bool = True, fps_limit: int = 15):
        # ── Load slot definitions ───────────────────────────────────────
        with open(slots_pkl, "rb") as f:
            data = pickle.load(f)

        self.slots      = data["slots"]          # list of (x1,y1,x2,y2)
        self.total      = len(self.slots)
        self.display    = display
        self.fps_limit  = fps_limit

        # Per-slot state: "vacant" | "occupied" | "reserved"
        self.state      = ["vacant"] * self.total
        # Smoothing buffer (majority vote over N frames)
        self._smooth    = [deque(maxlen=8) for _ in range(self.total)]

        # ── Reserved slots set (populated from Flask API) ────────────────
        self.reserved   = set()
        self._res_lock  = threading.Lock()

        # ── Classifier ──────────────────────────────────────────────────
        self.clf = CNNClassifier() if use_cnn else CannyClassifier()
        print(f"[INFO] Classifier: {'CNN (MobileNetV2)' if use_cnn else 'Canny Edge Density'}")

        # ── Video source ─────────────────────────────────────────────────
        src = int(source) if str(source).isdigit() else source
        self.frame = cv2.imread("frame.jpg")

        if self.frame is None:
            raise RuntimeError("Image not found!")
        print(f"[INFO] Video source: {source}  |  Slots: {self.total}")

        # ── Logging ──────────────────────────────────────────────────────
        self.logger = HistoryLogger()
        os.makedirs(os.path.dirname(STATE_FILE) if os.path.dirname(STATE_FILE) else ".", exist_ok=True)

    # ── Public: mark a slot reserved (called by Flask) ───────────────────────
    def reserve_slot(self, slot_id: int):
        with self._res_lock:
            self.reserved.add(slot_id)

    def release_slot(self, slot_id: int):
        with self._res_lock:
            self.reserved.discard(slot_id)

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _classify_slot(self, frame: np.ndarray, idx: int) -> str:
        with self._res_lock:
            if idx in self.reserved:
                return "reserved"

        x1, y1, x2, y2 = self.slots[idx]
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return "vacant"

        raw = self.clf.predict(roi)
        self._smooth[idx].append(raw)
        # Majority vote
        counts = {"occupied": 0, "vacant": 0}
        for v in self._smooth[idx]:
            counts[v] += 1
        return "occupied" if counts["occupied"] > counts["vacant"] else "vacant"

    def _draw_overlay(self, frame: np.ndarray):
        overlay = frame.copy()
        for idx, (x1, y1, x2, y2) in enumerate(self.slots):
            st  = self.state[idx]
            clr = CLR_VACANT if st == "vacant" else (CLR_RESERVED if st == "reserved" else CLR_OCCUPIED)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), clr, -1)
            cv2.rectangle(frame,   (x1, y1), (x2, y2), clr, 2)
            label = f"{idx+1}"
            cv2.putText(frame, label, (x1 + 4, y1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)

        # HUD bar
        occupied = sum(1 for s in self.state if s == "occupied")
        reserved = sum(1 for s in self.state if s == "reserved")
        vacant   = self.total - occupied - reserved

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 44), (15, 15, 15), -1)
        hud = (f"PARKSENSE  |  Total:{self.total}  "
               f"Vacant:{vacant}  Occupied:{occupied}  Reserved:{reserved}")
        cv2.putText(frame, hud, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
        return frame

    def _write_state(self):
        occupied = sum(1 for s in self.state if s == "occupied")
        reserved = sum(1 for s in self.state if s == "reserved")
        payload  = {
            "timestamp"  : datetime.now().isoformat(),
            "total"      : self.total,
            "occupied"   : occupied,
            "reserved"   : reserved,
            "vacant"     : self.total - occupied - reserved,
            "slots"      : [
                {
                    "id"       : i + 1,
                    "status"   : self.state[i],
                    "coords"   : self.slots[i],
                }
                for i in range(self.total)
            ],
        }
        with open(STATE_FILE, "w") as f:
            json.dump(payload, f)
        self.logger.log(self.total, occupied, reserved)

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        frame_delay = 1.0 / self.fps_limit
        print("[INFO] Detector running. Press 'Q' in the window to stop.\n")

        while True:
            t0 = time.time()
            frame = self.frame.copy()

            # Classify every slot
            for idx in range(self.total):
                self.state[idx] = self._classify_slot(frame, idx)

            self._write_state()

            if self.display:
                vis = self._draw_overlay(frame.copy())
                cv2.imshow("ParkSense — Live Detector", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            elapsed = time.time() - t0
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)

        self.logger.flush()
        cv2.destroyAllWindows()
        print("[INFO] Detector stopped.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Parking Occupancy Detector")
    parser.add_argument("--slots",   required=True,        help="Pickle file from slot_selector.py")
    parser.add_argument("--source",  default="0",          help="Video file path or webcam index")
    parser.add_argument("--use-cnn", action="store_true",  help="Use MobileNetV2 instead of Canny")
    parser.add_argument("--no-display", action="store_true", help="Headless mode (no OpenCV window)")
    parser.add_argument("--fps",     type=int, default=15, help="Max frames per second to process")
    args = parser.parse_args()

    detector = ParkingDetector(
        slots_pkl = args.slots,
        source    = args.source,
        use_cnn   = args.use_cnn,
        display   = not args.no_display,
        fps_limit = args.fps,
    )
    detector.run()

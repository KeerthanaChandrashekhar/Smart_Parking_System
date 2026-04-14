"""
╔══════════════════════════════════════════════════════════════════════╗
║         SCRIPT 1: PARKING SLOT COORDINATE SELECTOR                  ║
║  Automated Real-Time Parking Occupancy & Reservation System          ║
║  Dataset: PKLot — https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
╚══════════════════════════════════════════════════════════════════════╝

USAGE:
    python slot_selector.py --image path/to/parking_lot.jpg --output data/slots/parking_slots.pkl

CONTROLS:
    - Left-click + drag  : Draw a rectangular parking slot
    - Right-click a slot : Delete it
    - 'u'                : Undo last slot
    - 's'                : Save and quit
    - 'q'                : Quit without saving
    - 'r'                : Reset all slots
    - 'z'                : Toggle slot ID labels
"""

import cv2
import pickle
import argparse
import numpy as np
import os
import sys
from datetime import datetime


# ── Color palette ───────────────────────────────────────────────────────────
COLOR_VACANT   = (50, 220, 90)      # Green
COLOR_DRAWING  = (0, 200, 255)      # Yellow-cyan while drawing
COLOR_SELECTED = (0, 80, 255)       # Red for selected/hover
ALPHA          = 0.35               # Overlay transparency


class SlotSelector:
    """Interactive tool to define parking slot bounding boxes on a static image."""

    def __init__(self, image_path: str, output_path: str):
        if not os.path.exists(image_path):
            sys.exit(f"[ERROR] Image not found: {image_path}")

        self.image_path   = image_path
        self.output_path  = output_path
        self.orig         = cv2.imread(image_path)
        self.canvas       = self.orig.copy()
        self.slots        = []          # list of (x1, y1, x2, y2) tuples
        self.drawing      = False
        self.start_pt     = None
        self.current_rect = None
        self.show_ids     = True
        self.window       = "ParkSense — Slot Selector"

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    # ── Drawing helpers ──────────────────────────────────────────────────────
    def _redraw(self):
        """Recompose the canvas from scratch each frame."""
        self.canvas = self.orig.copy()
        overlay = self.canvas.copy()

        for idx, (x1, y1, x2, y2) in enumerate(self.slots):
            cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_VACANT, -1)
            cv2.rectangle(self.canvas, (x1, y1), (x2, y2), COLOR_VACANT, 2)
            if self.show_ids:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                label  = str(idx + 1)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.putText(self.canvas, label,
                            (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, ALPHA, self.canvas, 1 - ALPHA, 0, self.canvas)

        # Live drawing rect
        if self.drawing and self.current_rect:
            x1, y1, x2, y2 = self.current_rect
            cv2.rectangle(self.canvas, (x1, y1), (x2, y2), COLOR_DRAWING, 2)

        # HUD
        self._draw_hud()
        cv2.imshow(self.window, self.canvas)

    def _draw_hud(self):
        h, w = self.canvas.shape[:2]
        bar_h = 34
        cv2.rectangle(self.canvas, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        info = (f"Slots: {len(self.slots)}  |  "
                f"[Drag]=Draw  [RClick]=Delete  [U]=Undo  [S]=Save  [R]=Reset  [Z]=IDs  [Q]=Quit")
        cv2.putText(self.canvas, info, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Mouse callback ───────────────────────────────────────────────────────
    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing  = True
            self.start_pt = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            x1, y1 = self.start_pt
            self.current_rect = (min(x1, x), min(y1, y), max(x1, x), max(y1, y))
            self._redraw()

        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, y1 = self.start_pt
            x2, y2 = max(x1 + 5, x), max(y1 + 5, y)  # minimum size guard
            if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                self.slots.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            self.current_rect = None
            self._redraw()

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Delete slot under cursor
            for i, (x1, y1, x2, y2) in enumerate(self.slots):
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.slots.pop(i)
                    print(f"[INFO] Deleted slot {i + 1}")
                    break
            self._redraw()

    # ── Main loop ────────────────────────────────────────────────────────────
    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self._mouse)
        print(f"\n[INFO] Loaded: {self.image_path}  ({self.orig.shape[1]}×{self.orig.shape[0]})")
        print("[INFO] Draw slots, then press 'S' to save.\n")
        self._redraw()

        while True:
            key = cv2.waitKey(20) & 0xFF

            if key == ord('s'):
                self._save()
                break
            elif key == ord('q'):
                print("[INFO] Quit without saving.")
                break
            elif key == ord('u') and self.slots:
                removed = self.slots.pop()
                print(f"[INFO] Undo — removed slot at {removed}")
                self._redraw()
            elif key == ord('r'):
                self.slots.clear()
                print("[INFO] All slots cleared.")
                self._redraw()
            elif key == ord('z'):
                self.show_ids = not self.show_ids
                self._redraw()

        cv2.destroyAllWindows()

    def _save(self):
        if not self.slots:
            print("[WARN] No slots to save!")
            return

        payload = {
            "image_path"   : self.image_path,
            "created_at"   : datetime.now().isoformat(),
            "total_slots"  : len(self.slots),
            "slots"        : self.slots,           # list of (x1,y1,x2,y2)
        }
        with open(self.output_path, "wb") as f:
            pickle.dump(payload, f)

        # Also save a preview image
        preview_path = self.output_path.replace(".pkl", "_preview.jpg")
        cv2.imwrite(preview_path, self.canvas)

        print(f"\n[✓] Saved {len(self.slots)} slots → {self.output_path}")
        print(f"[✓] Preview image → {preview_path}")


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parking Slot Coordinate Selector")
    parser.add_argument("--image",  required=True, help="Path to parking lot image")
    parser.add_argument("--output", default="data/slots/parking_slots.pkl",
                        help="Output pickle file path")
    args = parser.parse_args()

    selector = SlotSelector(args.image, args.output)
    selector.run()

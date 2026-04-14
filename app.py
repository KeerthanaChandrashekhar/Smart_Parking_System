"""
╔══════════════════════════════════════════════════════════════════════╗
║         FLASK DASHBOARD — ParkSense                                  ║
║  Real-Time Parking Occupancy & Reservation System                    ║
╚══════════════════════════════════════════════════════════════════════╝

RUN:
    python app.py

Then open:  http://localhost:5000
"""

from flask import Flask, jsonify, render_template, request, abort
import json
import os
import threading
import time
from datetime import datetime, timedelta

# Local modules
import sys
sys.path.insert(0, os.path.dirname(__file__))
from utils.predictive import (
    best_arrival_time, forecast_next_hour,
    weekly_heatmap, smart_suggestion,
)

# ── Constants ────────────────────────────────────────────────────────────────
STATE_FILE       = "data/parking_state.json"
RESERVATIONS_FILE= "data/reservations.json"
RESERVATION_TTL  = 15 * 60          # 15 minutes in seconds

app = Flask(__name__)
_res_lock = threading.Lock()


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                     RESERVATION STORE                               ║
# ╚══════════════════════════════════════════════════════════════════════╝
def _load_reservations() -> dict:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(RESERVATIONS_FILE):
        return {}
    with open(RESERVATIONS_FILE) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}


def _save_reservations(res: dict):
    with open(RESERVATIONS_FILE, "w") as f:
        json.dump(res, f, indent=2)


def _purge_expired():
    """Remove reservations whose TTL has elapsed."""
    now = datetime.now().timestamp()
    res = _load_reservations()
    changed = False
    for slot_id in list(res.keys()):
        if res[slot_id].get("expires_at", 0) < now:
            del res[slot_id]
            changed = True
    if changed:
        _save_reservations(res)
    return res


def _active_reserved_ids() -> set:
    res = _purge_expired()
    return {int(k) for k in res.keys()}


# ── Background purge thread ──────────────────────────────────────────────────
def _reservation_purge_loop():
    while True:
        try:
            _purge_expired()
        except Exception:
            pass
        time.sleep(30)

threading.Thread(target=_reservation_purge_loop, daemon=True).start()


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                         ROUTES                                      ║
# ╚══════════════════════════════════════════════════════════════════════╝

@app.route("/")
def index():
    return render_template("dashboard.html")


# ── Live state ───────────────────────────────────────────────────────────────
@app.route("/api/state")
def api_state():
    """Return current parking state merged with active reservations."""
    if not os.path.exists(STATE_FILE):
        # Return empty demo state when detector isn't running
        return jsonify(_demo_state())

    with open(STATE_FILE) as f:
        state = json.load(f)

    reserved_ids = _active_reserved_ids()

    # Overlay reservations onto detector state
    for slot in state.get("slots", []):
        if slot["id"] in reserved_ids:
            slot["status"] = "reserved"

    # Recalculate counts
    occupied = sum(1 for s in state["slots"] if s["status"] == "occupied")
    reserved = sum(1 for s in state["slots"] if s["status"] == "reserved")
    state["occupied"] = occupied
    state["reserved"] = reserved
    state["vacant"]   = state["total"] - occupied - reserved
    return jsonify(state)


# ── Reserve a slot ───────────────────────────────────────────────────────────
@app.route("/api/reserve/<int:slot_id>", methods=["POST"])
def api_reserve(slot_id: int):
    body  = request.get_json(silent=True) or {}
    name  = body.get("name", "Guest").strip()[:40]
    plate = body.get("plate", "").strip()[:12].upper()

    with _res_lock:
        res = _purge_expired()

        # Check slot is actually vacant
        if str(slot_id) in res:
            return jsonify({"success": False, "error": "Slot already reserved."}), 409

        expires = datetime.now() + timedelta(seconds=RESERVATION_TTL)
        res[str(slot_id)] = {
            "slot_id"   : slot_id,
            "name"      : name,
            "plate"     : plate,
            "reserved_at": datetime.now().isoformat(),
            "expires_at" : expires.timestamp(),
            "expires_str": expires.strftime("%H:%M:%S"),
        }
        _save_reservations(res)

    return jsonify({
        "success"    : True,
        "slot_id"    : slot_id,
        "name"       : name,
        "expires_at" : expires.isoformat(),
        "expires_str": expires.strftime("%H:%M:%S"),
        "ttl_minutes": RESERVATION_TTL // 60,
    })


# ── Cancel a reservation ─────────────────────────────────────────────────────
@app.route("/api/reserve/<int:slot_id>", methods=["DELETE"])
def api_cancel(slot_id: int):
    with _res_lock:
        res = _load_reservations()
        if str(slot_id) not in res:
            return jsonify({"success": False, "error": "No active reservation."}), 404
        del res[str(slot_id)]
        _save_reservations(res)
    return jsonify({"success": True, "slot_id": slot_id})


# ── Active reservations list ─────────────────────────────────────────────────
@app.route("/api/reservations")
def api_reservations():
    res = _purge_expired()
    return jsonify(list(res.values()))


# ── Predictive analytics ─────────────────────────────────────────────────────
@app.route("/api/predict/best-time")
def api_best_time():
    day = request.args.get("weekday", type=int, default=None)
    return jsonify(best_arrival_time(day))


@app.route("/api/predict/forecast")
def api_forecast():
    return jsonify(forecast_next_hour())


@app.route("/api/predict/heatmap")
def api_heatmap():
    return jsonify(weekly_heatmap())


@app.route("/api/predict/suggestion")
def api_suggestion():
    return jsonify({"suggestion": smart_suggestion()})


# ── Demo/fallback state ───────────────────────────────────────────────────────
def _demo_state():
    """Synthetic state shown when the detector isn't running."""
    import random
    total = 20
    slots = []
    for i in range(1, total + 1):
        r = random.random()
        status = "occupied" if r < 0.45 else "reserved" if r < 0.55 else "vacant"
        slots.append({"id": i, "status": status, "coords": [0, 0, 0, 0]})
    occ = sum(1 for s in slots if s["status"] == "occupied")
    res = sum(1 for s in slots if s["status"] == "reserved")
    return {
        "timestamp": datetime.now().isoformat(),
        "total": total, "occupied": occ,
        "reserved": res, "vacant": total - occ - res,
        "slots": slots, "_demo": True,
    }


if __name__ == "__main__":
    os.makedirs("data/historical", exist_ok=True)
    os.makedirs("data/slots", exist_ok=True)
    print("\n╔══════════════════════════════╗")
    print("║  ParkSense Dashboard         ║")
    print("║  http://localhost:5000       ║")
    print("╚══════════════════════════════╝\n")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)

"""
╔══════════════════════════════════════════════════════════════════════╗
║              PREDICTIVE ANALYTICS ENGINE                             ║
║  Analyses historical occupancy logs to suggest the best             ║
║  arrival time and predict near-future slot availability.            ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import json
import os
import math
from collections import defaultdict
from datetime import datetime


HISTORY_FILE = "data/historical/occupancy_log.json"

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]


def _load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def _occupancy_rate(record):
    total = record.get("total", 1)
    return (record.get("occupied", 0) + record.get("reserved", 0)) / max(total, 1)


# ── 1. Best hour to arrive (today's weekday) ─────────────────────────────────
def best_arrival_time(weekday: int | None = None) -> dict:
    """
    Returns the hour-by-hour average occupancy for the given weekday,
    and identifies the top-3 best (lowest occupancy) hours.

    weekday: 0=Monday … 6=Sunday (defaults to today)
    """
    history = _load_history()
    if not history:
        return _synthetic_prediction()

    day = weekday if weekday is not None else datetime.now().weekday()

    hourly = defaultdict(list)
    for r in history:
        if r.get("weekday") == day:
            hourly[r["hour"]].append(_occupancy_rate(r))

    if not hourly:
        return _synthetic_prediction()

    avg_by_hour = {h: sum(v) / len(v) for h, v in hourly.items()}

    sorted_hours = sorted(avg_by_hour.items(), key=lambda x: x[1])
    best_hours   = [
        {
            "hour"       : h,
            "label"      : f"{h:02d}:00",
            "occupancy"  : round(rate * 100, 1),
            "status"     : _rate_label(rate),
        }
        for h, rate in sorted_hours[:3]
    ]

    return {
        "weekday"       : WEEKDAY_NAMES[day],
        "best_hours"    : best_hours,
        "hourly_profile": {
            h: round(r * 100, 1) for h, r in sorted(avg_by_hour.items())
        },
        "data_points"   : sum(len(v) for v in hourly.values()),
        "source"        : "historical",
    }


# ── 2. Next-hour vacancy forecast ────────────────────────────────────────────
def forecast_next_hour() -> dict:
    """
    Predicts vacancy count for the next hour using a simple
    exponential moving average over same-weekday, same-hour records.
    """
    history = _load_history()
    if not history:
        return {"forecast": None, "message": "Insufficient data for forecast."}

    now      = datetime.now()
    target_h = (now.hour + 1) % 24
    target_d = now.weekday() if target_h != 0 else (now.weekday() + 1) % 7

    matching = [
        r for r in history
        if r.get("weekday") == target_d and r.get("hour") == target_h
    ]

    if len(matching) < 3:
        return {"forecast": None, "message": "Not enough data for this time slot yet."}

    # Exponential moving average (recent data weighs more)
    alpha    = 0.3
    ema_vac  = matching[0].get("vacant", 0)
    for r in matching[1:]:
        ema_vac = alpha * r.get("vacant", 0) + (1 - alpha) * ema_vac

    ema_vac = round(ema_vac)
    total   = matching[-1].get("total", 1)

    return {
        "hour"          : target_h,
        "label"         : f"{target_h:02d}:00",
        "forecast_vacant": ema_vac,
        "total"         : total,
        "confidence"    : min(100, round(len(matching) / 20 * 100)),
        "message"       : (
            f"Around {target_h:02d}:00 expect ~{ema_vac} vacant slot(s) "
            f"out of {total} ({round(ema_vac/total*100)}% available)."
        ),
    }


# ── 3. Weekly heatmap data ────────────────────────────────────────────────────
def weekly_heatmap() -> dict:
    """
    Returns a 7×24 matrix of average occupancy percentages
    suitable for rendering a heatmap in the dashboard.
    """
    history = _load_history()
    grid    = defaultdict(list)   # key: (weekday, hour)

    for r in history:
        grid[(r.get("weekday"), r.get("hour"))].append(_occupancy_rate(r))

    matrix = []
    for d in range(7):
        row = []
        for h in range(24):
            vals = grid.get((d, h), [])
            row.append(round(sum(vals) / len(vals) * 100, 1) if vals else None)
        matrix.append(row)

    return {
        "days"   : WEEKDAY_NAMES,
        "hours"  : list(range(24)),
        "matrix" : matrix,
    }


# ── 4. Suggestion string for dashboard ───────────────────────────────────────
def smart_suggestion() -> str:
    pred = best_arrival_time()
    if pred["source"] == "synthetic":
        return ("📊 Building your occupancy history... "
                "Come back after a few hours for personalised predictions!")

    bh = pred["best_hours"]
    if not bh:
        return "No prediction available yet."

    best = bh[0]
    day  = pred["weekday"]
    return (
        f"🕐 Best time to arrive this {day}: "
        f"<strong>{best['label']}</strong> "
        f"(avg occupancy {best['occupancy']}% — {best['status']})"
    )


# ── Helpers ───────────────────────────────────────────────────────────────────
def _rate_label(rate: float) -> str:
    if rate < 0.40: return "🟢 Very Low"
    if rate < 0.65: return "🟡 Moderate"
    if rate < 0.85: return "🟠 High"
    return "🔴 Very High"


def _synthetic_prediction() -> dict:
    """
    Returns a plausible synthetic profile when no history exists yet.
    Based on generalised urban parking patterns (PKLot paper findings).
    """
    profile = {
        6:  12, 7:  28, 8:  55, 9:  72, 10: 85, 11: 90,
        12: 80, 13: 75, 14: 88, 15: 92, 16: 87, 17: 70,
        18: 50, 19: 38, 20: 25, 21: 18, 22: 10, 23: 5,
        0: 3,  1: 2,  2: 2,  3: 2,  4: 3,  5: 8,
    }
    sorted_h = sorted(profile.items(), key=lambda x: x[1])
    best_hours = [
        {"hour": h, "label": f"{h:02d}:00",
         "occupancy": v, "status": _rate_label(v / 100)}
        for h, v in sorted_h[:3]
    ]
    return {
        "weekday"        : WEEKDAY_NAMES[datetime.now().weekday()],
        "best_hours"     : best_hours,
        "hourly_profile" : {str(h): v for h, v in profile.items()},
        "data_points"    : 0,
        "source"         : "synthetic",
    }


# ── CLI quick test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pprint
    print("=== Best Arrival Time ===")
    pprint.pprint(best_arrival_time())
    print("\n=== Next-Hour Forecast ===")
    pprint.pprint(forecast_next_hour())
    print("\n=== Smart Suggestion ===")
    print(smart_suggestion())

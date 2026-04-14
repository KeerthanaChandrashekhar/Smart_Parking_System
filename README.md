# 🅿️ ParkSense — Automated Real-Time Parking Occupancy & Reservation System

> **Dataset:** PKLot (Parking Lot) — Kaggle  
> **Official Link:** https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset

---

## Project Architecture

```
parking_system/
├── slot_selector.py          # Script 1 — Draw & save slot coordinates
├── occupancy_detector.py     # Script 2 — Real-time detection engine
├── app.py                    # Flask dashboard + REST API
├── requirements.txt
│
├── utils/
│   └── predictive.py         # Predictive analytics engine
│
├── models/
│   └── train_cnn.py          # Optional: Fine-tune MobileNetV2 on PKLot
│
├── templates/
│   └── dashboard.html        # Smart City web UI
│
└── data/
    ├── slots/
    │   └── parking_slots.pkl # Saved slot coordinates (from selector)
    ├── historical/
    │   └── occupancy_log.json # Rolling occupancy history (auto-generated)
    ├── parking_state.json     # Live state (written by detector, read by Flask)
    └── reservations.json      # Active reservations (written by Flask)
```

---

## PKLot Dataset

| Property | Value |
|---|---|
| **Official Kaggle URL** | https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset |
| **Original paper** | *PKLot – A Robust Dataset for Parking Lot Classification* (2015) |
| **Total images** | ~12,000 segmented slot images |
| **Conditions** | Sunny ☀️, Cloudy 🌤, Rainy 🌧 |
| **Classes** | `Occupied` / `Vacant` |
| **Annotation** | Rotated bounding boxes (XML) |
| **Parking lots** | UFPR01, UFPR02, PUC (Brazil) |

### Why PKLot?
- Covers all major weather conditions → weather-robust model
- Multiple camera angles and lot geometries
- Widely cited benchmark for parking AI research
- Directly maps to real Smart City deployment scenarios

### Download
```bash
# Via Kaggle CLI
pip install kaggle
kaggle datasets download -d ammarnassanalhajali/pklot-dataset
unzip pklot-dataset.zip -d data/pklot
```

---

## Quick Start

### Step 0 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 1 — Define parking slots
```bash
python slot_selector.py --image path/to/parking_lot_frame.jpg \
                        --output data/slots/parking_slots.pkl
```
**Controls:**
| Key | Action |
|---|---|
| Left-drag | Draw a slot rectangle |
| Right-click | Delete slot under cursor |
| `U` | Undo last slot |
| `S` | Save & quit |
| `R` | Reset all slots |
| `Z` | Toggle slot ID labels |
| `Q` | Quit without saving |

### Step 2 — Start the occupancy detector
```bash
# From a video file (loops automatically)
python occupancy_detector.py --slots data/slots/parking_slots.pkl \
                              --source parking_lot.mp4

# From a webcam
python occupancy_detector.py --slots data/slots/parking_slots.pkl \
                              --source 0

# Headless (no OpenCV window) — for server deployment
python occupancy_detector.py --slots data/slots/parking_slots.pkl \
                              --source parking_lot.mp4 --no-display

# With CNN classifier (requires TensorFlow + trained model)
python occupancy_detector.py --slots data/slots/parking_slots.pkl \
                              --source parking_lot.mp4 --use-cnn
```

### Step 3 — Launch the dashboard
```bash
python app.py
# Open: http://localhost:5000
```

> ⚡ The detector and Flask app run **concurrently** — start detector first, then Flask.

---

## Detection Methods

### Method A: Canny Edge Density (default — no GPU required)
1. Crop the slot ROI from each frame
2. Convert to grayscale → Gaussian blur
3. Apply Canny edge detection
4. Compute edge pixel density
5. `density > 0.08` → **Occupied**, else → **Vacant**
6. Smooth with an 8-frame majority-vote buffer

### Method B: MobileNetV2 CNN (optional — `--use-cnn`)
1. Fine-tune MobileNetV2 on PKLot images using `models/train_cnn.py`
2. Classify each ROI in real-time
3. Falls back to Canny if model weights not found

---

## Predictive Analytics

The `utils/predictive.py` module provides:

| Function | Description |
|---|---|
| `best_arrival_time(weekday)` | Best 3 hours to arrive based on historical data |
| `forecast_next_hour()` | EMA-based vacancy forecast for the upcoming hour |
| `weekly_heatmap()` | 7×24 occupancy matrix for visualisation |
| `smart_suggestion()` | Human-readable suggestion string for dashboard |

**Data source:** Every 60 seconds the detector appends a record to `data/historical/occupancy_log.json`. Predictions improve over time as data accumulates. A synthetic profile (based on PKLot paper findings) is shown until real history is available.

---

## REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/state` | GET | Current slot statuses + counts |
| `/api/reserve/<id>` | POST | Reserve a slot (JSON: `name`, `plate`) |
| `/api/reserve/<id>` | DELETE | Cancel a reservation |
| `/api/reservations` | GET | List all active reservations |
| `/api/predict/suggestion` | GET | Smart arrival suggestion string |
| `/api/predict/forecast` | GET | Next-hour vacancy forecast |
| `/api/predict/best-time` | GET | Best hours by weekday |
| `/api/predict/heatmap` | GET | Weekly 7×24 heatmap data |

---

## Optional: Train MobileNetV2

Prepare PKLot data in ImageNet layout:
```
data/pklot/
  train/occupied/   ← ~4000 images
  train/vacant/     ← ~4000 images
  val/occupied/
  val/vacant/
```

Then:
```bash
pip install tensorflow
python models/train_cnn.py --data data/pklot --epochs 20
# Saves → models/mobilenet_parking.h5
```
Expected accuracy: **>97%** on PKLot test set.

---

## Production Deployment

```bash
# With Gunicorn (Linux/Mac)
gunicorn -w 2 -b 0.0.0.0:5000 app:app

# Run detector as a background service
nohup python occupancy_detector.py --slots data/slots/parking_slots.pkl \
  --source /dev/video0 --no-display &
```

---

## Reservation Rules
- Each reservation holds a slot for **15 minutes**
- Expired reservations are automatically purged
- Reserved slots cannot be double-booked via the UI
- The detector will not overwrite a "reserved" status

---

## License
MIT — free to use, modify, and deploy.

Dataset citations should reference the PKLot paper:
> Almeida, P., Oliveira, L. S., et al. *PKLot – A Robust Dataset for Parking Lot Classification.* Expert Systems with Applications, 42(11), 2015.

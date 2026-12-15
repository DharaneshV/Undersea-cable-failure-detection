# Undersea Cable Fault Detection System
### Conv-Transformer Autoencoder · Real-time anomaly detection · Multi-modal sensor fusion

---

## Project overview

The dashboard replays recorded and simulated cable telemetry through a Conv-Transformer detector. FastAPI serves predictions and streams replay frames to React over WebSocket. The dashboard shows per-sensor reconstruction errors and exports fault events as CSV and PDF.

---

## Architecture

```
┌────────────┐      WebSocket       ┌──────────────────┐
│  React UI  │ ◄──────────────────► │  FastAPI Backend  │
│  (Vite)    │      REST API        │  (api.py)         │
└────────────┘                      └────────┬─────────┘
                                             │
                                    ┌────────▼─────────┐
                                    │  Conv-Transformer │
                                    │  Autoencoder      │
                                    │  (model.py)       │
                                    └──────────────────┘
```

---

## Files

| File | Purpose |
|------|---------|
| `api.py`       | FastAPI backend with WebSocket streaming & model inference |
| `frontend/`    | React (Vite) dashboard with real-time charts & forensic tools |
| `model.py`     | Conv-Transformer Autoencoder architecture (9 features + 10 domain channels) |
| `config.py`    | Single source of truth for all hyper-parameters and constants |
| `simulator.py` | Generates multi-modal sensor data with fault injection |
| `evaluate.py`  | Performance analytics (ROC, PR, Confusion Matrix) |
| `reports/`     | PDF/CSV forensic report generator |
| `tests/`       | API and model integration tests |

---

## Setup & Running

### 1. Backend (FastAPI)
```bash
# Use Python 3.11 in a fresh environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Run the API
make run-api
# or: uvicorn api:app --reload --port 8000
```

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** for the dashboard.

### 3. Docker (full stack)
```bash
docker compose up -d        # API + Frontend
docker compose ps           # verify services
docker compose down         # teardown
```

---

## Verify a replay

Run `python -m pytest tests/test_replay.py -q` from the repository root. The integration test loads the bundled checkpoint and compares REST and WebSocket scores using `showcase_electrical_3min.csv`. Select this file in the dashboard to replay the full example. Set `VITE_API_URL` before starting or building Vite when the API is hosted elsewhere.

For `POST /predict/batch`, send at least 61 chronological readings in `readings`. The first 60 form the history for the first score. For `POST /predict/single`, include the current sensor fields and the preceding 60 readings in `history`.

## Input features

| Feature | Domain | Unit |
|---------|--------|------|
| `voltage` | Electrical | V |
| `current` | Electrical | A |
| `temperature` | Electrical | °C |
| `vibration` | Mechanical | g |
| `acoustic_strain` | Acoustic | µε |
| `optical_osnr` | Optical | dB |
| `optical_ber` | Optical | log₁₀ |
| `optical_power` | Optical | dBm |
| `cable_distance_norm` | Reserved for checkpoint compatibility | Masked to zero |

The model also receives a **10-channel one-hot domain embedding** (`cable_domain_id`)
for a total of 19 input features per timestep.

---

## Dashboard features

| Feature | Description |
|---------|-------------|
| Replay | WebSocket playback at selectable speeds |
| 📊 Metrics Grid | Live voltage, current, temperature, vibration, and optical OSNR |
| 3D cable route | Positions from the companion fault log |
| Reconstruction errors | Sensors with the largest reconstruction errors |
| 📄 Forensic Reports | Generate PDF/CSV reports of detected events |
| 🌓 Dark Mode | Premium glassmorphism UI with bioluminescent accents |

---

## How the model works

```
Input window (60 timesteps × 19 features)
       ↓
  [Conv1D + SinePositionalEncoding + TransformerEncoder × 3]
       ↓
  Dual-head output:
    1. Reconstruction for per-feature errors
    2. Classification → 4-class (Normal, Short, Open, High-Z)
       ↓
  Threshold calibrated via F1-sweep on validation set
```

The alarm score is 1 minus the normal class probability. Scores above the saved probability threshold trigger alarms. Older checkpoints use 0.30 as a demo default. New training runs calibrate on the final 15% of rows when both labels are present. Performance on independent field data remains unverified.

---

## Fault types

| Fault | Class | Sensor signature |
|-------|-------|-----------------|
| Cable cut | Open Circuit | Sudden voltage/current collapse |
| Anchor drag | High-Impedance | Vibration spike + voltage dip |
| Overheating | High-Impedance | Rising temperature + current |
| Insulation failure | Short Circuit | Slow voltage leak + temperature rise |

---

## Fault locations

The API looks up each event in the accompanying fault log. These positions can be simulated. Events without a valid matching distance appear as unavailable and have no map marker.

---

## Make targets

```bash
make install          # Install backend dependencies
make frontend-install # Install frontend dependencies
make train            # Train the model
make test             # Run pytest suite
make run-api          # Start FastAPI server
make run-frontend     # Start Vite dev server
make lint             # Syntax-check all Python modules
make clean            # Remove generated files
```

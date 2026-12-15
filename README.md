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

## Electrical simulation benchmark

Run `python benchmark_electrical.py` to train a separate candidate. It uses six generated recordings for training, two for threshold calibration and three for testing. Windows stay within each recording. The second evaluation uses the bundled electrical showcase. The script saves the model, scaler, probability threshold and metrics under `evaluation_plots/electrical_candidate/`. Running it again replaces those candidate files.

Precision, recall and F1 count samples. Each contiguous labeled fault counts as detected if it contains any alarm. Diagnosis uses the most frequent alarm class within that interval. Repeated dashboard notifications can therefore describe a single event. These recordings measure simulated electrical behavior only.

To try this candidate in PowerShell, set `$env:MODEL_PATH = "evaluation_plots/electrical_candidate"` before launching the API. Select `showcase_electrical_3min.csv`. To restore the default, run `Remove-Item Env:MODEL_PATH` and restart the API.

## Optical testbed replay

Select `optical_HardFailure_dataset.csv` or `optical_SoftFailure_dataset.csv` in the dashboard. These two recordings use a power rule during replay. The [testbed publisher](https://github.com/Network-And-Services/optical-failure-dataset) describes the induced failures and the timestamps separating normal operation from the experimental periods.

The replay pairs each Ampli1 input-power sample with the latest SPO2 receiver reading no more than six seconds old. It uses the normal period to set a limit at the lower of 6 dB below median power and 1 dB below minimum power. A score of 0.5 marks that limit. The score measures relative power loss. Two consecutive readings below the limit confirm an incident. No cable position is inferred.

Run `python benchmark_optical.py` to compare the default multimodal detector, a fixed 6 dB drop and the confirmed rule. The results in `evaluation_plots/optical_metrics.json` include per-sample metrics and new alerts inside each contiguous labeled interval. A false start is an alert opening outside these intervals. The rule was developed using these same two testbed recordings. Independent field validation is still needed.

## Incident history

Replay confirms model alerts after two consecutive readings of the same type, or immediately for a critical score above 0.70 that also exceeds the model threshold. Two normal readings rearm detection. Three readings of a different fault type confirm a change. During the first 60 samples after an alert, a change revises that incident using `updated_fault` and preserves its original timestamp. Later changes create a new entry. REST predictions continue to report per-sample decisions.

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

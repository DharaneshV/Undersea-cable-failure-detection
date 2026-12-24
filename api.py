import asyncio
import json
import logging
import os
import re
import time

import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from pydantic import AwareDatetime, BaseModel, Field, validator
from sqlalchemy import select
from monitoring import after, database, ingest, live_history, reports, samples
from model import CableFaultDetector
from config import CABLE_LENGTH, SEQ_LEN, FEATURES, NORMAL_PROFILES
from utils import ema
from incidents import IncidentTracker
from optical import PHASE_START, optical_trace, power_replay
from reports import ReportGenerator

def _safe_remote_address(request: Request) -> str:
    """Rate-limit key function that handles TestClient (no real client socket)."""
    return (request.client.host if request.client else None) or "127.0.0.1"

limiter = Limiter(
    key_func=_safe_remote_address,
    config_filename=".env" if os.path.isfile(".env") else ".env.example",
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting Smart Grid API...")
    yield
    log.info("Shutting down Smart Grid API...")


app = FastAPI(
    title="Smart Grid Flow API",
    description="Real-time undersea cable fault detection API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.limiter = limiter


class SensorReading(BaseModel):
    # Core electrical sensors (always required)
    voltage:     float = Field(..., ge=0,   le=500,  description="Voltage in volts")
    current:     float = Field(..., ge=0,   le=20,   description="Current in amperes")
    temperature: float = Field(..., ge=-10, le=100,  description="Temperature in Celsius")
    vibration:   float = Field(..., ge=-10, le=10,   description="Vibration in g")
    # Extended multi-modal sensors (optional — default to neutral/safe values)
    acoustic_strain:     float = Field(default=0.0,  ge=-100, le=100,  description="Acoustic strain (µε)")
    optical_osnr:        float = Field(default=20.0, ge=-30,  le=60,   description="Optical OSNR (dB)")
    optical_ber:         float = Field(default=0.0,  ge=-20,  le=10,   description="Optical BER (log10)")
    optical_power:       float = Field(default=0.0,  ge=-40,  le=10,   description="Optical power (dBm) — fault states can reach -30 dBm")
    cable_distance_norm: float = Field(default=0.0,  ge=0,    le=1,    description="Normalised fault position [0–1]")
    # Domain identifier — 0=Electrical, 1=Optical, 2=Hybrid, 3=Acoustic
    cable_domain_id:     int   = Field(default=0,    ge=0,    le=9,    description="Cable domain ID")

    @validator("voltage")
    def validate_voltage_range(cls, v):
        profile = NORMAL_PROFILES["voltage"]
        if abs(v - profile[0]) > profile[1] * 10:
            log.warning(f"Unusual voltage reading: {v}")
        return v

    @validator("current")
    def validate_current_range(cls, c):
        profile = NORMAL_PROFILES["current"]
        if abs(c - profile[0]) > profile[1] * 10:
            log.warning(f"Unusual current reading: {c}")
        return c


class SinglePredictionRequest(SensorReading):
    history: list[SensorReading] = Field(default_factory=list, max_length=SEQ_LEN)


class BatchPredictionRequest(BaseModel):
    readings: list[SensorReading]
    batch_id: str = Field(default="batch", description="Batch identifier for tracking")

# Lazy-load model helper
_detector = None
_model_lock = Lock()

def get_detector():
    if _detector is not None:
        return _detector
    with _model_lock:
        return _load_detector()


def _load_detector():
    global _detector
    if _detector is None:
        try:
            log.info("Lazy-loading model for inference...")
            det = CableFaultDetector()
            det.load(os.getenv("MODEL_PATH", "saved_model"))
            _detector = det
            log.info("Model loaded successfully.")
        except Exception as e:
            log.error(f"Failed to load model: {e}")
            # We don't raise here to allow the API to stay up, 
            # but prediction endpoints will fail gracefully.
    return _detector

def severity_of(score: float, threshold: float) -> tuple[str, str]:
    """Map 1-P(Normal) fault probability to a severity label.
    score is now [0, 1] — no longer a ratio against threshold.
    threshold is kept as parameter for API compatibility but not used for ratio.
    """
    if score > 0.70:   return "Critical",  "sev-critical"
    if score > 0.50:   return "High",       "sev-high"
    if score > 0.30:   return "Medium",     "sev-medium"
    if score > 0.15:   return "Low",        "sev-low"
    if score > 0.05:   return "Degrading",  "sev-warning"
    return                    "Normal",     "sev-normal"

def match_fault_distance(sample_idx: int, fault_log: list) -> float | None:
    for fl in fault_log:
        if isinstance(fl, dict) and "start_sample" in fl and "duration_samples" in fl:
            try:
                if fl["start_sample"] <= sample_idx < fl["start_sample"] + fl["duration_samples"]:
                    distance = float(fl["fault_distance_m"])
                    if np.isfinite(distance) and distance >= 0:
                        return distance
            except (KeyError, TypeError, ValueError):
                pass
    return None

# Distances used by the project generators for their simulated fault logs.
SIMULATED_LENGTHS = {
    "showcase_electrical_3min.csv": CABLE_LENGTH,
    "showcase_optical_3min.csv": CABLE_LENGTH,
    "real_uci_ai4i.csv": 200_000,
    "azure_pdm.csv": 500,
    "azure_pdm_full.csv": 500,
    "showcase_real_azure_pdm.csv": 500,
    "my_kaggle_data.csv": 500,
    "opcua_live.csv": 500,
}


def route_metadata(name, sample):
    """Resolve a fixed recording length in metres for selection and replay."""
    for column, factor in (("cable_length_m", 1), ("cable_length_km", 1000),
                           ("length_km", 1000), ("cable_length", 1)):
        if column in sample:
            values = pd.to_numeric(sample[column], errors="coerce").dropna().unique()
            if len(values) == 1:
                metres = float(values[0]) * factor
                if np.isfinite(metres) and metres > 0:
                    return {"length_m": metres, "source": "recording"}
    # The publisher's hard and soft recordings share three 80 km spans.
    if name in PHASE_START:
        return {"length_m": 240_000, "source": "testbed"}
    match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(km|m)(?![a-z0-9])", Path(name).stem, re.I)
    if match:
        metres = float(match[1]) * (1000 if match[2].lower() == "km" else 1)
        if np.isfinite(metres) and metres > 0:
            return {"length_m": metres, "source": "filename"}
    if name in SIMULATED_LENGTHS:
        return {"length_m": SIMULATED_LENGTHS[name], "source": "simulated"}
    return {"length_m": None, "source": "unknown"}


@app.get("/datasets")
def get_datasets():
    if not os.path.exists("datasets"):
        return {"datasets": [], "routes": {}}
    routes = {}
    required = set(NORMAL_PROFILES)
    for name in sorted(os.listdir("datasets")):
        if not name.endswith(".csv") or name.endswith("_fault_log.csv"):
            continue
        path = os.path.join("datasets", name)
        try:
            sample = pd.read_csv(path, nrows=SEQ_LEN + 1)
            if name in PHASE_START or (len(sample) > SEQ_LEN and required.issubset(sample.columns)):
                routes[name] = route_metadata(name, sample)
        except (OSError, ValueError):
            continue
    return {"datasets": list(routes), "routes": routes}


@app.get("/status")
def status():
    det = get_detector()
    return {
        "status": "online" if det else "degraded (model missing)",
        "threshold": det.threshold if det else 0.0,
        "model_type": "conv_transformer_ae",
        "seq_len": SEQ_LEN,
    }


@app.get("/model/info")
def model_info():
    """Get detailed model information."""
    det = get_detector()
    if not det:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    electrical = det.electrical_only is True
    return {
        "model_type": "conv_transformer_ae",
        "version": "2.0",
        "features": list(NORMAL_PROFILES) if electrical else [name for name in FEATURES if name != "cable_distance_norm"],
        "sequence_length": SEQ_LEN,
        "threshold": det.threshold,
        "roc_auc": None,
        "dataset": "Simulated electrical recordings" if electrical else None,
        "architecture": "Conv1D + Transformer encoder with reconstruction and classification heads",
    }


@app.post("/predict/single")
@limiter.limit("30/minute")
async def predict_single(request: Request, reading: SinglePredictionRequest):
    if len(reading.history) != SEQ_LEN:
        raise HTTPException(400, f"Include {SEQ_LEN} preceding readings in history")
    det = get_detector()
    if not det:
        raise HTTPException(503, "Model not loaded")
    if det.electrical_only is True and any(r.cable_domain_id for r in [*reading.history, reading]):
        raise HTTPException(422, "This model supports electrical readings only")
    records = [item.model_dump() for item in reading.history]
    records.append(reading.model_dump(exclude={"history"}))
    result = await asyncio.to_thread(det.predict, pd.DataFrame(records))
    score = float(result["anomaly_score"].iloc[-1])
    
    return {
        "anomaly_score": score,
        "threshold": det.threshold,
        "is_anomaly": score > det.threshold,
        "severity": severity_of(score, det.threshold)[0],
        "diagnosis": result["fault_diagnosis"].iloc[-1],
    }


@app.post("/predict/batch")
@limiter.limit("10/minute")
async def predict_batch(request: Request, batch: BatchPredictionRequest):
    """Predict anomalies for a batch of sensor readings."""
    # Validate input size FIRST — this is a pure validation, independent of model state
    if len(batch.readings) <= SEQ_LEN:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {SEQ_LEN + 1} readings for prediction"
        )

    det = get_detector()
    if not det:
        raise HTTPException(status_code=503, detail="Model not loaded")

    log.info(f"Batch prediction: {len(batch.readings)} readings, batch_id={batch.batch_id}")
    start_time = time.time()
    
    if det.electrical_only is True and any(r.cable_domain_id for r in batch.readings):
        raise HTTPException(422, "This model supports electrical readings only")
    readings_data = [r.dict() for r in batch.readings]
    df = pd.DataFrame(readings_data)
    df["timestamp"] = pd.date_range("now", periods=len(df), freq="100ms")
    df["label"] = 0
    df["fault_type"] = "none"
    
    result = await asyncio.to_thread(det.predict, df)
    thr = det.threshold
    
    predictions = []
    for i, row in result.iterrows():
        if pd.isna(row["anomaly_score"]):
            continue
        sc = float(row["anomaly_score"])
        predictions.append({
            "index": i,
            "anomaly_score": sc,
            "is_anomaly": sc > thr,
            "severity": severity_of(sc, thr)[0],
            "diagnosis": row["fault_diagnosis"],
        })
    
    anomaly_count = sum(1 for p in predictions if p["is_anomaly"])
    elapsed = time.time() - start_time
    
    log.info(f"Batch complete: {anomaly_count} anomalies in {elapsed:.2f}s")
    
    return {
        "batch_id": batch.batch_id,
        "total_readings": len(batch.readings),
        "predictions": predictions,
        "anomaly_count": anomaly_count,
        "processing_time": elapsed,
    }


CableId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class LiveReading(SensorReading):
    timestamp: AwareDatetime


@app.get("/live")
def live_sources():
    with database().connect() as conn:
        return {"cables": list(conn.scalars(select(samples.c.cable).distinct().order_by(samples.c.cable)))}


@app.post("/live/{cable}/readings")
def receive_reading(cable: CableId, reading: LiveReading):
    detector = get_detector()
    if not detector:
        raise HTTPException(503, "Model unavailable")
    if detector.electrical_only and reading.cable_domain_id:
        raise HTTPException(422, "This model supports electrical readings only")
    try:
        return ingest(cable, reading.timestamp, reading.model_dump(exclude={"timestamp"}),
                      detector, severity_of)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/live/{cable}/history")
def history(cable: CableId, limit: int = Query(200, ge=1, le=1000), before: int | None = None):
    return live_history(cable, limit, before)


@app.websocket("/ws/live/{cable}")
async def subscribe(websocket: WebSocket, cable: CableId):
    await websocket.accept()
    try:
        snapshot = await asyncio.to_thread(live_history, cable)
        await websocket.send_json({"snapshot": snapshot})
        cursor = snapshot["readings"][-1]["index"] if snapshot["readings"] else 0
        while True:
            frames = await asyncio.to_thread(after, cable, cursor)
            for frame in frames:
                await websocket.send_json(frame)
                cursor = frame["index"]
            if len(frames) < 200:
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.25)
                    if message["type"] == "websocket.disconnect":
                        return
                except asyncio.TimeoutError:
                    continue
    except WebSocketDisconnect:
        return


class ReportRequest(BaseModel):
    fault_log: list
    metadata: dict = {}
    format: str = "pdf"  # "pdf" or "csv"

@app.post("/report/generate")
def generate_report(request: ReportRequest):
    """Generate a forensic report on the server and return a download ID."""
    import uuid
    report_id = str(uuid.uuid4())
    os.makedirs("generated_reports", exist_ok=True)
    
    ext = "pdf" if request.format == "pdf" else "csv"
    file_path = f"generated_reports/report_{report_id}.{ext}"
    
    # Add system context to metadata
    det = get_detector()
    full_meta = {
        "deployment_id": "Dataset replay",
        "threshold": float(det.threshold or 0.0) if det else 0.0,
        "model_version": "Conv-Transformer",
        "source": request.metadata.get("selected_dataset", "Live Stream"),
        **request.metadata
    }

    if str(full_meta["source"]).startswith("live:"):
        full_meta["deployment_id"] = "Continuous monitoring"
    if full_meta["source"] in PHASE_START:
        full_meta.update(model_version="Optical power rule", threshold=0.5)
    try:
        if request.format == "pdf":
            ReportGenerator.generate_pdf(request.fault_log, full_meta, file_path)
        else:
            ReportGenerator.generate_csv(request.fault_log, file_path)
        
        with database().begin() as conn:
            conn.execute(reports.insert().values(
                id=report_id, source=str(full_meta["source"]), format=ext,
                created=datetime.now(timezone.utc).isoformat(), content=Path(file_path).read_bytes()
            ))
        return {"report_id": report_id, "format": request.format}
    except Exception as e:
        log.error(f"Failed to generate report: {e}")
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

@app.get("/reports")
def report_history(limit: int = Query(100, ge=1, le=500)):
    query = select(reports.c.id, reports.c.created, reports.c.source, reports.c.format)
    with database().connect() as conn:
        return list(conn.execute(query.order_by(reports.c.created.desc()).limit(limit)).mappings())


@app.get("/report/download/{report_id}")
def download_report(report_id: str):
    """Download a previously generated report."""
    with database().connect() as conn:
        report = conn.execute(select(reports).where(reports.c.id == report_id)).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found or expired")
    pdf = report.format == "pdf"
    disposition = "inline" if pdf else "attachment"
    return Response(report.content, media_type="application/pdf" if pdf else "text/csv",
                    headers={"Content-Disposition": f"{disposition}; filename=report_{report.id}.{report.format}"})

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket, dataset: str, speed: str = "2×"):
    await websocket.accept()
    try:
        csv_path = os.path.join("datasets", dataset)
        catalog = await asyncio.to_thread(get_datasets)
        if dataset not in catalog["datasets"]:
            await websocket.send_text(json.dumps({"error": "Dataset not found"}))
            await websocket.close()
            return

        print(f"Streaming {csv_path} at {speed} speed.")
        # Limit to 100,000 rows (or 20,000 for the extremely large azure_pdm_full.csv) to prevent blocking/OOM
        max_rows = 20000 if "full" in dataset.lower() else 100000
        df_full = pd.read_csv(csv_path, nrows=max_rows)

        if "optical_osnr" not in df_full:
            df_full["optical_osnr"] = SensorReading.model_fields["optical_osnr"].default
        log_name = dataset.replace(".csv", "_fault_log.csv")
        log_path = os.path.join("datasets", log_name)
        fault_log = []
        if os.path.exists(log_path):
            fault_log = pd.read_csv(log_path).to_dict('records')

        optical = dataset in PHASE_START
        if optical:
            trace = optical_trace(df_full)
            result_full, _, limit = power_replay(trace, PHASE_START[dataset])
            result_full["timestamp"] = pd.to_datetime(result_full.timestamp, unit="s", utc=True)
            thr = 0.5
            fault_log = []
        else:
            det = get_detector()
            if not det:
                await websocket.send_text(json.dumps({"error": "Model not loaded on server"}))
                await websocket.close()
                return

            if getattr(det, "electrical_only", False) and "cable_domain_id" in df_full and df_full["cable_domain_id"].ne(0).any():
                await websocket.send_json({"error": "This model supports electrical readings only"})
                await websocket.close()
                return

            # Run prediction in a separate thread to prevent blocking the async event loop
            result_full = await asyncio.to_thread(det.predict, df_full)
            thr = det.threshold
            sensor_names = NORMAL_PROFILES if getattr(det, "electrical_only", False) else FEATURES[:-1]
        window = SEQ_LEN
        
        route = catalog["routes"][dataset]
        current_cable_length = route["length_m"]

        speed_map = {"0.25×": 0.10, "0.5×": 0.05, "1×": 0.02, "2×": 0.01, "5×": 0.004, "Max": 0}
        delay = speed_map.get(speed, 0.01)
        
        # Emit frames at the configured skip rate for smooth WebSocket streaming
        skip_map = {"0.25×": 1, "0.5×": 1, "1×": 2, "2×": 3, "5×": 8, "Max": 20}
        frame_skip = skip_map.get(speed, 1)

        # Smart throttling: never send more than ~1500 UI updates to prevent browser tab crashes
        if len(result_full) > 2000:
            dynamic_skip = len(result_full) // 1500
            frame_skip = max(frame_skip, dynamic_skip)
            
        incidents = IncidentTracker()
        current_fault = None

        # Stream the dataset once through
        for i in range(window, len(result_full)):
            row = result_full.iloc[i]

            sc = float(row["anomaly_score"]) if not pd.isna(row["anomaly_score"]) else 0.0
            is_fault = bool(sc > thr)
            is_warning = not optical and 0.05 < sc <= thr
            new_fault = None
            updated_fault = None
            diagnosis = row.get("fault_diagnosis", "Anomaly") if is_fault else None
            opened = incidents.update(diagnosis, critical=not optical and is_fault and sc > 0.70)
            if not opened and incidents.active is None:
                current_fault = None
            scheduled = i % frame_skip == 0 or i == len(result_full) - 1
            if not (opened or scheduled):
                continue

            if optical:
                xai_text = f"Power {row.optical_power:.1f} dBm | Limit {limit:.1f} dBm"
                is_fault = is_fault and i > window and result_full.iloc[i - 1]["anomaly_score"] > thr
                is_fault = bool(is_fault)
            else:
                errors = {name: float(row.get(f"err_{name}", 0)) for name in sensor_names}
                total = sum(errors.values())
                top = sorted(errors.items(), key=lambda item: item[1], reverse=True)[:2]
                xai_text = " | ".join(f"{k.title()}: {v / total:.0%}" for k, v in top) if total else "Unknown"

            if opened:
                dist = match_fault_distance(i, fault_log)
                sev_label, _ = severity_of(sc, thr)
                
                if dist is not None and current_cable_length is not None and dist > current_cable_length:
                    dist = None
                fault_obj = {
                    "_idx": i, 
                    "timestamp": str(row.get("timestamp", f"Sample {i}"))[:19],
                    "fault_type": row.get("fault_diagnosis", "Anomaly"), 
                    "severity": sev_label,
                    "anomaly_score": sc,
                    "estimated_distance_m": dist,
                    "location_source": "fault log" if dist is not None else "unavailable",
                    "xai_text": xai_text
                }
                # Overlapping windows can revise the initial diagnosis. Preserve
                # the original onset and log position while updating the evidence.
                if current_fault is not None and i - current_fault["_idx"] < SEQ_LEN:
                    for key in ("fault_type", "severity", "anomaly_score", "xai_text"):
                        current_fault[key] = fault_obj[key]
                    updated_fault = current_fault
                else:
                    current_fault = new_fault = fault_obj

            # Calculate dynamic health
            chunk_scores = result_full.iloc[max(0, i - 150): i]["anomaly_score"].values
            v = chunk_scores[~np.isnan(chunk_scores)]
            if len(v) == 0:
                hp = 100.0
            else:
                # Dynamic proportional health calculation
                ratio = v / max(thr, 1e-8)
                smoothed_ratio = float(ema(ratio, alpha=0.1)[-1])
                
                if smoothed_ratio <= 1.0:
                    hp = 100.0
                else:
                    penalty = (smoothed_ratio - 1.0) * 35.0
                    hp = float(np.clip(100.0 - penalty, 0.0, 100.0))

            payload = {
                "index": int(i),
                "power_limit_dbm": limit if optical else None,
                "total": int(len(result_full)),
                "cable_domain_id":     int(row.get("cable_domain_id", 0)),
                "timestamp": str(row.get("timestamp", f"Sample {i}"))[:19],
                "voltage":             round(float(row.get("voltage", 0.0)), 2),
                "current":             round(float(row.get("current", 0.0)), 3),
                "temperature":         round(float(row.get("temperature", 0.0)), 2),
                "vibration":           round(float(row.get("vibration", 0.0)), 4),
                "acoustic_strain":     round(float(row.get("acoustic_strain", 0.0)), 4),
                "optical_osnr":        round(float(row.get("optical_osnr", 20.0)), 2),
                "optical_ber":         round(float(row.get("optical_ber", 0.0)), 6),
                "optical_power":       round(float(row.get("optical_power", 0.0)), 3),
                "cable_distance_norm": round(float(row.get("cable_distance_norm", 0.0)), 4),
                "anomaly_score": sc,
                "threshold":     thr,
                "recon_error":   round(float(row.get("recon_error", 0.0)) if pd.notna(row.get("recon_error", 0.0)) else 0.0, 5),
                "is_fault":     is_fault,
                "is_warning":   is_warning,
                "health_pct":   round(hp, 1),
                "xai_text":     xai_text,
                "new_fault":    new_fault,
                "updated_fault": updated_fault,
                "cable_length": current_cable_length,
                "cable_length_source": route["source"],
            }
            await websocket.send_text(json.dumps(payload))

            if scheduled and delay > 0:
                await asyncio.sleep(delay * frame_skip)

        # Stream complete — notify client and close cleanly
        await websocket.send_text(json.dumps({"done": True}))
        await websocket.close()
        log.info("Stream complete for dataset: %s", dataset)
    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        log.error(f"Error in websocket loop: {e}")
        try:
            await websocket.close()
        except:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)

"""FastAPI inference service. Models must be trained locally first."""
from functools import lru_cache
from pathlib import Path
import json
import joblib
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="AIOps Sentinel", description="Educational infrastructure telemetry prototype trained on simulated data.")
ROOT = Path(__file__).resolve().parent

@lru_cache
def models():
    path = ROOT / "artifacts" / "models.joblib"
    if not path.exists():
        raise HTTPException(503, "Run python train.py first")
    # Only load the artifact produced by the local training script.
    return joblib.load(path)

class Telemetry(BaseModel):
    cpu_pct: float = Field(ge=0,le=100)
    memory_pct: float = Field(ge=0,le=100)
    disk_busy_pct: float = Field(ge=0,le=100)
    network_mbps: float = Field(ge=0)

class ForecastInput(BaseModel):
    cpu_history: list[float] = Field(min_length=6,max_length=6)

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "dashboard.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status":"ok","model_available":(ROOT/"artifacts"/"models.joblib").exists()}

@app.get("/metrics")
def metrics():
    path=ROOT/"artifacts"/"metrics.json"
    if not path.exists():
        raise HTTPException(503,"Run python train.py first")
    return json.loads(path.read_text())

@app.get("/live")
def live():
    # Disk capacity usage is NOT equivalent to disk busy percentage.
    return {"cpu_pct":psutil.cpu_percent(interval=0.2),"memory_pct":psutil.virtual_memory().percent,
            "disk_capacity_used_pct":psutil.disk_usage(str(Path.home())).percent,
            "note":"Live readings are displayed only. Disk capacity is not a disk-busy model feature."}

@app.post("/predict")
def predict(data:Telemetry):
    m=models()
    x=np.array([[getattr(data,k) for k in m["features"]]])
    return {"anomaly_flag":bool(m["isolation_forest"].predict(x)[0]==-1),
        "anomaly_score":float(-m["isolation_forest"].decision_function(x)[0]),
        "synthetic_fault_probability":float(m["random_forest"].predict_proba(x)[0,1]),
        "scope":"Synthetic-data model, not a calibrated real-server failure probability."}

@app.post("/forecast")
def forecast(data:ForecastInput):
    if not all(np.isfinite(v) and 0<=v<=100 for v in data.cpu_history):
        raise HTTPException(422,"CPU history must contain six finite percentages between 0 and 100")
    result=models()["forecast"].predict(np.array([data.cpu_history]))[0]
    return {"next_cpu_pct":float(np.clip(result,0,100)),"horizon":"one synthetic minute"}

class RealForecastInput(BaseModel):
    cpu_history: list[float] = Field(min_length=12,max_length=12)

class DriftInput(BaseModel):
    cpu_window: list[float] = Field(min_length=30,max_length=5000)

@app.get("/real-metrics")
def real_metrics():
    path=ROOT/"artifacts"/"real_metrics.json"
    if not path.exists():
        raise HTTPException(503,"Run python real_forecast.py first")
    return json.loads(path.read_text())

@app.post("/real-forecast")
def real_forecast(data:RealForecastInput):
    if not all(np.isfinite(v) and 0<=v<=100 for v in data.cpu_history):
        raise HTTPException(422,"Provide twelve valid CPU percentages")
    if not (ROOT/"artifacts"/"cpu_lstm.pt").exists():
        raise HTTPException(503,"Run python real_forecast.py first")
    from real_forecast import predict_cpu
    import time
    start=time.perf_counter()
    value=predict_cpu(data.cpu_history)
    return {"next_cpu_pct":value,"horizon_minutes":5,"elapsed_ms":round((time.perf_counter()-start)*1000,2),
            "scope":"Historical AWS CPU trace forecast; not a failure probability."}

@app.post("/drift")
def drift(data:DriftInput):
    if not all(np.isfinite(v) and 0<=v<=100 for v in data.cpu_window):
        raise HTTPException(422,"Provide valid CPU percentages")
    path=ROOT/"artifacts"/"cpu_reference.npy"
    if not path.exists():
        raise HTTPException(503,"Run python real_forecast.py first")
    from drift import compare
    return compare(np.load(path,allow_pickle=False),data.cpu_window)

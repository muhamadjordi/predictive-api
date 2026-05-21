from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

app = FastAPI(title="Boiler Health Trend Forecast API")

model_7d  = joblib.load("model_7d.pkl")
model_14d = joblib.load("model_14d.pkl")
FEATURES  = joblib.load("features.pkl")

# ── Load historical snapshots into memory at startup ──────────────────────────
_df_raw = pd.read_csv("boiler_snapshots.csv")
_df_raw['CriticalCount'] = _df_raw['CriticalCount'].fillna(0)
_df_raw['BadCount']      = _df_raw['BadCount'].fillna(0)
_df_raw['StartPeriod']   = pd.to_datetime(_df_raw['StartPeriod'], utc=True)

HISTORY = (
    _df_raw[_df_raw['SnapshotType'] == 'Daily']
    .sort_values(['Boiler', 'StartPeriod'])
    .reset_index(drop=True)
)
KNOWN_BOILERS = sorted(HISTORY['Boiler'].unique().tolist())
print(f"Loaded {len(HISTORY):,} daily snapshots for boilers: {KNOWN_BOILERS}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def classify_status(score: float) -> str:
    if score >= 80: return "Healthy"
    if score >= 50: return "Warning"
    return "Critical"

def trend_label(slope: float) -> str:
    if slope >  0.2: return "Improving"
    if slope < -0.2: return "Declining"
    return "Stable"

def compute_slope(scores: list) -> float:
    if len(scores) < 2:
        return 0.0
    y = np.array(scores, dtype=float)
    x = np.arange(len(y))
    return float(np.polyfit(x, y, 1)[0])

def build_features_from_scores(scores: list, current: dict) -> pd.DataFrame:
    """Compute all lag/rolling/trend features from scores list + current snapshot."""

    def lag(n):
        return scores[-n] if len(scores) >= n else scores[0]

    def rolling_avg(n):
        window = scores[-n:] if len(scores) >= n else scores
        return float(np.mean(window))

    def rolling_min(n):
        window = scores[-n:] if len(scores) >= n else scores
        return float(np.min(window))

    def rolling_std(n):
        window = scores[-n:] if len(scores) >= n else scores
        return float(np.std(window)) if len(window) > 1 else 0.0

    tr = current['total_readings'] + 1

    row = {
        'score_lag1':      lag(1),
        'score_lag3':      lag(3),
        'score_lag7':      lag(7),
        'score_lag14':     lag(14),
        'rolling_7d_avg':  rolling_avg(7),
        'rolling_14d_avg': rolling_avg(14),
        'rolling_30d_avg': rolling_avg(30),
        'rolling_7d_min':  rolling_min(7),
        'rolling_14d_min': rolling_min(14),
        'rolling_30d_min': rolling_min(30),
        'rolling_7d_std':  rolling_std(7),
        'rolling_14d_std': rolling_std(14),
        'rolling_30d_std': rolling_std(30),
        'trend_7d':        compute_slope(scores[-7:]),
        'AvgTemperature':  current['avg_temperature'],
        'MaxTemperature':  current['max_temperature'],
        'AvgPressure':     current['avg_pressure'],
        'MaxPressure':     current['max_pressure'],
        'AvgFlowRate':     current['avg_flow_rate'],
        'MaxFlowRate':     current['max_flow_rate'],
        'alert_rate':      current['alert_count']    / tr,
        'critical_rate':   current['critical_count'] / tr,
        'temp_spread':     current['max_temperature'] - current['avg_temperature'],
        'TotalReadings':   current['total_readings'],
        'month':           current['month'],
        'weekday':         current['weekday'],
    }
    return pd.DataFrame([row])[FEATURES]

# ── Request / Response models ─────────────────────────────────────────────────
class BoilerInput(BaseModel):
    boiler_id:       str    # must match a known boiler name
    snapshot_date:   str    # "YYYY-MM-DD"
    avg_temperature: float
    max_temperature: float
    avg_pressure:    float
    max_pressure:    float
    avg_flow_rate:   float
    max_flow_rate:   float
    alert_count:     int
    critical_count:  int
    total_readings:  int
    current_score:   float  # today's health score

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Boiler Health Trend Forecast API is running",
        "boilers": KNOWN_BOILERS,
    }

@app.get("/health")
def health():
    return {"status": "ok", "loaded_snapshots": len(HISTORY)}

@app.get("/boilers")
def list_boilers():
    return {"boilers": KNOWN_BOILERS}

@app.post("/predict")
def predict(data: BoilerInput):
    # Validate boiler
    if data.boiler_id not in KNOWN_BOILERS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown boiler '{data.boiler_id}'. Known boilers: {KNOWN_BOILERS}"
        )

    # Parse date
    try:
        snap_date = pd.Timestamp(data.snapshot_date, tz='UTC')
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid snapshot_date. Use YYYY-MM-DD format.")

    # Get this boiler's history BEFORE the snapshot date
    boiler_history = HISTORY[
        (HISTORY['Boiler'] == data.boiler_id) &
        (HISTORY['StartPeriod'] < snap_date)
    ].tail(30)  # last 30 days is enough

    if len(boiler_history) < 7:
        raise HTTPException(
            status_code=422,
            detail=f"Not enough history for '{data.boiler_id}' before {data.snapshot_date}. Need at least 7 days."
        )

    current = data.dict()
    current['month']   = snap_date.month
    current['weekday'] = snap_date.weekday()

    # Include current_score in the window so simulated scores affect trend
    scores_with_current = boiler_history['HealthScore'].tolist() + [data.current_score]

    df_input = build_features_from_scores(scores_with_current, current)

    score_7d  = float(np.clip(model_7d.predict(df_input)[0],  0, 100))
    score_14d = float(np.clip(model_14d.predict(df_input)[0], 0, 100))

    slope = compute_slope(scores_with_current[-7:])
    if slope < -0.01 and data.current_score > 80:
        days_to_warning = int((data.current_score - 80) / abs(slope))
    else:
        days_to_warning = None

    return {
        "boiler_id":      data.boiler_id,
        "snapshot_date":  data.snapshot_date,
        "current_score":  round(data.current_score, 1),
        "current_status": classify_status(data.current_score),
        "forecast_7d": {
            "predicted_score":  round(score_7d, 1),
            "predicted_status": classify_status(score_7d),
        },
        "forecast_14d": {
            "predicted_score":  round(score_14d, 1),
            "predicted_status": classify_status(score_14d),
        },
        "trend": {
            "direction":       trend_label(slope),
            "slope_per_day":   round(slope, 4),
            "days_to_warning": days_to_warning,
        },
    }

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("boiler_snapshots.csv")
df['CriticalCount'] = df['CriticalCount'].fillna(0)
df['BadCount']      = df['BadCount'].fillna(0)
df['StartPeriod']   = pd.to_datetime(df['StartPeriod'], utc=True)

daily = df[df['SnapshotType'] == 'Daily'].copy()
daily = daily.sort_values(['Boiler', 'StartPeriod']).reset_index(drop=True)

# Lag features
for lag in [1, 3, 7, 14]:
    daily[f'score_lag{lag}'] = daily.groupby('Boiler')['HealthScore'].shift(lag)

# Rolling stats
for w in [7, 14, 30]:
    daily[f'rolling_{w}d_avg'] = daily.groupby('Boiler')['HealthScore'].transform(
        lambda x: x.shift(1).rolling(w).mean())
    daily[f'rolling_{w}d_min'] = daily.groupby('Boiler')['HealthScore'].transform(
        lambda x: x.shift(1).rolling(w).min())
    daily[f'rolling_{w}d_std'] = daily.groupby('Boiler')['HealthScore'].transform(
        lambda x: x.shift(1).rolling(w).std())

# 7-day trend slope
def rolling_slope(series, window=7):
    result = pd.Series(index=series.index, dtype=float)
    arr = series.values
    for i in range(window, len(arr)):
        y = arr[i-window:i]
        result.iloc[i] = np.polyfit(np.arange(window), y, 1)[0]
    return result

daily['trend_7d'] = daily.groupby('Boiler')['HealthScore'].transform(rolling_slope)

# Sensor-derived features
daily['alert_rate']    = daily['AlertCount']    / (daily['TotalReadings'] + 1)
daily['critical_rate'] = daily['CriticalCount'] / (daily['TotalReadings'] + 1)
daily['temp_spread']   = daily['MaxTemperature'] - daily['AvgTemperature']
daily['month']         = daily['StartPeriod'].dt.month
daily['weekday']       = daily['StartPeriod'].dt.weekday

# Forecast targets
daily['target_7d']  = daily.groupby('Boiler')['HealthScore'].shift(-7)
daily['target_14d'] = daily.groupby('Boiler')['HealthScore'].shift(-14)

FEATURES = [
    'score_lag1', 'score_lag3', 'score_lag7', 'score_lag14',
    'rolling_7d_avg',  'rolling_14d_avg',  'rolling_30d_avg',
    'rolling_7d_min',  'rolling_14d_min',  'rolling_30d_min',
    'rolling_7d_std',  'rolling_14d_std',  'rolling_30d_std',
    'trend_7d',
    'AvgTemperature',  'MaxTemperature',
    'AvgPressure',     'MaxPressure',
    'AvgFlowRate',     'MaxFlowRate',
    'alert_rate',      'critical_rate',
    'temp_spread',     'TotalReadings',
    'month',           'weekday',
]

ready = daily.dropna(subset=FEATURES + ['target_7d', 'target_14d'])
X = ready[FEATURES]

def classify_status(score):
    if score >= 80: return 'Healthy'
    if score >= 50: return 'Warning'
    return 'Critical'

# Train 7-day model
model_7d = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
model_7d.fit(X, ready['target_7d'])
print(f"7-day model trained  | rows: {len(ready):,}")

# Train 14-day model
model_14d = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
model_14d.fit(X, ready['target_14d'])
print(f"14-day model trained | rows: {len(ready):,}")

joblib.dump(model_7d,  "model_7d.pkl")
joblib.dump(model_14d, "model_14d.pkl")
joblib.dump(FEATURES,  "features.pkl")

print("\nSaved: model_7d.pkl, model_14d.pkl, features.pkl")

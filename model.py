"""
model.py
--------
Feature engineering, training, and next-day forecasting for the air
quality predictor. Target: PM2.5 (µg/m3), the pollutant most
commonly used for daily AQI reporting. Swap TARGET below to predict
a different pollutant (e.g. "ozone").

Approach: gradient-boosted trees on lag + rolling + weather + calendar
features. Not fancy, but it's a solid, explainable baseline that beats
"tomorrow = today" on most city-pollutant combinations, and it trains
in under a second on a couple months of hourly data.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

TARGET = "pm2_5"
LAGS = [1, 2, 3, 6, 12, 24, 48]
ROLL_WINDOWS = [6, 24]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)

    for lag in LAGS:
        df[f"{TARGET}_lag{lag}"] = df[TARGET].shift(lag)
    for w in ROLL_WINDOWS:
        df[f"{TARGET}_roll{w}"] = df[TARGET].shift(1).rolling(w).mean()

    df["hour"] = df["time"].dt.hour
    df["dow"] = df["time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    return df


def feature_columns(df: pd.DataFrame):
    lag_cols = [c for c in df.columns if c.startswith(f"{TARGET}_lag") or c.startswith(f"{TARGET}_roll")]
    weather_cols = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                     "wind_direction_10m", "surface_pressure", "precipitation"]
    calendar_cols = ["hour_sin", "hour_cos", "dow"]
    return lag_cols + weather_cols + calendar_cols


def train_model(df: pd.DataFrame):
    """
    Trains on rows where the target (actual measured/modeled PM2.5) is known
    -- i.e. the historical part of the dataset, not the forecast horizon.
    Open-Meteo's air-quality forecast rows still have a 'pm2_5' value
    (its own model's prediction), so we only train on rows strictly
    before 'now' to avoid leaking the forecast into training.
    """
    now = pd.Timestamp.now(tz=df["time"].dt.tz) if df["time"].dt.tz else pd.Timestamp.now()
    feat = engineer_features(df)
    train_df = feat[feat["time"] <= now].dropna(subset=feature_columns(feat) + [TARGET])

    if len(train_df) < 50:
        raise ValueError("Not enough historical rows to train on (need at least ~50 hourly rows). "
                          "Try increasing --days when fetching data.")

    cols = feature_columns(train_df)
    X, y = train_df[cols], train_df[TARGET]

    split = int(len(X) * 0.85)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, val_pred)
    naive_mae = mean_absolute_error(y_val, X_val[f"{TARGET}_lag24"])  # "same time yesterday" baseline

    metrics = {"mae": mae, "naive_mae": naive_mae, "n_train": len(X_train), "n_val": len(X_val)}
    return model, feat, cols, metrics


def forecast(model, feat: pd.DataFrame, cols, hours_ahead=24):
    """
    Iteratively forecasts forward hour by hour, feeding each prediction
    back in as a lag feature for the next step (since future lag_1,
    lag_2... depend on predictions we haven't made yet).
    """
    now = pd.Timestamp.now(tz=feat["time"].dt.tz) if feat["time"].dt.tz else pd.Timestamp.now()
    work = feat.copy()
    future_idx = work.index[work["time"] > now][:hours_ahead]

    preds = []
    for idx in future_idx:
        row = work.loc[[idx], cols]
        if row.isna().any(axis=None):
            # not enough lag history yet (shouldn't usually happen once primed)
            continue
        pred = model.predict(row)[0]
        preds.append((work.loc[idx, "time"], max(pred, 0.0)))

        # feed the prediction back into subsequent lag/rolling features
        work.loc[idx, TARGET] = pred
        future_positions = [i for i in work.index if i > idx]
        for lag in LAGS:
            target_rows = [i for i in future_positions if i - lag == idx]
            for t in target_rows:
                work.loc[t, f"{TARGET}_lag{lag}"] = pred

    return pd.DataFrame(preds, columns=["time", f"{TARGET}_forecast"])


def aqi_category(pm25: float) -> str:
    """US EPA-style PM2.5 breakpoints (simplified) for a human-readable label."""
    if pm25 <= 12.0:
        return "Good"
    if pm25 <= 35.4:
        return "Moderate"
    if pm25 <= 55.4:
        return "Unhealthy for Sensitive Groups"
    if pm25 <= 150.4:
        return "Unhealthy"
    if pm25 <= 250.4:
        return "Very Unhealthy"
    return "Hazardous"

"""
fetch_data.py
--------------
Pulls historical + forecast air quality and weather data for a city,
using free, keyless APIs from Open-Meteo:

  - Geocoding:      https://geocoding-api.open-meteo.com/v1/search
  - Air quality:    https://air-quality-api.open-meteo.com/v1/air-quality
  - Weather:        https://api.open-meteo.com/v1/forecast

Open-Meteo's air-quality endpoint gives the same kind of hourly
pollutant data as OpenAQ (PM2.5, PM10, NO2, O3, SO2, CO) but needs no
API key and covers the whole globe via the CAMS reanalysis/forecast
model, so it's the simplest free source to build this on. If you'd
rather pull real station measurements from OpenAQ instead, see the
"Using OpenAQ instead" note at the bottom of this file.

Usage:
    python fetch_data.py "Ghent" --days 60 --out data.csv
"""
import argparse
import sys
import requests
import pandas as pd

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

POLLUTANTS = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "sulphur_dioxide", "carbon_monoxide"]
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                "wind_direction_10m", "surface_pressure", "precipitation"]


def geocode(city: str):
    r = requests.get(GEOCODE_URL, params={"name": city, "count": 1}, timeout=20)
    r.raise_for_status()
    results = r.json().get("results")
    if not results:
        raise ValueError(f"Could not find a location for '{city}'")
    top = results[0]
    return top["latitude"], top["longitude"], top.get("name", city), top.get("country", "")


def fetch_air_quality(lat, lon, past_days=60, forecast_days=4):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(POLLUTANTS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "auto",
    }
    r = requests.get(AIR_QUALITY_URL, params=params, timeout=30)
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def fetch_weather(lat, lon, past_days=60, forecast_days=4):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(WEATHER_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "auto",
    }
    r = requests.get(WEATHER_URL, params=params, timeout=30)
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def build_dataset(city: str, past_days=60, forecast_days=4):
    lat, lon, name, country = geocode(city)
    aq = fetch_air_quality(lat, lon, past_days, forecast_days)
    wx = fetch_weather(lat, lon, past_days, forecast_days)
    df = pd.merge(aq, wx, on="time", how="inner")
    df = df.sort_values("time").reset_index(drop=True)
    df.attrs["city"] = name
    df.attrs["country"] = country
    df.attrs["lat"] = lat
    df.attrs["lon"] = lon
    return df


def main():
    ap = argparse.ArgumentParser(description="Fetch air quality + weather data for a city")
    ap.add_argument("city", help="City name, e.g. 'Ghent' or 'Ghent, Belgium'")
    ap.add_argument("--days", type=int, default=60, help="Days of history to pull (max 92)")
    ap.add_argument("--forecast-days", type=int, default=4, help="Days of forecast to pull (max 7)")
    ap.add_argument("--out", default="data.csv", help="Output CSV path")
    args = ap.parse_args()

    print(f"Looking up '{args.city}'...")
    df = build_dataset(args.city, args.days, args.forecast_days)
    print(f"Found: {df.attrs['city']}, {df.attrs['country']} "
          f"({df.attrs['lat']:.3f}, {df.attrs['lon']:.3f})")
    print(f"Rows: {len(df)}  |  Columns: {list(df.columns)}")
    df.to_csv(args.out, index=False)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------
# Using OpenAQ instead (real ground-station measurements, needs a free API key
# from https://explore.openaq.org/register):
#
#   import requests
#   headers = {"X-API-Key": "YOUR_KEY"}
#   r = requests.get("https://api.openaq.org/v3/locations",
#                     params={"coordinates": f"{lat},{lon}", "radius": 25000},
#                     headers=headers)
#   # then pull measurements per location/sensor from
#   # https://api.openaq.org/v3/sensors/{sensor_id}/measurements
#
# OpenAQ only has data where there's a physical monitoring station nearby,
# so coverage is patchy; Open-Meteo's modeled data fills gaps everywhere.
# -----------------------------------------------------------------------

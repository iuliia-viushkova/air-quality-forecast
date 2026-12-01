"""
main.py
-------
End-to-end: fetch data for a city -> engineer features -> train model
-> forecast next 24-48h -> render dashboard.html.

Usage:
    python main.py "Ghent"
    python main.py "Rhodes, Greece" --days 90 --forecast-hours 48
"""
import argparse
from fetch_data import build_dataset
from model import train_model, forecast, aqi_category
from dashboard import build_dashboard
import sys
sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Air quality next-day predictor + dashboard")
    ap.add_argument("city", help="City name, e.g. 'Ghent'")
    ap.add_argument("--days", type=int, default=60, help="Days of history to train on (max 92)")
    ap.add_argument("--forecast-hours", type=int, default=24, help="Hours ahead to forecast")
    ap.add_argument("--out", default="dashboard.html", help="Output dashboard path")
    args = ap.parse_args()

    print(f"Fetching data for '{args.city}'...")
    forecast_days = max(2, (args.forecast_hours // 24) + 2)
    df = build_dataset(args.city, past_days=args.days, forecast_days=forecast_days)
    print(f"  -> {df.attrs['city']}, {df.attrs['country']}  ({len(df)} hourly rows)")

    print("Training model...")
    model, feat, cols, metrics = train_model(df)
    print(f"  -> MAE: {metrics['mae']:.2f} µg/m3  (naive baseline: {metrics['naive_mae']:.2f} µg/m3)")
    print(f"  -> trained on {metrics['n_train']} rows, validated on {metrics['n_val']} rows")

    print(f"Forecasting next {args.forecast_hours}h...")
    fc = forecast(model, feat, cols, hours_ahead=args.forecast_hours)
    if fc.empty:
        raise SystemExit("No forecast produced -- check that --forecast-hours fits within the "
                          "fetched forecast window (forecast_days).")
    peak_row = fc.loc[fc.iloc[:, -1].idxmax()]
    print(f"  -> peak PM2.5: {peak_row.iloc[-1]:.1f} µg/m3 at {peak_row['time']} "
          f"({aqi_category(peak_row.iloc[-1])})")

    print("Building dashboard...")
    out = build_dashboard(df, fc, metrics, df.attrs["city"], out_path=args.out)
    print(f"Done! Open {out} in a browser.")


if __name__ == "__main__":
    main()

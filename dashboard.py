"""
dashboard.py
------------
Renders a single self-contained HTML file: historical PM2.5 (last 7
days) plus the next-day forecast, with an AQI-style color band and a
summary card. Uses Chart.js from a CDN; everything else is inline so
the file works by itself (just open it in a browser, or host it
anywhere -- a shared folder, GitHub Pages, etc.) -- "friends can check
it" by opening the file or whatever link you put it behind.
"""
import json
import pandas as pd
from model import aqi_category, TARGET

CATEGORY_COLOR = {
    "Good": "#247f27",
    "Moderate": "#e8f40c",
    "Unhealthy for Sensitive Groups": "#dc7a03",
    "Unhealthy": "#ff0400",
    "Very Unhealthy": "#7C0533",
    "Hazardous": "#000000",
}

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Air Quality Forecast — {city}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #f7f8fa; --card: #ffffff; --text: #1a1d23; --muted: #666b75; --border: #e3e5e8;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{ --bg: #15171b; --card: #1e2126; --text: #eef0f2; --muted: #9aa0aa; --border: #2b2f36; }}
  }}
  :root[data-theme="dark"] {{ --bg: #15171b; --card: #1e2126; --text: #eef0f2; --muted: #9aa0aa; --border: #2b2f36; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: env(safe-area-inset-top,0px) 16px env(safe-area-inset-bottom,0px);
  }}
  .wrap {{ max-width: 900px; margin: 0 auto; padding: 24px 0 48px; }}
  h1 {{ font-size: 1.4rem; margin: 0 0 4px; }}
  .sub {{ color: var(--muted); margin: 0 0 24px; font-size: 0.9rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .card .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .value {{ font-size: 1.6rem; font-weight: 600; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; color: #111; margin-top: 6px; }}
  .chart-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; overflow-x: auto; }}
  canvas {{ max-width: 100%; }}
  .footer {{ color: var(--muted); font-size: 0.78rem; margin-top: 20px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; font-size: 0.78rem; color: var(--muted); }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🌫️ Air Quality Forecast — {city}</h1>
  <p class="sub">PM2.5, last 7 days observed + next {forecast_hours}h forecast · generated {generated_at}</p>

  <div class="cards">
    <div class="card">
      <div class="label">Current PM2.5</div>
      <div class="value">{current_pm25:.1f} µg/m³</div>
      <span class="badge" style="background:{current_color}">{current_category}</span>
    </div>
    <div class="card">
      <div class="label">Tomorrow's peak</div>
      <div class="value">{tomorrow_peak:.1f} µg/m³</div>
      <span class="badge" style="background:{tomorrow_color}">{tomorrow_category}</span>
    </div>
    <div class="card">
      <div class="label">Model accuracy (MAE)</div>
      <div class="value">{mae:.1f} µg/m³</div>
      <div class="label" style="margin-top:4px">vs. naive "same hour yesterday": {naive_mae:.1f}</div>
    </div>
  </div>
  
  <div class="legend">
    <span><span class="dot" style="background:#247f27"></span>Good (&le;12 µg/m³)</span>
    <span><span class="dot" style="background:#e8f40c"></span>Moderate (&le;35.4 µg/m³)</span>
    <span><span class="dot" style="background:#dc7a03"></span>Unhealthy for Sensitive Groups (&le;55.4 µg/m³)</span>
    <span><span class="dot" style="background:#ff0400"></span>Unhealthy (&le;150.4 µg/m³)</span>
    <span><span class="dot" style="background:#7C0533"></span>Very Unhealthy (&le;250.4 µg/m³)</span>
    <span><span class="dot" style="background:#000000"></span>Hazardous (>250.4 µg/m³)</span>
  </div>
  
  <div class="chart-card">
    <canvas id="chart" height="110"></canvas>
  </div>

  <p class="footer">
    Data: Open-Meteo Air Quality &amp; Weather APIs (CAMS model). Forecast: gradient-boosted trees
    trained on lag/rolling PM2.5 features + weather, trained fresh each run. Trained on
    {n_train} hourly observations, validated on {n_val}. For planning only — not a substitute
    for official air quality alerts. Author - Iuliia Viushkova.
  </p>
</div>

<script>
const labels = {labels_json};
const observed = {observed_json};
const forecastData = {forecast_json};
const nowIndex = {now_index};

new Chart(document.getElementById('chart'), {{
  type: 'line',
  data: {{
    labels: labels,
    datasets: [
      {{
        label: 'Observed PM2.5',
        data: observed,
        borderColor: '#3b82f6',
        backgroundColor: 'rgba(59,130,246,0.08)',
        fill: true,
        pointRadius: 0,
        tension: 0.25,
        spanGaps: true,
      }},
      {{
        label: 'Forecast PM2.5',
        data: forecastData,
        borderColor: '#f97316',
        borderDash: [6,4],
        backgroundColor: 'rgba(249,115,22,0.08)',
        fill: true,
        pointRadius: 0,
        tension: 0.25,
        spanGaps: true,
      }}
    ]
  }},
  options: {{
    responsive: true,
    interaction: {{ mode: 'index', intersect: false }},
    plugins: {{
      legend: {{ position: 'top' }},
      tooltip: {{ callbacks: {{ label: (ctx) => ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(1) + ' µg/m³' }} }}
    }},
    scales: {{
      x: {{ ticks: {{ maxTicksLimit: 12, autoSkip: true }} }},
      y: {{ title: {{ display: true, text: 'PM2.5 (µg/m³)' }}, beginAtZero: true }}
    }}
  }}
}});
</script>
</body>
</html>
"""


def build_dashboard(df_history: pd.DataFrame, forecast_df: pd.DataFrame, metrics: dict,
                     city: str, out_path: str = "dashboard.html"):
    now = pd.Timestamp.now(tz=df_history["time"].dt.tz) if df_history["time"].dt.tz else pd.Timestamp.now()

    hist = df_history[(df_history["time"] <= now) & (df_history["time"] >= now - pd.Timedelta(days=7))]
    hist_labels = hist["time"].dt.strftime("%a %H:%M").tolist()
    hist_values = hist[TARGET].round(1).tolist()

    fc_labels = forecast_df["time"].dt.strftime("%a %H:%M").tolist()
    fc_col = forecast_df.columns[-1]
    fc_values = forecast_df[fc_col].round(1).tolist()

    # bridge point so the forecast line connects to the observed line
    labels = hist_labels + fc_labels
    observed = hist_values + [None] * len(fc_values)
    forecast_series = [None] * (len(hist_values) - 1) + [hist_values[-1]] + fc_values if hist_values else [None] * len(fc_values)

    current_pm25 = hist_values[-1] if hist_values else forecast_df[fc_col].iloc[0]
    tomorrow_peak = max(fc_values) if fc_values else current_pm25

    html = TEMPLATE.format(
        city=city,
        forecast_hours=len(fc_values),
        generated_at=now.strftime("%Y-%m-%d %H:%M"),
        current_pm25=current_pm25,
        current_category=aqi_category(current_pm25),
        current_color=CATEGORY_COLOR[aqi_category(current_pm25)],
        tomorrow_peak=tomorrow_peak,
        tomorrow_category=aqi_category(tomorrow_peak),
        tomorrow_color=CATEGORY_COLOR[aqi_category(tomorrow_peak)],
        mae=metrics["mae"],
        naive_mae=metrics["naive_mae"],
        n_train=metrics["n_train"],
        n_val=metrics["n_val"],
        labels_json=json.dumps(labels),
        observed_json=json.dumps(observed),
        forecast_json=json.dumps(forecast_series),
        now_index=len(hist_values),
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    return out_path

"""Count distinct Open-Meteo wind series across the 54 weather locations,
restricted to the development era (<= 2026-06-07 19:00 local) so that no
test-period weather is read."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[4]
W = ROOT / "data" / "raw" / "weather"
start, end = pd.Timestamp("2025-11-26 15:00"), pd.Timestamp("2026-06-07 19:00")
series = {}
for d in sorted(W.iterdir()):
    parts = []
    for f in sorted(d.glob("*_2025.csv")) + sorted(d.glob("*_2026.csv")):
        df = pd.read_csv(f, usecols=["timestamp", "wind_speed", "wind_direction"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        parts.append(df[(df.timestamp >= start) & (df.timestamp <= end)])
    s = pd.concat(parts).set_index("timestamp").sort_index()
    series[d.name] = tuple(map(tuple, s[["wind_speed", "wind_direction"]].round(3).to_numpy()))
groups = {}
for name, key in series.items():
    groups.setdefault(key, []).append(name)
print(f"weather locations: {len(series)}; distinct dev-era wind series: {len(groups)}")
print("group sizes:", sorted((len(g) for g in groups.values()), reverse=True))

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

kaggle_path = Path("/kaggle/input/datasets/rohanrao/air-quality-data-in-india")  #[cite: 3, 10]
mac_path = Path.home() / "Documents" / "archive"  #[cite: 9]

if kaggle_path.exists():
    data_dir = kaggle_path
    out_dir = Path("/kaggle/working/outputs")  #[cite: 3, 10]
elif mac_path.exists():
    data_dir = mac_path
    out_dir = Path("outputs")
else:
    raise FileNotFoundError(f"Dataset folder not found in {kaggle_path} or {mac_path}")

out_dir.mkdir(parents=True, exist_ok=True)

pollutant_cols = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"
]

breakpoints = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, 380, 401, 500)],
    "PM10":  [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, 510, 401, 500)],
    "NO2":   [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, 520, 401, 500)],
    "SO2":   [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2400, 401, 500)],
    "CO":    [(0, 1.0, 0, 50), (1.0, 2.0, 51, 100), (2.0, 10.0, 101, 200), (10.0, 17.0, 201, 300), (17.0, 34.0, 301, 400), (34.0, 51.0, 401, 500)],
    "O3":    [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)],
    "NH3":   [(0, 200, 0, 50), (200, 400, 51, 100), (400, 800, 101, 200), (800, 1200, 201, 300), (1200, 1800, 301, 400), (1800, 2400, 401, 500)],
}


def calc_subindex(val, bands):
    if pd.isna(val) or val < 0:
        return np.nan
    for lo_c, hi_c, lo_i, hi_i in bands:
        if val <= hi_c:
            return lo_i + ((hi_i - lo_i) / (hi_c - lo_c)) * (val - lo_c)
    lo_c, hi_c, lo_i, hi_i = bands[-1]
    return hi_i + ((hi_i - lo_i) / (hi_c - lo_c)) * (val - hi_c)


def get_aqi_bucket(aqi):
    if pd.isna(aqi):
        return np.nan
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


df = pd.read_csv(data_dir / "city_day.csv", low_memory=False)  #[cite: 9, 10]
df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

for col in pollutant_cols:
    df[col] = (
        df[col]
        .fillna(df.groupby(["City", "Month"])[col].transform("median"))
        .fillna(df.groupby("City")[col].transform("median"))
        .fillna(df[col].median())
    )

sub_df = pd.DataFrame(index=df.index)
for pol, bands in breakpoints.items():
    sub_df[pol] = df[pol].apply(lambda v: calc_subindex(v, bands))

estimated_aqi = sub_df.max(axis=1).round(0)
df["AQI_Clean"] = (
    df["AQI"]
    .fillna(estimated_aqi)
    .fillna(df.groupby(["City", "Month"])["AQI"].transform("mean"))
    .fillna(df.groupby("City")["AQI"].transform("mean"))
)
df["AQI_Bucket_Clean"] = df["AQI_Clean"].apply(get_aqi_bucket)

print("AQI Category counts:")
print(df["AQI_Bucket_Clean"].value_counts(dropna=True))

city_avg = df.groupby("City")["AQI_Clean"].mean().sort_values(ascending=False)
print("\nTop 10 polluted cities (avg AQI):")
print(city_avg.head(10).round(1))

month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month_avg = df.groupby("Month")["AQI_Clean"].mean().reindex(range(1, 13))
month_avg.index = month_labels
print("\nMost polluted months:")
print(month_avg.sort_values(ascending=False).head(5).round(1))

yearly_city = df.groupby(["City", "Year"])["AQI_Clean"].mean().unstack()
changes = []
for city, row in yearly_city.iterrows():
    s = row.dropna()
    if len(s) >= 2:
        changes.append({
            "City": city,
            "Start_Yr": int(s.index[0]),
            "Start_AQI": round(s.iloc[0], 1),
            "End_Yr": int(s.index[-1]),
            "End_AQI": round(s.iloc[-1], 1),
            "Change": round(s.iloc[-1] - s.iloc[0], 1),
        })

improved_df = pd.DataFrame(changes).sort_values("Change")
print("\nCities with biggest AQI drop:")
print(improved_df.head(8).to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

ax1.plot(month_avg.index, month_avg.values, marker="o")
ax1.set_title("Average AQI by Month")
ax1.set_xlabel("Month")
ax1.set_ylabel("Mean AQI")
ax1.grid(True, alpha=0.4)

top10 = city_avg.head(10).iloc[::-1]
ax2.barh(top10.index, top10.values)
ax2.set_title("Top 10 Cities by Average AQI")
ax2.set_xlabel("Mean AQI")

plt.tight_layout()
plt.savefig(out_dir / "city_month_summary.png", dpi=150)
plt.show()

hr = pd.read_csv(data_dir / "city_hour.csv", low_memory=False)  #[cite: 9, 10]
hr["Datetime"] = pd.to_datetime(hr["Datetime"])
hr["Hour"] = hr["Datetime"].dt.hour
hr["AQI_Clean"] = hr["AQI"].fillna(hr.groupby(["City", "Hour"])["AQI"].transform("mean")).fillna(hr["AQI"].median())

hourly_avg = hr.groupby("Hour")["AQI_Clean"].mean()
plt.figure(figsize=(10, 4))
plt.plot(hourly_avg.index, hourly_avg.values, marker="o")
plt.title("Average AQI by Hour of Day (All Cities)")
plt.xlabel("Hour (0-23)")
plt.ylabel("Mean AQI")
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(out_dir / "hourly_aqi.png", dpi=150)
plt.show()
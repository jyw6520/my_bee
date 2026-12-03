from pathlib import Path
import pandas as pd

def build_training_table(weather_path, flowering_path):
    weather = pd.read_csv(weather_path)
    flowers = pd.read_csv(flowering_path)
    required_w = {"region", "year", "date", "tmean", "humidity"}
    required_f = {"region", "year", "bloom_date"}
    if missing := required_w - set(weather.columns):
        raise ValueError(f"weather.csv 필수 열 누락: {sorted(missing)}")
    if missing := required_f - set(flowers.columns):
        raise ValueError(f"flowering.csv 필수 열 누락: {sorted(missing)}")

    weather["date"] = pd.to_datetime(weather["date"], errors="coerce")
    flowers["bloom_date"] = pd.to_datetime(flowers["bloom_date"], errors="coerce")
    weather = weather.dropna(subset=["date", "tmean", "humidity"])
    weather["year"] = pd.to_numeric(weather["year"], errors="coerce")
    flowers["year"] = pd.to_numeric(flowers["year"], errors="coerce")
    weather = weather.dropna(subset=["year"])
    flowers = flowers.dropna(subset=["year"])
    weather["year"] = weather["year"].astype(int)
    flowers["year"] = flowers["year"].astype(int)

    rows = []
    for row in flowers.itertuples(index=False):
        w = weather[(weather.region.astype(str) == str(row.region)) &
                    (weather.year == int(row.year))]
        w = w[(w.date < row.bloom_date) &
              (w.date >= row.bloom_date - pd.Timedelta(days=60))]
        if len(w) < 20:
            continue
        last30 = w[w.date >= row.bloom_date - pd.Timedelta(days=30)]
        record = {
            "region": str(row.region),
            "year": int(row.year),
            "bloom_doy": int(row.bloom_date.dayofyear),
            "tmean_60d": w.tmean.mean(),
            "tmean_30d": last30.tmean.mean(),
            "humidity_60d": w.humidity.mean(),
           
        }
        if "sunshine" in w.columns and w.sunshine.notna().any():
            record["sunshine_60d"] = w.sunshine.mean()
        rows.append(record)
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("학습 데이터가 없습니다. 지역명, 관측소 매칭, 연도 및 기상자료 기간을 확인하세요.")
    return result

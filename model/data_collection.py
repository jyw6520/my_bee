
"""기상청 ASOS 일자료 API 수집기: 기간을 120일씩 나누어 자동 수집."""

import argparse
import os
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

ENDPOINT = (
    "https://apis.data.go.kr/1360000/"
    "AsosDalyInfoService/getWthrDataList"
)


def chunks(start, end, days=120):
    """시작일부터 종료일까지 지정한 일수 단위로 나눈다."""
    cur = start

    while cur <= end:
        last = min(cur + timedelta(days=days - 1), end)
        yield cur, last
        cur = last + timedelta(days=1)


def extract_items(payload):
    """API 응답에서 관측자료를 추출한다."""
    response = payload.get("response", payload)
    header = response.get("header", {})

    code = str(header.get("resultCode", "00"))

    if code not in ("00", ""):
        raise RuntimeError(
            f"API 오류 {code}: {header.get('resultMsg', '')}"
        )

    body = response.get("body", {})
    items = body.get("items", {})

    if isinstance(items, dict):
        items = items.get("item", [])

    if items is None:
        return []

    return [items] if isinstance(items, dict) else items


def fetch_one_period(session, key, station_id, start, end):
    """특정 관측소의 특정 기간 자료를 수집한다."""
    result = []
    page = 1

    while True:
        params = {
            "serviceKey": key,
            "numOfRows": 999,
            "pageNo": page,
            "dataType": "JSON",
            "dataCd": "ASOS",
            "dateCd": "DAY",
            "startDt": start.strftime("%Y%m%d"),
            "endDt": end.strftime("%Y%m%d"),
            "stnIds": str(station_id),
        }

        r = session.get(
            ENDPOINT,
            params=params,
            timeout=45
        )
        r.raise_for_status()

        try:
            payload = r.json()
        except ValueError:
            raise RuntimeError(
                "JSON 응답이 아닙니다. 인증키 유형과 API 승인 상태를 확인하세요."
            )

        items = extract_items(payload)

        if not items:
            break

        result.extend(items)

        response = payload.get("response", payload)
        body = response.get("body", {})
        total = int(body.get("totalCount", len(result)) or len(result))

        if len(result) >= total or len(items) < 999:
            break

        page += 1
        time.sleep(0.15)

    return result


def collect(stations_file, start_text, end_text, output):
    """전체 관측소의 기상자료를 수집하고 CSV로 저장한다."""

    key = os.getenv("KMA_ASOS_SERVICE_KEY", "").strip()

    if not key or key.startswith("여기에"):
        raise RuntimeError(
            ".env 파일에 KMA_ASOS_SERVICE_KEY를 입력하세요."
        )

    # Encoding 키와 Decoding 키 모두 사용할 수 있도록 처리
    key = unquote(key)

    stations = pd.read_csv(
        stations_file,
        comment="#"
    )

    if not {"region", "station_id"}.issubset(stations.columns):
        raise ValueError(
            "stations.csv에는 region,station_id 열이 필요합니다."
        )

    start = date.fromisoformat(start_text)
    end = date.fromisoformat(end_text)

    if start > end:
        raise ValueError("시작일이 종료일보다 늦습니다.")

    session = requests.Session()
    all_rows = []

    for row in stations.dropna(
        subset=["station_id"]
    ).itertuples(index=False):

        region = str(row.region)
        sid = int(row.station_id)

        print(f"\n[{region} / ASOS {sid}]")

        for a, b in chunks(start, end, 120):

            print(f"  수집 중: {a} ~ {b}")

            try:
                items = fetch_one_period(
                    session, key, sid, a, b
                )

            except RuntimeError as e:

                if "NO_DATA" in str(e):
                    print(
                        f"  자료 없음 - 건너뜀: {a} ~ {b}"
                    )
                    time.sleep(0.2)
                    continue

                raise

            for item in items:
                item["region"] = region
                item["station_id"] = sid

            all_rows.extend(items)

            time.sleep(0.2)

    if not all_rows:
        raise RuntimeError(
            "수집 결과가 없습니다. 관측소 번호, 기간, "
            "인증키 및 API 활용승인을 확인하세요."
        )

    df = pd.DataFrame(all_rows).rename(columns={
        "tm": "date",
        "avgTa": "tmean",
        "maxTa": "tmax",
        "minTa": "tmin",
        "avgRhm": "humidity",
        "sumRn": "precipitation",
        "sumSsHr": "sunshine",
    })

    cols = [
        "region",
        "station_id",
        "date",
        "tmean",
        "tmax",
        "tmin",
        "humidity",
        "precipitation",
        "sunshine",
    ]

    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA

    df = df[cols]

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    for c in cols[3:]:
        df[c] = pd.to_numeric(
            df[c],
            errors="coerce"
        )

    df = (
        df.dropna(subset=["date"])
        .drop_duplicates(["station_id", "date"])
        .sort_values(["station_id", "date"])
    )

    df["year"] = df.date.dt.year

    Path(output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d"
    )

    print(f"\n저장 완료: {len(df):,}행 -> {output}")
    print("기상요소별 결측치:")
    print(df[cols[3:]].isna().sum().to_string())


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--stations",
        default=str(ROOT / "config" / "stations.csv")
    )

    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)

    p.add_argument(
        "--output",
        default=str(ROOT / "data" / "raw" / "weather.csv")
    )

    args = p.parse_args()

    collect(
        args.stations,
        args.start,
        args.end,
        args.output
    )


if __name__ == "__main__":
    main()

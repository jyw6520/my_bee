
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main():
    url = os.getenv("KMA_STN_INFO_URL")

    if not url:
        print(".env에서 KMA_STN_INFO_URL을 찾을 수 없습니다.")
        return

    stations_path = ROOT / "config" / "stations.csv"

    stations = pd.read_csv(stations_path)
    stations["station_id"] = pd.to_numeric(
        stations["station_id"], errors="coerce"
    )

    print("기상청 지점정보 API 요청 중...")

    # 서버 응답이 늦을 경우 최대 3회 시도
    response = None

    for attempt in range(1, 4):
        try:
            print(f"{attempt}/3회 요청 중...")

            response = requests.get(url, timeout=(15, 120))
            response.raise_for_status()
            break

        except requests.exceptions.RequestException as e:
            print(f"요청 실패: {e}")

            if attempt < 3:
                print("10초 후 다시 시도합니다.")
                time.sleep(10)
            else:
                print("API 요청에 실패했습니다.")
                return

    # EUC-KR 응답 해석
    text = response.content.decode("euc-kr", errors="replace")

    rows = []

    pattern = re.compile(
        r"^\s*(\d{1,3})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)"
    )

    for line in text.splitlines():
        match = pattern.match(line)

        if match:
            rows.append({
                "station_id": int(match.group(1)),
                "longitude": float(match.group(2)),
                "latitude": float(match.group(3))
            })

    coordinates = pd.DataFrame(rows)

    if coordinates.empty:
        print("좌표 데이터를 찾지 못했습니다.")
        print(text[:2000])
        return

    # 관측소 번호 기준으로 지역과 좌표 연결
    result = stations.merge(
        coordinates,
        on="station_id",
        how="left"
    )

    output_path = ROOT / "config" / "region_coordinates.csv"

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    matched = result["latitude"].notna().sum()
    missing = result[result["latitude"].isna()]

    print("\n[좌표 데이터 생성 완료]")
    print(f"전체 지역: {len(result)}개")
    print(f"좌표 확인: {matched}개")
    print(f"좌표 누락: {len(missing)}개")
    print(f"저장 위치: {output_path}")

    if not missing.empty:
        print("\n[좌표 누락 지역]")
        print(
            missing[["region", "station_id"]].to_string(index=False)
        )


if __name__ == "__main__":
    main()

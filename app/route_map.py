
from pathlib import Path
from datetime import date, timedelta

import joblib
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt


# 프로젝트 기본 경로
ROOT = Path(__file__).resolve().parents[1]


def recommend_and_plot():

    # 필요한 파일 경로
    model_path = ROOT / "models" / "bloom_model.joblib"
    coordinate_path = ROOT / "config" / "region_coordinates.csv"
    map_path = ROOT / "maps" / "korea_map.geo.json"

    # 파일 존재 여부 확인
    required_files = [
        model_path,
        coordinate_path,
        map_path
    ]

    for path in required_files:
        if not path.exists():
            print(f"파일을 찾을 수 없습니다: {path}")
            return

    print("\n[이동양봉 후보 지역 분석 시작]")

    # 1. 학습된 모델 불러오기
    bundle = joblib.load(model_path)

    profiles = bundle["region_profiles"]
    features = bundle["feature_columns"]

    print(f"모델 학습 지역: {len(profiles)}개")

    # 2. 지역별 좌표 데이터 불러오기
    coordinates = pd.read_csv(coordinate_path)

    coordinates["region"] = (
        coordinates["region"].astype(str).str.strip()
    )

    # 3. 지역별 개화 예상일 계산
    target_year = date.today().year + 1
    results = []

    for region, profile in profiles.items():

        values = {"region": region}
        values.update(profile)

        input_data = pd.DataFrame(
            [values],
            columns=features
        )

        predicted_day = float(
            bundle["pipeline"].predict(input_data)[0]
        )

        # 윤년 여부 확인
        max_day = 366 if (
            target_year % 4 == 0
            and (
                target_year % 100 != 0
                or target_year % 400 == 0
            )
        ) else 365

        day = max(1, min(max_day, round(predicted_day)))

        predicted_date = (
            date(target_year, 1, 1)
            + timedelta(days=day - 1)
        )

        results.append({
            "region": region,
            "predicted_date": predicted_date,
            "day_of_year": day
        })

    # 4. 예상 개화일이 빠른 순서로 정렬
    prediction_df = pd.DataFrame(results)

    prediction_df = prediction_df.sort_values(
        "predicted_date"
    ).reset_index(drop=True)

    prediction_df["rank"] = range(
        1, len(prediction_df) + 1
    )

    # 5. 지역별 좌표 연결
    merged = prediction_df.merge(
        coordinates,
        on="region",
        how="left"
    )

    merged = merged.dropna(
        subset=["longitude", "latitude"]
    )

    if merged.empty:
        print("지도에 표시할 좌표가 없습니다.")
        return

    print(f"좌표 연결 지역: {len(merged)}개")

    # 6. 대한민국 지도 불러오기
    korea = gpd.read_file(map_path)

    # 제공된 지도 좌표는 EPSG:5179 기준
    korea = korea.set_crs(
        epsg=5179,
        allow_override=True
    )

    # 위도·경도 좌표계로 변환
    korea = korea.to_crs(epsg=4326)

    # 7. 지도 출력
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax, info_ax) = plt.subplots(
        1, 2,
        figsize=(15, 11),
        gridspec_kw={"width_ratios": [1.5, 1]}
    )

    # 대한민국 지도
    korea.plot(
        ax=ax,
        color="#F0F2F5",
        edgecolor="#667085",
        linewidth=0.6
    )

    # 추천 지역 위치 표시
    ax.scatter(
        merged["longitude"],
        merged["latitude"],
        s=75,
        color="#E6A23C",
        edgecolors="black",
        linewidths=0.6,
        zorder=5
    )

    # 지도 위 추천 순서 표시
    for _, row in merged.iterrows():

        ax.annotate(
            str(int(row["rank"])),
            (
                row["longitude"],
                row["latitude"]
            ),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold"
        )

    ax.set_title(
        f"{target_year}년 아까시나무 개화 예상 지역",
        fontsize=15,
        pad=15
    )

    ax.set_axis_off()

    # 8. 오른쪽에 추천 순위와 개화일 표시
    info_ax.axis("off")

    info_ax.set_title(
        "[이동양봉 후보 지역 추천]",
        fontsize=14,
        pad=15
    )

    info_text = []

    for _, row in merged.iterrows():

        info_text.append(
            f"{int(row['rank']):2d}위  "
            f"{row['region']}  "
            f"{row['predicted_date'].strftime('%m월 %d일')}"
        )

    info_ax.text(
        0.05,
        0.96,
        "\n".join(info_text),
        transform=info_ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        linespacing=1.8
    )

    fig.suptitle(
        "SMART MOBILE BEEKEEPING GUIDE",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout()

    # 9. 지도 이미지 저장
    output_path = ROOT / "maps" / "recommendation_map.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    # 10. 터미널에 추천 결과 출력
    print("\n[개화 예상일 기준 추천 결과]")
    print("-" * 45)

    for _, row in merged.iterrows():

        print(
            f"{int(row['rank']):2d}위. "
            f"{row['region']:8s} "
            f"{row['predicted_date']}"
        )

    print("-" * 45)

    print(f"지도 표시 지역: {len(merged)}개")
    print(f"지도 저장 위치: {output_path}")

    # 별도 지도 창 열기
    plt.show()


if __name__ == "__main__":
    recommend_and_plot()

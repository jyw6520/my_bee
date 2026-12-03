
from pathlib import Path
import joblib
import pandas as pd
from datetime import date, timedelta

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    model_path = ROOT / "models" / "bloom_model.joblib"

    if not model_path.exists():
        print("먼저 python model/train.py를 실행해 모델을 학습하세요.")
        return None

    return joblib.load(model_path)


def get_region_profile(bundle):
    profiles = bundle.get("region_profiles", {})
    region = input("지역명 입력: ").strip()

    if region not in profiles:
        print(f"\n'{region}' 지역의 학습 데이터가 없습니다.")
        print("사용 가능한 지역:")
        print(", ".join(sorted(profiles.keys())))
        return None, None

    return region, profiles[region]


def bloom():
    bundle = load_model()
    if bundle is None:
        return

    region, profile = get_region_profile(bundle)
    if profile is None:
        return

    features = bundle["feature_columns"]

    values = {"region": region}
    values.update(profile)

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    prediction = float(
        bundle["pipeline"].predict(input_data)[0]
    )

    day = max(1, min(366, round(prediction)))

    # 다음 개화 시즌 연도 기준 날짜 변환
    target_year = date.today().year + 1
    predicted_date = date(
        target_year, 1, 1
    ) + timedelta(days=day - 1)

    print("\n===== 아까시나무 개화 예측 결과 =====")
    print("지역:", region)
    print("예상 개화일:", predicted_date.strftime("%Y년 %m월 %d일"))
    print("연중 예상 개화일:", day, "일")

    print("\n[자동 적용된 과거 기상 특성]")
    for key, value in profile.items():
        print(f"{key}: {value}")

    print("\n※ 과거 관측자료의 평균 특성을 활용한 추정값입니다.")
    print("당해 연도의 실제 기상 상황을 반영한 예측은 아닙니다.")


def environment():
    weather_path = ROOT / "data" / "raw" / "weather.csv"

    if not weather_path.exists():
        print("기상자료 파일을 찾을 수 없습니다.")
        return

    region = input("지역명 입력: ").strip()

    weather = pd.read_csv(weather_path)

    # 지역명 정리
    weather["region"] = (
        weather["region"]
        .astype(str)
        .str.strip()
        .str.strip("'\"")
        .str.strip()
    )

    if region not in weather["region"].unique():
        print(f"\n'{region}' 지역의 기상자료가 없습니다.")
        print("사용 가능한 지역:")
        print(", ".join(sorted(weather["region"].unique())))
        return

    # 날짜 및 기상요소 변환
    weather["date"] = pd.to_datetime(
        weather["date"],
        errors="coerce"
    )

    columns = [
        "tmean",
        "humidity",
        "precipitation",
        "sunshine"
    ]

    for col in columns:
        if col in weather.columns:
            weather[col] = pd.to_numeric(
                weather[col],
                errors="coerce"
            )

    region_data = weather[
        weather["region"] == region
    ].dropna(subset=["date"])

    if region_data.empty:
        print("해당 지역의 관측자료가 없습니다.")
        return

    # 해당 지역의 가장 최근 관측일 확인
    latest_date = region_data["date"].max()
    start_date = latest_date - pd.Timedelta(days=59)

    recent = region_data[
        (region_data["date"] >= start_date) &
        (region_data["date"] <= latest_date)
    ].copy()

    print("\n===== 지역 기상환경 참고 분석 =====")
    print("지역:", region)
    print("분석 기간:",
          start_date.strftime("%Y-%m-%d"),
          "~",
          latest_date.strftime("%Y-%m-%d"))
    print("관측 자료:", len(recent), "일")

    if len(recent) < 20:
        print("관측자료가 부족해 분석 결과의 신뢰도가 낮을 수 있습니다.")

    # 기상요소별 평균
    labels = {
        "tmean": "평균기온",
        "humidity": "평균습도",
        "precipitation": "일평균 강수량",
        "sunshine": "일평균 일조시간"
    }

    units = {
        "tmean": "℃",
        "humidity": "%",
        "precipitation": "mm",
        "sunshine": "시간"
    }

    print("\n[기상요소 분석]")

    for col in columns:
        if col not in recent.columns:
            continue

        value = recent[col].mean()

        if pd.notna(value):
            print(
                f"{labels[col]}: {value:.1f}{units[col]}"
            )
        else:
            print(f"{labels[col]}: 자료 없음")

    # 강수일수
    if "precipitation" in recent.columns:
        rainy_days = (
            recent["precipitation"].fillna(0) > 0
        ).sum()

        print("강수일수:", int(rainy_days), "일")

    print("\n※ 기상청 과거 관측자료를 바탕으로 한 참고 분석입니다.")
    print("실시간 날씨나 양봉 적합성을 확정하는 전문 판정은 아닙니다.")


def main():
    while True:
        print("\n===== 스마트 이동양봉 가이드 =====")
        print("1. 아까시나무 개화일 예측")
        print("2. 기상환경 참고 분석")
        print("3. 이동 경로 기능 안내")
        print("0. 종료")

        choice = input("선택: ").strip()

        if choice == "1":
            bloom()

        elif choice == "2":
            environment()

        elif choice == "3":
            print("\n지역별 개화 예측 결과를 활용한 이동 경로 기능입니다.")
            print("현재 이동 경로 기능은 다음 개발 단계에서 구현할 예정입니다.")

        elif choice == "0":
            print("프로그램을 종료합니다.")
            break

        else:
            print("메뉴를 다시 선택하세요.")


if __name__ == "__main__":
    main()

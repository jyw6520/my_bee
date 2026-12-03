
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

    # 지역별 저장된 기상 특성을 자동으로 불러옴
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

    # 다음 개화 시즌 연도 기준 날짜로 변환
    target_year = date.today().year + 1
    predicted_date = date(
        target_year, 1, 1
    ) + timedelta(days=day - 1)

    print("\n===== 아까시나무 개화 예측 결과 =====")
    print("지역:", region)
    print("예상 개화일:", predicted_date.strftime("%Y년 %m월 %d일"))
    print("연중 예상 개화일:", day, "일")

    print("\n[자동 적용된 지역 기상 특성]")
    for key, value in profile.items():
        print(f"{key}: {value}")

    print("\n※ 과거 관측자료를 기반으로 한 예측 참고값입니다.")


def environment():
    bundle = load_model()
    if bundle is None:
        return

    region, profile = get_region_profile(bundle)
    if profile is None:
        return

    print("\n===== 지역 기상환경 참고 분석 =====")
    print("지역:", region)

    tmean = profile.get("tmean_60d")
    humidity = profile.get("humidity_60d")
    sunshine = profile.get("sunshine_60d")

    if tmean is not None:
        print(f"최근 기온 특성(60일 평균): {tmean:.1f}℃")

    if humidity is not None:
        print(f"평균 습도 특성(60일): {humidity:.1f}%")

    if sunshine is not None:
        print(f"평균 일조시간 특성(60일): {sunshine:.1f}시간")

    print("\n※ 과거 기상자료의 평균 특성을 보여주는 참고 분석입니다.")
    print("실시간 기상정보나 양봉 적합성에 대한 전문 판정은 아닙니다.")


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

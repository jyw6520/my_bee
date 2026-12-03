
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV

from preprocessing import build_training_table

ROOT = Path(__file__).resolve().parents[1]


def main():
    # 1. 학습 데이터 생성
    data = build_training_table(
        ROOT / "data/raw/weather.csv",
        ROOT / "data/raw/flowering.csv"
    )

    # 2. 지역명 정리
    # 앞뒤 공백과 불필요한 따옴표 제거
    data["region"] = (
        data["region"]
        .astype(str)
        .str.strip()
        .str.strip("'\"")
        .str.strip()
    )

    # 결과 저장 폴더 생성
    (ROOT / "data/processed").mkdir(exist_ok=True, parents=True)
    (ROOT / "models").mkdir(exist_ok=True, parents=True)

    # 정리된 학습 데이터 저장
    data.to_csv(
        ROOT / "data/processed/training_data.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[학습 데이터 확인]")
    print("학습 데이터 행 수:", len(data))
    print("학습 지역 수:", data["region"].nunique())
    print("학습 지역:", sorted(data["region"].unique()))

    # 3. 연도별 학습 / 검증 / 테스트 데이터 분리
    years = sorted(data.year.unique())

    if len(years) < 4:
        raise ValueError(
            "연도 기준 검증을 위해 최소 4개 연도가 필요합니다."
        )

    test_year = years[-1]
    validation_year = years[-2]

    train = data[data.year < validation_year]
    valid = data[data.year == validation_year]
    test = data[data.year == test_year]

    cat = ["region"]
    num = [
        c for c in data.columns
        if c not in ("region", "year", "bloom_doy")
    ]
    feature_columns = cat + num

    if train.empty or valid.empty or test.empty:
        raise ValueError(
            "학습/검증/테스트 데이터가 부족합니다."
        )

    # 4. 데이터 전처리
    prep = ColumnTransformer([
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ]),
            cat
        ),
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]),
            num
        )
    ])

    # 5. 비교할 회귀 모델 및 하이퍼파라미터
    configs = [
        ("Ridge", Ridge(), {
            "model__alpha": [0.1, 1, 10]
        }),
        ("RandomForest", RandomForestRegressor(random_state=42), {
            "model__n_estimators": [150, 300],
            "model__max_depth": [None, 8],
            "model__min_samples_leaf": [1, 2]
        }),
        ("ExtraTrees", ExtraTreesRegressor(random_state=42), {
            "model__n_estimators": [150, 300],
            "model__max_depth": [None, 8],
            "model__min_samples_leaf": [1, 2]
        }),
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=42), {
            "model__learning_rate": [0.03, 0.08],
            "model__max_iter": [100, 200]
        })
    ]

    best = None
    best_name = None
    best_mae = float("inf")
    comparisons = []

    # 6. 모델별 학습 및 성능 비교
    for name, estimator, grid in configs:
        print(f"\n모델 학습 중: {name}")

        pipe = Pipeline([
            ("preprocess", prep),
            ("model", estimator)
        ])

        search = GridSearchCV(
            pipe,
            grid,
            cv=3,
            scoring="neg_mean_absolute_error",
            n_jobs=-1
        )

        search.fit(
            train[feature_columns],
            train["bloom_doy"]
        )

        pred_valid = search.best_estimator_.predict(
            valid[feature_columns]
        )

        mae = mean_absolute_error(
            valid["bloom_doy"],
            pred_valid
        )

        comparisons.append({
            "model": name,
            "validation_mae_days": float(mae),
            "best_params": search.best_params_
        })

        print(f"{name} 검증 MAE: {mae:.2f}일")

        if mae < best_mae:
            best = search.best_estimator_
            best_name = name
            best_mae = mae

    # 7. 학습 데이터와 검증 데이터를 합쳐 최종 학습
    fit = pd.concat([train, valid])

    best.fit(
        fit[feature_columns],
        fit["bloom_doy"]
    )

    # 8. 테스트 데이터로 최종 성능 확인
    pred = best.predict(test[feature_columns])

    prediction_result = test[
        ["region", "year", "bloom_doy"]
    ].copy()

    prediction_result["predicted_doy"] = pred

    prediction_result["error_days"] = (
        prediction_result["predicted_doy"]
        - prediction_result["bloom_doy"]
    )

    prediction_result["absolute_error_days"] = (
        prediction_result["error_days"].abs()
    )

    prediction_result["predicted_doy"] = (
        prediction_result["predicted_doy"].round(1)
    )

    prediction_result.to_csv(
        ROOT / "data/processed/prediction_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 9. 지역별 평균 기상 특성 생성
    region_profiles = (
        data.groupby("region")[num]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )

    # 10. 모델 평가 지표 저장
    metrics = {
        "selected_model": best_name,
        "test_year": int(test_year),
        "mae_days": float(
            mean_absolute_error(test["bloom_doy"], pred)
        ),
        "rmse_days": float(
            mean_squared_error(test["bloom_doy"], pred) ** 0.5
        ),
        "r2": float(
            r2_score(test["bloom_doy"], pred)
        ) if len(test) >= 2 else None,
        "within_3_days_rate": float(
            (abs(test["bloom_doy"].to_numpy() - pred) <= 3).mean()
        ),
        "comparison": comparisons,
        "note": (
            "회귀 성능은 실제 테스트 결과로 판단하며 "
            "80% 달성을 사전에 보장하지 않습니다."
        )
    }

    # 11. 모델과 지역별 기상정보 함께 저장
    joblib.dump(
        {
            "pipeline": best,
            "feature_columns": feature_columns,
            "region_profiles": region_profiles
        },
        ROOT / "models/bloom_model.joblib"
    )

    # 평가 결과 JSON 저장
    (ROOT / "data/processed/metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # 12. 결과 출력
    print("\n[지역별 실제 개화일 / 예측 개화일 비교]")
    print(prediction_result.to_string(index=False))

    print("\n[모델 평가 결과]")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    print("\n[지역별 기상 특성 저장 완료]")
    print(f"저장된 지역 수: {len(region_profiles)}개")
    print("저장된 지역:", sorted(region_profiles.keys()))


if __name__ == "__main__":
    main()

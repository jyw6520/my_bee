# 스마트 이동양봉 가이드 (깨끗한 초기 프로젝트)

아까시나무 개화일 회귀 예측을 중심으로 이동양봉 의사결정을 돕는 Python CLI 과제 프로젝트입니다.

## 포함된 데이터
`data/raw/flowering.csv`는 사용자가 제공한 계절관측 CSV를 정리한 파일입니다. `region`은 원본 관측 지점명입니다. 원본의 `bloom_date`를 예측 목표로 사용합니다.

## 1. VS Code에서 열기
압축을 푼 `smart_beekeeping` 폴더 자체를 VS Code의 Open Folder로 엽니다.

## 2. 설치
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 3. API 인증키 설정
프로젝트 루트의 `.env.example`을 복사해 `.env`로 이름을 바꾸고, `KMA_ASOS_SERVICE_KEY`에 기상청 ASOS API 일반 인증키를 입력합니다. 키는 GitHub에 올리지 마세요. Decoding 키 사용을 권장합니다.

## 4. 관측소 설정
`config/stations_template.csv`를 복사해 `config/stations.csv`로 이름을 바꿉니다.
```csv
region,station_id
강릉,105
```
위 예시는 형식 설명용입니다. 실제 지점번호는 기상청 공식 ASOS 지점정보를 확인한 뒤 입력해야 합니다. 임의의 관측소 번호를 사용하지 마세요.

## 5. 기상자료 수집
```bash
python model/data_collection.py --start 2015-01-01 --end 2025-12-31
```
수집기는 기간을 120일 이하로 자동 분할해 요청하고 `data/raw/weather.csv`로 저장합니다. 먼저 한 지역·짧은 기간으로 API 연결을 테스트하세요.

## 6. 모델 학습
```bash
python model/train.py
```
실제 데이터가 충분히 확보되어야 학습됩니다. 성능은 MAE, RMSE, R², 3일 이내 예측률로 확인하며 80%를 미리 보장하지 않습니다.

## 7. CLI 실행
```bash
python app/main.py
```

## 주의
- API 승인 상태와 실제 호출 성공은 별개입니다.
- `stations.csv`의 지역명은 `flowering.csv`의 `region` 값과 정확히 일치해야 합니다.
- 식물 관측지와 기상관측소의 거리·고도·운영기간 차이를 확인하고 기록하세요.
- 개화일 이후의 기상자료를 학습 입력에 포함하면 데이터 누수가 발생합니다.
- 초기 환경 분석은 참고 규칙이며 실제 양봉 적합성 판정이 아닙니다.

"""
반도체 증착 두께 예측 모델 학습
================================
실행:  python3 train.py

엑셀 2개를 읽어서 데이터를 합친 뒤 Random Forest 모델을 학습하고
model.pkl 파일로 저장합니다.
"""

import pickle
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ── 경로 설정 ──────────────────────────────────────────────────────────────────
BASE        = Path(__file__).parent
EXCEL_TRACE = BASE / "data" / "3회차_공정설비_1대1대응_Trace_데이터.xlsx"
EXCEL_DATA  = BASE / "data" / "3회차 과제 데이터.xlsx"
MODEL_PATH  = BASE / "model.pkl"

# ── 레시피 목록 (원핫인코딩 컬럼 순서를 고정하기 위해 명시) ───────────────────
RECIPES = [
    "BKM",
    "GAS_UP_1", "GAS_UP_2", "GAS_UP_3", "GAS_UP_4", "GAS_UP_5",
    "GAS_DOWN_1", "GAS_DOWN_2", "GAS_DOWN_3", "GAS_DOWN_4", "GAS_DOWN_5",
    "COMPLEX_1_1", "COMPLEX_1_2", "COMPLEX_1_3", "COMPLEX_1_4", "COMPLEX_1_5",
    "COMPLEX_2_1", "COMPLEX_2_2", "COMPLEX_2_3", "COMPLEX_2_4", "COMPLEX_2_5",
]

# ── 입력(X) / 출력(y) 컬럼 정의 ───────────────────────────────────────────────
# 센서값 5개 + 레시피 원핫인코딩 21개 = 총 26개 피처
SENSOR_FEATURES = [
    "Si2H6_Actual_Mean",       # Si2H6 실제 유량 평균 (sccm)
    "Temp_Actual_Mean",         # 실제 온도 평균 (°C)
    "RF_Forward_Power_Mean",    # RF 전력 평균 (watt)
    "Depo_Duration_s",          # 증착 시간 (sec)
    "Pressure_Actual_Mean",     # 실제 압력 평균 (mTorr)
]
RECIPE_FEATURES = [f"recipe_{r}" for r in RECIPES]   # 원핫인코딩된 레시피 컬럼
FEATURES        = SENSOR_FEATURES + RECIPE_FEATURES   # 모델 입력 전체

POINTS = [f"pt_{i}" for i in range(1, 44)]   # pt_1 ~ pt_43 (출력)


# ── 데이터 로드 ────────────────────────────────────────────────────────────────

def load_trace() -> pd.DataFrame:
    """
    Trace 엑셀에서 웨이퍼별 실제 센서값 + 레시피 이름을 읽어옵니다.
    Wafer_Depo_Summary 시트: 100행 (웨이퍼 1장 = 1행)
    """
    wb = openpyxl.load_workbook(EXCEL_TRACE)
    ws = wb["Wafer_Depo_Summary"]
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df = df.rename(columns={
        "CTC_chA_LotID":    "LOT_ID",
        "CTC_chA_WaferNo":  "WF",
        "chA_VIR_Recipe_Name": "RECIPE",
    })

    # 레시피 이름을 원핫인코딩으로 변환
    # 예) RECIPE=COMPLEX_1_1 → recipe_COMPLEX_1_1=1, 나머지=0
    for r in RECIPES:
        df[f"recipe_{r}"] = (df["RECIPE"] == r).astype(int)

    return df


def load_thickness() -> pd.DataFrame:
    """
    과제 엑셀의 두께 시트에서 43개 측정점 두께값을 읽어옵니다.
    THK1_1_TOP 행만 사용 (상단 측정값 기준)
    """
    wb = openpyxl.load_workbook(EXCEL_DATA)
    ws = wb["두께"]
    records = []
    for row in ws.iter_rows(values_only=True):
        if row[2] != "THK1_1_TOP":
            continue
        d = {"LOT_ID": row[0], "WF": row[1]}
        for i in range(43):
            d[f"pt_{i+1}"] = row[3 + i]
        records.append(d)
    return pd.DataFrame(records)


# ── 메인 ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("모델 학습 시작")
    print("=" * 50)

    # ── STEP 1: 두 엑셀을 LOT_ID + WF 기준으로 합치기 ────────────────────────
    df = pd.merge(load_trace(), load_thickness(), on=["LOT_ID", "WF"])
    print(f"데이터: {len(df)}개 웨이퍼  /  입력 {len(FEATURES)}개  /  출력 {len(POINTS)}개 측정점")
    print(f"  - 센서 피처: {len(SENSOR_FEATURES)}개")
    print(f"  - 레시피 피처: {len(RECIPE_FEATURES)}개 (원핫인코딩)")

    # ── STEP 2: Train / Test 분할 (LOT 기준) ─────────────────────────────────
    # AAD.1 전체를 테스트로 사용 → 한 번도 안 본 LOT에서의 예측 성능 검증
    train = df[df["LOT_ID"] != "AAD.1"]
    test  = df[df["LOT_ID"] == "AAD.1"]

    X_train, y_train = train[FEATURES], train[POINTS]
    X_test,  y_test  = test[FEATURES],  test[POINTS]
    print(f"\nTrain {len(X_train)}개  /  Test {len(X_test)}개")

    # ── STEP 3: Random Forest 학습 ────────────────────────────────────────────
    # 센서값 5개 + 레시피 21개 = 26개 피처로 학습
    # 레시피가 추가되면 같은 센서값이라도 레시피에 따라 다른 두께를 예측할 수 있음
    print("\n모델 학습 중...")
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)
    model.fit(X_train, y_train)

    # ── STEP 4: 테스트 데이터로 채점 ─────────────────────────────────────────
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test.values.flatten(), y_pred.flatten())
    r2  = r2_score(y_test.values.flatten(), y_pred.flatten())
    print(f"Test MAE : {mae:.1f} Å")
    print(f"Test R²  : {r2:.4f}")

    # ── STEP 5: 모델 저장 ─────────────────────────────────────────────────────
    # FEATURES 목록도 함께 저장 → predict.py에서 컬럼 순서를 맞추기 위해
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": FEATURES, "recipes": RECIPES}, f)
    print(f"\n모델 저장 완료: {MODEL_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    main()

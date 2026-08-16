"""
반도체 증착 두께 예측
====================
실행:
    python3 predict.py --recipe BKM --si2h6 194.1 --temp 397.6 --rf 400.5 --time 30 --pressure 2249.2
    python3 predict.py --recipe COMPLEX_2_1 --si2h6 195.0 --temp 300.0 --rf 300.0 --time 35 --pressure 2249.0

레시피 목록:
    BKM
    GAS_UP_1~5 / GAS_DOWN_1~5
    COMPLEX_1_1~5 / COMPLEX_2_1~5
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

# ── 경로 설정 ──────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
MODEL_PATH = BASE / "model.pkl"
EXCEL_DATA = BASE / "data" / "3회차 과제 데이터.xlsx"

# ── 스펙 / 목표 두께 ───────────────────────────────────────────────────────────
TARGET     = 3100.0
SPEC_LOWER = 2800.0
SPEC_UPPER = 3400.0

# ── 레시피 목록 ────────────────────────────────────────────────────────────────
RECIPES = [
    "BKM",
    "GAS_UP_1", "GAS_UP_2", "GAS_UP_3", "GAS_UP_4", "GAS_UP_5",
    "GAS_DOWN_1", "GAS_DOWN_2", "GAS_DOWN_3", "GAS_DOWN_4", "GAS_DOWN_5",
    "COMPLEX_1_1", "COMPLEX_1_2", "COMPLEX_1_3", "COMPLEX_1_4", "COMPLEX_1_5",
    "COMPLEX_2_1", "COMPLEX_2_2", "COMPLEX_2_3", "COMPLEX_2_4", "COMPLEX_2_5",
]

SENSOR_FEATURES = [
    "Si2H6_Actual_Mean",
    "Temp_Actual_Mean",
    "RF_Forward_Power_Mean",
    "Depo_Duration_s",
    "Pressure_Actual_Mean",
]

# 파라미터 추천 시 탐색 범위 (학습 데이터 실측 범위)
FEATURE_RANGES = {
    "Si2H6_Actual_Mean":     (150.0, 230.0),
    "Temp_Actual_Mean":      (290.0, 410.0),
    "RF_Forward_Power_Mean": (280.0, 420.0),
    "Depo_Duration_s":       (25.0,  50.0),
    "Pressure_Actual_Mean":  (2200.0, 2300.0),
}

FEATURE_KO = {
    "Si2H6_Actual_Mean":     "Si2H6 유량 (sccm)",
    "Temp_Actual_Mean":      "온도 (°C)",
    "RF_Forward_Power_Mean": "RF Power (watt)",
    "Depo_Duration_s":       "증착 시간 (sec)",
    "Pressure_Actual_Mean":  "압력 (mTorr)",
}


# ── STEP 1: 모델 로드 ──────────────────────────────────────────────────────────

def load_model():
    if not MODEL_PATH.exists():
        print(f"[오류] 모델 파일이 없습니다: {MODEL_PATH}")
        print("먼저 train.py 를 실행해서 model.pkl 을 생성하세요.")
        sys.exit(1)
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    # 구버전 model.pkl (dict가 아닌 경우) 호환
    if isinstance(data, dict):
        return data["model"], data["features"], data["recipes"]
    else:
        # 구버전: 레시피 피처 없는 모델
        print("[경고] 구버전 model.pkl입니다. train.py를 다시 실행하세요.")
        sys.exit(1)


# ── 웨이퍼 맵용 좌표 로드 ─────────────────────────────────────────────────────

def load_coords() -> dict:
    wb = openpyxl.load_workbook(EXCEL_DATA)
    ws = wb["좌표"]
    coords = {}
    for row in ws.iter_rows(values_only=True):
        if isinstance(row[0], int):
            coords[row[0]] = (row[1], row[2])
    return coords


# ── STEP 2: 입력값 → DataFrame 변환 ───────────────────────────────────────────
# 센서값 5개 + 레시피 원핫인코딩 21개를 합쳐서 모델 입력 형태로 만듦

def build_input(recipe, si2h6, temp, rf, time, pressure, all_features) -> pd.DataFrame:
    row = {
        "Si2H6_Actual_Mean":     si2h6,
        "Temp_Actual_Mean":      temp,
        "RF_Forward_Power_Mean": rf,
        "Depo_Duration_s":       time,
        "Pressure_Actual_Mean":  pressure,
    }
    # 레시피 원핫인코딩: 선택한 레시피만 1, 나머지 0
    for r in RECIPES:
        row[f"recipe_{r}"] = 1 if r == recipe else 0

    return pd.DataFrame([row])[all_features]


# ── STEP 3: 43점 예측 ─────────────────────────────────────────────────────────

def predict(model, X) -> np.ndarray:
    return model.predict(X)[0]   # shape: (43,)


# ── STEP 4: 파라미터 조합 추천 ────────────────────────────────────────────────
# 랜덤 탐색으로 5개 파라미터를 동시에 조정하는 최적 조합 3개를 찾아 제시
# 단순히 파라미터 하나씩 보는 게 아니라, 실제로 여러 파라미터를 함께 바꾸는 현실적인 추천

def recommend_combos(model, recipe, si2h6, temp, rf, time, pressure,
                     all_features, n_search=1000, top_k=3) -> list:
    """
    랜덤 탐색(n_search회) 으로 TARGET(3100 Å)에 가장 가까운 파라미터 조합 top_k개 반환.
    각 파라미터는 현재값 ±30% 범위 내에서만 탐색 (너무 극단적인 추천 방지).
    """
    rng = np.random.default_rng(42)
    base = {
        "Si2H6_Actual_Mean":     si2h6,
        "Temp_Actual_Mean":      temp,
        "RF_Forward_Power_Mean": rf,
        "Depo_Duration_s":       time,
        "Pressure_Actual_Mean":  pressure,
    }

    # 탐색 범위: 현재값 ±30% 와 학습 범위의 교집합
    search_ranges = {}
    for feat in SENSOR_FEATURES:
        lo, hi      = FEATURE_RANGES[feat]
        cur         = base[feat]
        search_ranges[feat] = (
            max(lo, cur * 0.70),
            min(hi, cur * 1.30),
        )

    # 현재값도 후보에 포함 (변경 없는 경우와 비교)
    candidates = []

    # n_search개 랜덤 조합 생성 및 예측
    samples = {feat: rng.uniform(lo, hi, n_search)
               for feat, (lo, hi) in search_ranges.items()}

    rows = []
    for i in range(n_search):
        row = {feat: samples[feat][i] for feat in SENSOR_FEATURES}
        for r in RECIPES:
            row[f"recipe_{r}"] = 1 if r == recipe else 0
        rows.append(row)

    X_all  = pd.DataFrame(rows)[all_features]
    preds  = model.predict(X_all)          # (n_search, 43)
    avgs   = preds.mean(axis=1)            # (n_search,)
    dists  = np.abs(avgs - TARGET)

    # 거리 오름차순 정렬 후 top_k 중복 제거 (너무 비슷한 조합 제외)
    sorted_idx = np.argsort(dists)
    results = []
    for idx in sorted_idx:
        combo = {feat: round(float(samples[feat][idx]), 2) for feat in SENSOR_FEATURES}
        avg   = float(avgs[idx])

        # 이미 추가된 조합과 너무 비슷하면 스킵 (다양성 확보)
        too_similar = any(
            all(abs(combo[f] - prev["combo"][f]) < abs(base[f]) * 0.03
                for f in SENSOR_FEATURES)
            for prev in results
        )
        if too_similar:
            continue

        changes = {f: round(combo[f] - base[f], 2) for f in SENSOR_FEATURES}
        results.append({
            "combo":         combo,
            "changes":       changes,
            "predicted_avg": round(avg, 1),
            "distance":      round(abs(avg - TARGET), 1),
        })
        if len(results) >= top_k:
            break

    return results


# ── 웨이퍼 맵 저장 ─────────────────────────────────────────────────────────────

def save_wafer_map(pts: np.ndarray, title: str, filename: str) -> None:
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import matplotlib.tri as tri
        matplotlib.rcParams["font.family"] = "AppleGothic"
        matplotlib.rcParams["axes.unicode_minus"] = False
    except ImportError:
        print("  (matplotlib 없음 - 웨이퍼 맵 저장 건너뜀)")
        return

    coords = load_coords()
    xs = np.array([coords[i][0] for i in range(1, 44)])
    ys = np.array([coords[i][1] for i in range(1, 44)])

    r_max = 150
    fig, ax = plt.subplots(figsize=(6, 6))
    triang = tri.Triangulation(xs, ys)
    tcf = ax.tricontourf(triang, pts, levels=20, cmap="RdYlGn_r",
                         vmin=pts.min() - 50, vmax=pts.max() + 50)
    plt.colorbar(tcf, ax=ax, label="두께 (Å)")

    for i in range(43):
        ax.scatter(xs[i], ys[i], c="black", s=8, zorder=5)
        ax.text(xs[i], ys[i] + 5, f"{pts[i]:.0f}", ha="center", va="bottom",
                fontsize=5.5, color="black")

    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(r_max * np.cos(theta), r_max * np.sin(theta), "k-", linewidth=1.5)

    ax.set_title(f"{title}\n평균 {pts.mean():.0f} Å  (스펙: {SPEC_LOWER:.0f}~{SPEC_UPPER:.0f} Å)")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_aspect("equal")
    ax.set_xlim(-r_max - 10, r_max + 10)
    ax.set_ylim(-r_max - 10, r_max + 10)

    path = BASE / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [웨이퍼 맵 저장] {path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="43점 두께 예측 + 스펙 판단 + 파라미터 추천")
    p.add_argument("--recipe",   type=str,   required=True,
                   choices=RECIPES, help="레시피 이름 (예: BKM, COMPLEX_1_1, GAS_UP_3)")
    p.add_argument("--si2h6",    type=float, required=True, help="Si2H6 실측 유량 (sccm)")
    p.add_argument("--temp",     type=float, required=True, help="실측 온도 (°C)")
    p.add_argument("--rf",       type=float, required=True, help="RF Forward Power (watt)")
    p.add_argument("--time",     type=float, required=True, help="증착 시간 (sec)")
    p.add_argument("--pressure", type=float, required=True, help="실측 압력 (mTorr)")
    p.add_argument("--no-map",   action="store_true",       help="웨이퍼 맵 저장 생략")
    return p.parse_args()


def main():
    args = parse_args()
    model, all_features, _ = load_model()

    print("=" * 62)
    print("반도체 증착 두께 예측")
    print("=" * 62)
    print(f"  레시피      : {args.recipe}")
    print(f"  Si2H6 유량  : {args.si2h6} sccm")
    print(f"  온도        : {args.temp} °C")
    print(f"  RF Power    : {args.rf} watt")
    print(f"  증착 시간   : {args.time} sec")
    print(f"  압력        : {args.pressure} mTorr")
    print("-" * 62)

    # ── STEP 2~3: 입력 구성 → 43점 예측 ──────────────────────────────────────
    X   = build_input(args.recipe, args.si2h6, args.temp, args.rf, args.time, args.pressure, all_features)
    pts = predict(model, X)

    print("\n[측정점별 예측 두께]")
    for i, v in enumerate(pts):
        flag = "" if SPEC_LOWER <= v <= SPEC_UPPER else "  ← SPEC OUT"
        print(f"  pt_{i+1:02d}: {v:8.1f} Å{flag}")

    # ── 요약 ──────────────────────────────────────────────────────────────────
    avg       = pts.mean()
    dev       = (avg - TARGET) / TARGET * 100
    in_spec   = SPEC_LOWER <= avg <= SPEC_UPPER
    status    = "OK" if in_spec else "SPEC OUT"
    direction = "두꺼움" if avg > SPEC_UPPER else "얇음" if avg < SPEC_LOWER else "정상"

    print(f"\n[요약]")
    print(f"  평균 (AVG)  : {avg:.1f} Å   (목표 {TARGET:.0f} Å, 편차 {dev:+.1f}%)")
    print(f"  최소 (MIN)  : {pts.min():.1f} Å")
    print(f"  최대 (MAX)  : {pts.max():.1f} Å")
    print(f"  범위 (RANGE): {pts.max() - pts.min():.1f} Å")

    out_pts = [i + 1 for i, v in enumerate(pts) if not (SPEC_LOWER <= v <= SPEC_UPPER)]
    print(f"\n[스펙 판단]  {SPEC_LOWER:.0f} ~ {SPEC_UPPER:.0f} Å  →  {status}  ({direction})")
    if out_pts:
        print(f"  스펙 벗어난 측정점: {out_pts}")

    # ── STEP 4: 파라미터 조합 추천 ──────────────────────────────────────────────
    if not in_spec or out_pts:
        print(f"\n[파라미터 조정 추천]  목표: {TARGET:.0f} Å  (레시피: {args.recipe} 유지)")
        combos = recommend_combos(model, args.recipe, args.si2h6, args.temp, args.rf,
                                  args.time, args.pressure, all_features)
        labels = ["Si2H6", "Temp", "RF", "Time", "Pressure"]
        keys   = SENSOR_FEATURES
        for rank, c in enumerate(combos, 1):
            print(f"\n  조합 {rank}  →  예상 AVG {c['predicted_avg']:.0f} Å  "
                  f"(목표까지 {c['distance']:.0f} Å 차이)")
            for label, key in zip(labels, keys):
                cur    = {"Si2H6_Actual_Mean": args.si2h6, "Temp_Actual_Mean": args.temp,
                          "RF_Forward_Power_Mean": args.rf, "Depo_Duration_s": args.time,
                          "Pressure_Actual_Mean": args.pressure}[key]
                new    = c["combo"][key]
                chg    = c["changes"][key]
                sign   = "+" if chg >= 0 else ""
                marker = f"  ({sign}{chg})" if abs(chg) > abs(cur) * 0.005 else "  (유지)"
                print(f"    {label:<10}: {new}{marker}")

    # ── STEP 5: 웨이퍼 맵 저장 ───────────────────────────────────────────────
    if not args.no_map:
        map_title = f"예측 두께 맵  [{args.recipe}]  AVG={avg:.0f} Å  [{status}]"
        save_wafer_map(pts, map_title, "wafer_map_prediction.png")

    print("\n" + "=" * 62)


if __name__ == "__main__":
    main()

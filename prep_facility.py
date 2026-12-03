"""정류장 주변 시설과 구별 고령인구 비율을 붙이는 추가 전처리.

prep.py를 먼저 돌려 stops_summary.csv가 있어야 한다.

입력
  - 학교: 공공데이터포털 '전국초중등학교위치표준데이터' (위도·경도 포함, 서울만 씀)
  - 병원: 서울 열린데이터광장 '서울시 병의원 위치 정보' (병원급 이상과 보건소만 씀)
  - 고령인구: 서울 열린데이터광장 구별 65세 이상 인구 (2026년 3분기)

출력
  - stops_facility.csv: 정류장마다 300m 안 학교 수, 병원 수, 가장 가까운 학교·병원 이름과 거리
  - gu_elderly.csv    : 구별 65세 이상 인구 비율(%)

사용법
  python prep_facility.py data_extra/school_locations.csv data_extra/seoul_hospitals.csv data_extra/seoul_elderly_gu.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RADIUS_M = 300  # 걸어서 약 4분
HOSPITAL_KINDS = ["병원", "요양병원", "종합병원", "한방병원", "치과병원", "보건소"]  # 동네 의원(1만 곳 넘음)은 뺀다


def to_xy(lat, lon):
    """위도·경도를 서울 기준 평면 좌표(m)로 바꾼다. 수백 m 거리 계산에는 충분히 정확하다."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    r = 6_371_000
    return np.c_[np.radians(lon) * r * np.cos(np.radians(37.55)), np.radians(lat) * r]


def read_any(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            pass
    raise ValueError(f"인코딩을 알 수 없음: {path}")


def main(school_path, hospital_path, elderly_path):
    s = pd.read_csv("stops_summary.csv", dtype={"NODE_ID": str})
    stops = to_xy(s["Y좌표"], s["X좌표"])

    print("1) 서울 초·중·고등학교")
    sc = read_any(school_path)
    sc = sc[(sc["시도교육청명"] == "서울특별시교육청") & (sc["운영상태"] == "운영")].dropna(subset=["위도", "경도"])
    print(f"   {len(sc):,}곳")

    print("2) 서울 병원급 이상 의료기관과 보건소")
    h = read_any(hospital_path)
    h = h[h["병원분류명"].isin(HOSPITAL_KINDS)].dropna(subset=["병원위도", "병원경도"])
    print(f"   {len(h):,}곳")

    out = s[["NODE_ID"]].copy()
    for name, df, la, lo, nm in (("학교", sc, "위도", "경도", "학교명"), ("병원", h, "병원위도", "병원경도", "기관명")):
        tree = cKDTree(to_xy(df[la], df[lo]))
        dist, idx = tree.query(stops)
        out[f"{name}_300m"] = [len(x) for x in tree.query_ball_point(stops, RADIUS_M)]
        out[f"가까운{name}"] = df[nm].values[idx]
        out[f"가까운{name}_m"] = dist.round(0)
    out.to_csv("stops_facility.csv", index=False, encoding="utf-8-sig")
    print(f"저장: stops_facility.csv ({len(out):,}행)")

    print("3) 구별 65세 이상 인구 비율")
    e = pd.read_csv(elderly_path, header=None, skiprows=4, dtype=str)
    e = e[e[1] != "소계"]
    g = pd.DataFrame({"구": e[1], "고령비율": (e[5].astype(float) / e[2].astype(float) * 100).round(1)})
    g.to_csv("gu_elderly.csv", index=False, encoding="utf-8-sig")
    print(f"저장: gu_elderly.csv ({len(g)}개 구, 서울 평균 "
          f"{e[5].astype(float).sum() / e[2].astype(float).sum() * 100:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(*sys.argv[1:])

"""썰렁한 정류장을 합치거나 옮긴다면 어떻게 되는지 계산한다.

정류장마다, 그 정류장이 서는 노선별로 바로 앞과 뒤 정류장을 찾는다.
- 합친 뒤 간격: 이 정류장을 빼면 앞 정류장과 뒤 정류장 사이가 몇 m가 되는지 (직선거리)
- 가운데 자리: 앞 정류장과 뒤 정류장의 한가운데 좌표 (옮긴다면 이 근처라는 출발점)
노선이 여러 개면 합친 뒤 간격이 가장 긴 노선을 쓴다 (가장 조심스러운 쪽).

사용법: python prep_merge.py route_stops.xlsx
결과: stops_merge.csv
"""
import sys
import numpy as np
import pandas as pd


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(a))


def main(route_path, out="stops_merge.csv"):
    r = pd.read_excel(route_path, dtype=str)
    r = r[~r["정류소명"].str.contains("가상", na=False)].copy()
    for c in ("순번", "X좌표", "Y좌표"):
        r[c] = pd.to_numeric(r[c])
    r = r.sort_values(["ROUTE_ID", "순번"])
    g = r.groupby("ROUTE_ID")
    for side, shift in (("앞", 1), ("뒤", -1)):
        r[f"{side}_이름"] = g["정류소명"].shift(shift)
        r[f"{side}_X"] = g["X좌표"].shift(shift)
        r[f"{side}_Y"] = g["Y좌표"].shift(shift)
    r["간격"] = haversine_m(r["Y좌표"], r["X좌표"], r["Y좌표"].shift(-1), r["X좌표"].shift(-1))
    same = r["ROUTE_ID"] == r["ROUTE_ID"].shift(-1)
    spacing = r.loc[same, "간격"]
    print(f"서울 버스 정류장 사이 간격: 중앙값 {spacing.median():.0f}m, 75%는 {spacing.quantile(.75):.0f}m 이하")

    r = r.dropna(subset=["앞_X", "뒤_X"]).copy()
    r["합친후간격_m"] = haversine_m(r["앞_Y"], r["앞_X"], r["뒤_Y"], r["뒤_X"]).round(0)
    r["가운데_경도"] = (r["앞_X"] + r["뒤_X"]) / 2
    r["가운데_위도"] = (r["앞_Y"] + r["뒤_Y"]) / 2
    r["가운데까지_m"] = haversine_m(r["Y좌표"], r["X좌표"], r["가운데_위도"], r["가운데_경도"]).round(0)
    worst = r.sort_values("합친후간격_m").groupby("NODE_ID").tail(1)
    cols = ["NODE_ID", "노선명", "앞_이름", "뒤_이름", "합친후간격_m", "가운데_위도", "가운데_경도", "가운데까지_m"]
    worst[cols].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out} ({len(worst):,}행)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "route_stops.xlsx")

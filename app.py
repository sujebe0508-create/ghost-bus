"""
서울의 썰렁한 버스 정류장 대시보드
실행: streamlit run app.py
필요 파일: stops_summary.csv, stops_daily.csv, stop_routes.csv, stop_neighbors.csv (prep.py),
          stops_facility.csv, facilities.csv, gu_elderly.csv (prep_facility.py),
          stops_merge.csv (prep_merge.py), seoul_gu.geojson (구 경계)
"""
import json
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

st.set_page_config(page_title="서울의 썰렁한 버스 정류장", page_icon="🚏", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------- 색과 차트 기본값 ----------------
NAVY, YELLOW, INK, MUTED, GRID = "#1d3f7a", "#ffc93c", "#1f2733", "#5b6573", "#e7e7e7"
# 색은 파랑 계열 하나 + 강조색(주황) 하나로 통일한다.
#   BLUE  = 기본 데이터(유령, 합치거나 옮길 후보)     ORANGE = 눈여겨볼 것(지켜야 할 정류장, 튀는 구)
#   AQUA  = 연한 파랑(주말에만 빔)                AMBER  = 회청색(평일에만 빔)
BLUE, ORANGE, AQUA, AMBER, GRAY = "#3767B0", "#E2972A", "#86ACE0", "#56657A", "#c9ced6"

# 유형 4개: 색은 늘 이 순서로 고정(필터가 바뀌어도 같은 유형은 같은 색)
TYPE_ORDER = ["늘 비고, 가까이 대안 있음", "늘 비고, 대안이 멂", "주말에만 빔", "평일에만 빔"]
TYPE_COLOR = dict(zip(TYPE_ORDER, [BLUE, ORANGE, AQUA, AMBER]))
WALK_M_PER_MIN = 80
MERGE_GAP = 490  # 서울 버스 정류장 사이 간격의 75%가 491m 이하 (prep_merge.py)  # 사람 걷는 속도: 분당 약 80m
ELDER_AVG = 20.7  # 서울 65세 이상 인구 비율(%), 2026년 3분기

pio.templates["bus"] = go.layout.Template(layout=dict(
    font=dict(family="Pretendard, Noto Sans KR, sans-serif", size=13, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID),
    hoverlabel=dict(bgcolor=NAVY, bordercolor=NAVY, font=dict(color="white", family="Pretendard, Noto Sans KR, sans-serif")),
    legend=dict(orientation="h", y=1.08, x=0, title=None),
    margin=dict(l=0, r=10, t=20, b=0),
))
pio.templates.default = "plotly_white+bus"
CHART_CFG = {"displayModeBar": False}


@st.cache_data
def load():
    df = pd.read_csv("stops_summary.csv", dtype={"NODE_ID": str, "ARS_ID": str})
    df["ARS_ID"] = df["ARS_ID"].str.zfill(5)
    df["걷는시간_분"] = df["앞뒤최소거리_m"] / WALK_M_PER_MIN
    # 모든 노선 기준: 노선마다 앞뒤 중 가까운 정류장까지 거리를 구하고, 그중 가장 먼 노선의 값을 쓴다.
    # (노선이 여러 개 서는 정류장은 어느 노선을 타느냐에 따라 대안 거리가 다르기 때문)
    # 앞뒤 정류장 표는 썰렁한 정류장(평일 또는 주말 하루 100명 이하)만 있으므로, 없는 곳은 기존 값을 쓴다.
    nb = pd.read_csv("stop_neighbors.csv", dtype={"NODE_ID": str})
    nb["노선대안"] = nb[["앞_거리", "뒤_거리"]].min(axis=1)
    worst = (nb.dropna(subset=["노선대안"]).groupby(["NODE_ID", "노선명"])["노선대안"].min()
             .groupby("NODE_ID").max())
    df["모든노선대안_m"] = df["NODE_ID"].map(worst).fillna(df["앞뒤최소거리_m"])
    # 주변 시설(300m 안 학교·병원)과 구별 고령인구 비율: prep_facility.py가 만든 파일이 있을 때만 붙인다
    import os
    if os.path.exists("stops_facility.csv"):
        df = df.merge(pd.read_csv("stops_facility.csv", dtype={"NODE_ID": str}), on="NODE_ID", how="left")
    if os.path.exists("gu_elderly.csv"):
        df = df.merge(pd.read_csv("gu_elderly.csv"), on="구", how="left")
    return df


@st.cache_data
def load_gu():
    with open("seoul_gu.geojson", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_daily():
    dd = pd.read_csv("stops_daily.csv", dtype={"NODE_ID": str, "날짜": str})
    dd["날짜"] = pd.to_datetime(dd["날짜"])
    return dd


@st.cache_data
def load_neighbors():
    return pd.read_csv("stop_neighbors.csv", dtype={"NODE_ID": str, "노선명": str})


@st.cache_data
def load_merge():
    try:
        return pd.read_csv("stops_merge.csv", dtype={"NODE_ID": str})
    except FileNotFoundError:
        return None


@st.cache_data
def load_facilities():
    return pd.read_csv("facilities.csv")


@st.cache_data
def load_routes():
    r = pd.read_csv("stop_routes.csv", dtype=str)
    return dict(zip(r["NODE_ID"], r["노선목록"].str.split("|")))


df = load()
GU = load_gu()

# 정류장에 서는 노선으로 나누기: 마을버스는 "종로13", "강서05"처럼 구 이름 + 숫자로 시작한다
GU_PREFIX = ("종로", "중구", "용산", "성동", "광진", "동대문", "중랑", "성북", "강북", "도봉", "노원", "은평", "서대문",
             "마포", "양천", "강서", "구로", "금천", "영등포", "동작", "관악", "서초", "강남", "송파", "강동")
VILLAGE_ORDER = ["마을버스만 서는 정류장", "마을버스 + 일반 버스", "일반 버스만 서는 정류장"]


def is_village(route):
    return any(route.startswith(g) and route[len(g):len(g) + 1].isdigit() for g in GU_PREFIX)


def route_kind(routes):
    if not isinstance(routes, list) or not routes:
        return "노선 정보 없음"
    v = [is_village(r) for r in routes]
    return VILLAGE_ORDER[0] if all(v) else (VILLAGE_ORDER[1] if any(v) else VILLAGE_ORDER[2])


df["노선종류"] = df["NODE_ID"].map(load_routes()).map(route_kind)
DAILY = load_daily()
HOLIDAYS = {pd.Timestamp(v) for v in ["2026-10-03", "2026-10-05", "2026-10-09"]}

# ---------------- 디자인(CSS) ----------------
st.markdown("""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
html, body, [class*="css"], .stMarkdown, button, input, textarea, label {font-family:"Pretendard", -apple-system, "Noto Sans KR", sans-serif !important;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
.block-container {padding-top:2.2rem; max-width:1250px;}

/* 머리말: 노선도 바탕 + 도착 안내판 */
.hero {background:#f4f7fc; border:1px solid #dfe6f1; border-radius:18px; padding:26px 32px 26px 28px; margin:18px 0 6px 0;}
.hero .top {display:flex; gap:24px; align-items:center;}
.hero .stopimg {flex:none;} .hero .stopimg svg {width:clamp(90px, 9vw, 130px); height:auto;}
@media (max-width: 900px) {.hero .stopimg {display:none;}}
@media (max-width: 900px) {.hero .top {flex-direction:column;} .hero .board {flex:auto;}}
.hero .txt {flex:1.7; min-width:0;}
.hero .tag {display:inline-flex; gap:8px; align-items:center; font-size:0.82rem; font-weight:800; color:#1d3f7a; letter-spacing:0.03em;}
.hero .tag i {width:10px; height:10px; border-radius:50%; background:#ffc93c; display:inline-block;}
.hero h1 {font-size:clamp(1.9rem, 3vw, 2.7rem); white-space:nowrap; line-height:1.15; margin:10px 0 8px 0; padding:0; font-weight:900; color:#1d3f7a !important; letter-spacing:-0.02em;}
.hero h1 em {font-style:normal; color:#3767B0;}
.hero .sub {margin:0; font-size:1rem; color:#5b6573; line-height:1.65; word-break:keep-all;}
.hero .sub b {color:#1f2733;}
.hero .q2 {font-size:1.15rem; font-weight:800; color:#1f2733; margin:0 0 10px 0;}
.hero .def {display:inline-block; background:#fff; border:2px solid #ffc93c; border-radius:10px; padding:7px 12px; font-size:0.95rem; color:#1f2733; margin-bottom:10px;}
.hero .def b {color:#1d3f7a;} .hero .def span {display:block; color:#8a93a0; font-size:0.8rem; margin-top:2px;}
.hero .def span.off {color:#8a5a00; margin-top:4px;} .hero .def span.off b {color:#c0392b;}
.hero .board {flex:0 0 300px; background:#fff; border:1px solid #dfe6f1; border-radius:14px; padding:16px 20px; display:flex; flex-direction:column; gap:9px; justify-content:center;}
.hero .board .rh {font-size:0.8rem; font-weight:800; color:#5b6573;}
.hero .board .row {display:flex; align-items:center; gap:12px; font-size:0.93rem; color:#5b6573;}
.hero .board .row b {color:#1f2733;}
.hero .board .chip {min-width:62px; text-align:center; border-radius:7px; padding:4px 8px; font-weight:900; color:#fff; font-size:0.95rem;}
.hero .board .next {margin-top:4px; border-top:2px dashed #dfe6f1; padding-top:8px; font-size:0.86rem; color:#5b6573;}
.hero .board .next b {color:#C77C12;}
.hero svg.line {display:block; width:100%; height:auto; margin-top:14px;}

/* 버스 도착 안내 전광판 */
.led-board {background:#121212; border-radius:12px 12px 0 0; padding:14px 18px 10px 18px; border:3px solid #2b2b2b; border-bottom:none;
  display:grid; grid-template-columns:repeat(4, 1fr); gap:10px;}
.led-cell {border-left:1px dashed #3a3a3a; padding:4px 14px;}
.led-cell:first-child {border-left:none;}
.led-label {color:#9fb3c8; font-size:0.82rem; margin-bottom:4px;}
.led-value {color:#ffb300; font-family:"DejaVu Sans Mono", Menlo, Consolas, monospace; font-weight:700; font-size:2rem; letter-spacing:0.03em; text-shadow:0 0 6px rgba(255,179,0,0.5);}
.led-value small {font-size:0.95rem; margin-left:3px;}
.led-value.blue {color:#6fb1ff; text-shadow:0 0 6px rgba(111,177,255,0.5);}
.led-value.orange {color:#ff8a4c; text-shadow:0 0 6px rgba(255,138,76,0.5);}
.led-foot {color:#7d8a99; font-size:0.76rem; margin-top:2px;}
.ticker {background:#121212; border-radius:0 0 12px 12px; overflow:hidden; white-space:nowrap; border:3px solid #2b2b2b; border-top:1px dashed #3a3a3a; margin-bottom:6px;}
.ticker .run {display:inline-block; padding:8px 0; color:#ffb300; font-family:"DejaVu Sans Mono", Menlo, monospace; font-size:0.9rem; animation:run 45s linear infinite; padding-left:100%;}
.ticker .run b {color:#6fb1ff;}
@keyframes run {from {transform:translateX(0);} to {transform:translateX(-100%);}}
@media (prefers-reduced-motion: reduce) {.ticker .run {animation:none; padding-left:12px;}}
@media (max-width: 900px) {.led-board {grid-template-columns:repeat(2, 1fr);}}

/* 조건 줄: 전체 조건(진한 테두리), 그래프 조건(연한 바탕) */
.st-key-global_bar {background:#eef3fb; border:2px solid #1d3f7a; border-radius:14px; padding:12px 18px 4px 18px; margin:14px 0 8px 0;}
[class*="st-key-chart_bar"] {background:#f4f6fa; border-radius:10px; padding:8px 14px 0 14px; margin-bottom:4px;}
.bar-title {font-weight:800; color:#1d3f7a; font-size:0.92rem; margin-bottom:2px;}
.bar-title .chip {background:#ffc93c; color:#1d3f7a; border-radius:5px; padding:1px 7px; margin-right:6px; font-size:0.78rem;}
.small-label {font-size:0.8rem; color:#5b6573; font-weight:700; margin-bottom:-6px;}

/* 탭 = 노선도 */
[role="tablist"] {gap:0 !important; position:relative; padding-top:26px !important; border-bottom:none !important; margin-top:8px;}
[role="tablist"]::before {content:""; position:absolute; top:33px; left:12.5%; right:12.5%; height:6px; background:#3767B0; border-radius:3px; z-index:0;}
[role="tab"] {flex:1 1 0 !important; position:relative; padding-top:28px !important; background:transparent !important; justify-content:center; text-align:center; z-index:1;}
[role="tab"]::before {content:""; position:absolute; top:0; left:50%; transform:translateX(-50%); width:20px; height:20px; border-radius:50%; background:#fff; border:4px solid #3767B0; box-sizing:border-box;}
[role="tab"][aria-selected="true"]::before {background:#ffc93c; border-color:#1d3f7a; width:28px; height:28px; top:-4px; box-shadow:0 0 0 5px #fff0c4;}
[role="tab"] p {font-size:1rem !important; font-weight:600; color:#5b6573;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display:none !important;}
[role="tab"] {padding-bottom:10px !important;}
[data-testid="stTabs"] [role="tablist"] {border-bottom:none !important; margin-bottom:14px; overflow:visible !important;}
[role="tab"] {height:auto !important; min-height:72px;}
[role="tab"][aria-selected="true"] p {color:#1d3f7a !important; font-weight:800;}
.react-aria-SelectionIndicator, div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display:none !important;}


/* 버스정보안내단말기(BIS) 모양 카드 + 노선 선 그림 */
.bis2 {background:#0b0b0b; border-radius:18px; padding:14px 16px 46px 16px; border:4px solid #2b2b2b; position:relative; margin-top:6px;}
.bis2 .brand {color:#e8e8e8; font-size:0.85rem; font-weight:700; margin:0 0 8px 4px;}
.bis2 .grid {display:grid; grid-template-columns:1.1fr 1.1fr 1fr; gap:12px;}
.bis2 .box {border:2px solid #d9d9d9; border-radius:12px; padding:8px 14px 6px 14px; position:relative;}
.bis2 .big {font-family:"DejaVu Sans", Arial, sans-serif; font-weight:800; font-size:3.4rem; line-height:1; letter-spacing:-0.02em;}
.bis2 .lab {color:#bdbdbd; font-size:0.8rem; position:absolute; right:12px; top:10px; text-align:right;}
.bis2 .low {display:flex; align-items:baseline; gap:8px; margin-top:6px; font-weight:800;}
.bis2 .amber {color:#ffb300; font-size:1.35rem;}
.bis2 .slash {color:#bdbdbd; font-size:1.05rem;}
.bis2 .side {background:#1c1c1c; border-radius:10px; padding:10px 14px; color:#eaeaea; display:flex; flex-direction:column; gap:8px; font-weight:700;}
.bis2 .more {display:flex; gap:22px; margin:10px 4px 0 4px; flex-wrap:wrap;}
.bis2 .more b {font-family:"DejaVu Sans", Arial, sans-serif; font-size:1.6rem; display:block; line-height:1.1;}
.bis2 .more span {color:#fff; font-weight:700; font-size:0.85rem;}
.bis2 .ars {position:absolute; right:18px; bottom:10px; color:#fff; font-family:"DejaVu Sans Mono", monospace; font-weight:800; font-size:1.5rem;}
.routeline {background:#fff; border:1px solid #e3e7ee; border-radius:16px; padding:10px 12px 4px 12px; margin-top:12px;}
.routeline .cap {color:#5b6573; font-size:0.85rem; margin:2px 6px 0 6px;}
[data-testid="stExpander"] summary p {font-weight:800; color:#1d3f7a; font-size:1.02rem;}
@media (max-width: 900px) {.bis2 .grid {grid-template-columns:1fr;}}

/* 그래프 제목 = 정류장 안내판 */
.sec {display:flex; align-items:center; gap:12px; margin:56px 0 6px 0; padding-top:30px; border-top:2px dashed #dfe6f1;}
/* 탭 맨 앞 제목에는 구분선과 큰 여백을 넣지 않는다 */
[data-testid="stTabs"] [role="tabpanel"] > div > div:first-child .sec, [data-testid="stTabs"] [role="tabpanel"] .stElementContainer:first-child .sec {margin-top:14px; padding-top:0; border-top:none;}
.sec .no {background:#1d3f7a; color:#ffc93c; font-weight:800; border-radius:8px; padding:4px 11px; font-family:"DejaVu Sans Mono", Menlo, monospace; font-size:0.95rem; white-space:nowrap;}
.sec .tt {font-size:1.3rem; font-weight:800; color:#1f2733; line-height:1.35;}
.sec-sub {color:#5b6573; margin:2px 0 16px 0; font-size:0.95rem; line-height:1.65;}

/* 안내 방송 카드, 예시 카드 */
.announce {display:flex; gap:14px; align-items:flex-start; background:#fff8e1; border:2px solid #ffc93c; border-radius:12px; padding:14px 16px; margin:10px 0;}
.announce .ic {font-size:1.5rem; line-height:1;}
.announce .hd {font-weight:800; color:#1d3f7a; margin-bottom:2px;}
.announce .big {font-family:"DejaVu Sans Mono", Menlo, monospace; font-weight:800; font-size:1.12rem;}
.cards {display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin:6px 0 4px 0;}
.card {border-radius:12px; padding:12px 14px; background:#fff; border:1px solid #e3e7ee; border-top:6px solid var(--c);}
.card .t {font-weight:800; color:#1f2733; font-size:0.92rem;}
.card .n {font-family:"DejaVu Sans Mono", Menlo, monospace; font-weight:800; font-size:1.6rem; color:#1f2733;}
.card .n small {font-size:0.85rem; color:#5b6573; margin-left:2px;}
.card .e {color:#5b6573; font-size:0.83rem; line-height:1.45; margin-top:2px;}
@media (max-width: 900px) {.cards {grid-template-columns:repeat(2, 1fr);}}
.pipe-h {font-weight:800; font-size:1rem; margin:18px 0 10px 0;}
.pipe {display:flex; align-items:stretch; gap:8px; margin-bottom:10px;}
.pipe .st {flex:1; background:#f4f7fc; border:1px solid #dfe6f1; border-radius:12px; padding:12px 14px;}
.pipe .st.hi {background:#1d3f7a; border-color:#1d3f7a;}
.pipe .k {font-size:0.8rem; font-weight:800; color:#5b6573;}
.pipe .v {font-size:1.5rem; font-weight:900; color:#1d3f7a; margin:4px 0 2px 0;}
.pipe .v small {font-size:0.8rem; margin-left:2px;}
.pipe .d {font-size:0.78rem; color:#5b6573; line-height:1.45;}
.pipe .hi .k, .pipe .hi .d {color:#c9d6ee;} .pipe .hi .v {color:#ffc93c;}
.pipe .ar {align-self:center; color:#9aa4b2; font-weight:900;}
.why {background:#f4f7fc; border:1px solid #dfe6f1; border-radius:12px; padding:14px 16px; margin-bottom:14px;}
.why .lead {font-size:0.95rem; color:#1f2733; line-height:1.7; word-break:keep-all;}
.why .lead b {color:#1d3f7a;} .why .lead b.big {font-size:1.25rem; color:#E2972A;}
.why .thrs {display:flex; gap:8px; margin:12px 0 8px 0; flex-wrap:wrap;}
.why .thr {flex:1; min-width:90px; background:#fff; border:1px solid #dfe6f1; border-radius:10px; padding:8px 10px; text-align:center;}
.why .thr .n {font-size:0.8rem; font-weight:800; color:#5b6573;}
.why .thr .c {font-size:1.4rem; font-weight:900; color:#1d3f7a;} .why .thr .c small {font-size:0.75rem; margin-left:2px;}
.why .thr .p {font-size:0.78rem; color:#8a93a0;}
.why .thr.on {background:#1d3f7a; border-color:#1d3f7a;} .why .thr.on .n,.why .thr.on .p {color:#c9d6ee;} .why .thr.on .c {color:#ffc93c;}
.why .tail {font-size:0.8rem; color:#5b6573;}
.vbox {background:#f4f6fa; border-radius:12px; padding:18px 20px; margin-top:30px;}
.vbox .vh {font-weight:800; color:#1d3f7a; margin-bottom:12px;}
.vrow {display:flex; gap:12px; align-items:flex-start; margin:12px 0; font-size:0.95rem; color:#5b6573; line-height:1.5;}
.vrow b {color:#1f2733;} .vrow .pct {font-weight:800; color:#1d3f7a;}
.vrow i {width:14px; height:14px; border-radius:4px; margin-top:4px; flex:none;}
.sum {border:2px solid #1d3f7a; border-radius:16px; padding:18px 22px 16px 22px; margin:14px 0 18px 0; background:#fff;}
.sum-h {font-weight:900; color:#1d3f7a; font-size:1.15rem; margin-bottom:12px;}
.sum-h span {font-weight:600; color:#8a93a0; font-size:0.85rem;}
.sum-row {display:flex; gap:14px;}
.sum-c {flex:1; background:#f4f7fc; border-radius:12px; padding:14px 16px;}
.sum-c .q {font-weight:800; color:#5b6573; font-size:0.9rem;}
.sum-c .a {font-size:1.15rem; color:#1f2733; margin:6px 0 6px 0; line-height:1.45;}
.sum-c .a b {color:#3767B0; font-size:1.35rem;} .sum-c .a b.o {color:#C77C12;}
.sum-c .s {font-size:0.88rem; color:#5b6573; line-height:1.55;}
.sum-k {margin-top:14px; background:#1d3f7a; color:#fff; border-radius:10px; padding:12px 16px; font-size:1rem; line-height:1.6;}
.sum-k b {color:#ffc93c;}
.sum-l {margin-top:8px; font-size:0.85rem; color:#5b6573; line-height:1.6; word-break:keep-all;}
.sum-l b {color:#1f2733; margin-right:6px;} .sum-l span {color:#8a93a0;}
@media (max-width: 900px) {.sum-row {flex-direction:column;}}
.fac2 {display:flex; gap:14px; margin:6px 0 8px 0;}
.fac2 .fc {flex:1; border-radius:14px; padding:18px 22px; background:#f4f7fc; border-left:8px solid #3767B0;}
.fac2 .fc.o {border-left-color:#E2972A; background:#fdf6ec;}
.fac2 .k {font-weight:800; color:#5b6573; font-size:0.95rem;}
.fac2 .v {font-size:2.4rem; font-weight:900; color:#1d3f7a; margin:2px 0;} .fac2 .fc.o .v {color:#C77C12;}
.fac2 .v small {font-size:1rem; margin-left:3px;}
.fac2 .d {color:#5b6573; font-size:0.92rem; line-height:1.6;}
.faclist {margin:0; padding-left:18px; color:#1f2733; font-size:0.93rem; line-height:1.8;}
.faclist span {color:#8a93a0; font-size:0.82rem;}
.foot {color:#8a93a0; font-size:0.8rem; margin-top:-4px;}
</style>
""", unsafe_allow_html=True)


def section(no, title, sub=None):
    st.markdown(f'<div class="sec"><span class="no">{no}</span><span class="tt">{title}</span></div>'
                + (f'<p class="sec-sub">{sub}</p>' if sub else ""), unsafe_allow_html=True)


def bar_title(text):
    st.markdown(f'<div class="bar-title"><span class="chip">조건</span>{text}</div>', unsafe_allow_html=True)


# ---------------- 머리말: 정류장 표지판 ----------------
hero_slot = st.empty()  # 머리말 숫자는 조건을 계산한 뒤에 채운다

# ---------------- 전체 조건 (모든 그래프와 전광판에 걸림) ----------------
GU_LIST = sorted(g for g in df["구"].unique() if g != "서울 밖")
with st.container(key="global_bar"):
    bar_title("모든 그래프에 같이 걸리는 조건")
    g1, g2, g3, g6, g4, g5 = st.columns([0.9, 1.1, 1.15, 1.25, 1, 1])
    basis = g1.selectbox("어느 날 기준?", ["전체", "평일", "주말"],
                         help="주말에는 10월 공휴일(10/3, 10/5 대체공휴일, 10/9)도 들어 있어요.")
    ghost_max = g2.selectbox("썰렁 기준 (하루 승하차)", [5, 10, 20, 30, 50, 100], index=2,
                             format_func=lambda v: f"{v}명 이하")
    walk_max = g3.selectbox("대안이 가깝다 (걸어서)", [2, 3, 4, 5, 6], index=2,
                            format_func=lambda v: f"{v}분 이내 (약 {v * WALK_M_PER_MIN}m)")
    alt_rule = g6.selectbox("대안 기준", ["한 노선이라도 가까우면", "모든 노선에서 가까워야"],
                            help="노선이 여러 개 서는 정류장은 노선마다 앞뒤 정류장 거리가 달라요. "
                                 "'모든 노선에서 가까워야'를 고르면, 이 정류장을 지나는 모든 노선에서 "
                                 "대안이 가까울 때만 '가깝다'로 봐요.")
    pick_gu = g4.selectbox("구", ["서울 전체"] + GU_LIST)
    village = g5.selectbox("마을버스 정류장", ["포함", "빼고 보기"],
                           help="'빼고 보기'는 마을버스만 서는 정류장을 뺀다는 뜻이에요. "
                                "일반 버스도 같이 서는 정류장은 그대로 남아요.")

# 제외 기준은 ④ 탭에서 바꾼다. 위에서 먼저 계산해야 하므로 session_state에서 읽는다.
EXCLUDE = {"ex_end": ("제외_기종점", "기점·종점 빼기"), "ex_turn": ("제외_회차차고지", "회차지·차고지·종점 이름 빼기"),
           "ex_tmp": ("제외_임시", "임시 정류장 빼기"), "ex_out": ("제외_서울밖", "서울 밖(경기도 구간) 빼기")}
base = df.copy()
if alt_rule == "모든 노선에서 가까워야":
    base["걷는시간_분"] = base["모든노선대안_m"] / WALK_M_PER_MIN
if village == "빼고 보기":
    base = base[base["노선종류"] != VILLAGE_ORDER[0]]
for key, (col, _) in EXCLUDE.items():
    if st.session_state.get(key, True):
        base = base[~base[col]]

# 기준일에 맞춘 이용량과 유령 여부
base["승차"], base["하차"] = base[f"{basis}_승차"], base[f"{basis}_하차"]
base["승하차"] = base["승차"] + base["하차"]
base["평일승하차"] = base["평일_승차"] + base["평일_하차"]
base["주말승하차"] = base["주말_승차"] + base["주말_하차"]
base["유령"] = base["승하차"] <= ghost_max
base["대안가까움"] = base["걷는시간_분"] <= walk_max

# 유형: 평일과 주말을 따로 본다
wd_g, we_g = base["평일승하차"] <= ghost_max, base["주말승하차"] <= ghost_max
base["유형"] = None
base.loc[wd_g & we_g & base["대안가까움"], "유형"] = TYPE_ORDER[0]
base.loc[wd_g & we_g & ~base["대안가까움"], "유형"] = TYPE_ORDER[1]
base.loc[~wd_g & we_g, "유형"] = TYPE_ORDER[2]
base.loc[wd_g & ~we_g, "유형"] = TYPE_ORDER[3]

d = base if pick_gu == "서울 전체" else base[base["구"] == pick_gu]
ghosts = d[d["유령"]]
n_all, n_ghost = len(d), len(ghosts)
n_cand = int(ghosts["대안가까움"].sum())
n_keep = n_ghost - n_cand
where = "서울" if pick_gu == "서울 전체" else pick_gu

# ---------------- 머리말 채우기 ----------------
gk = ghosts["노선종류"].value_counts()
hv, hg, hb = (int(gk.get(k, 0)) for k in VILLAGE_ORDER)
hero_slot.markdown(f"""
<div class="hero"><div class="top">
 <div class="stopimg" aria-hidden="true"><svg viewBox="0 0 150 190" width="130" height="165">
  <rect x="10" y="40" width="96" height="8" rx="3" fill="#1d3f7a"/>
  <rect x="16" y="48" width="6" height="118" fill="#9aa4b2"/><rect x="94" y="48" width="6" height="118" fill="#9aa4b2"/>
  <rect x="24" y="56" width="68" height="62" rx="4" fill="#dfe9f7" stroke="#b9c8de" stroke-width="2"/>
  <rect x="28" y="124" width="60" height="7" rx="3" fill="#56657A"/>
  <rect x="32" y="131" width="4" height="22" fill="#56657A"/><rect x="80" y="131" width="4" height="22" fill="#56657A"/>
  <rect x="124" y="58" width="5" height="110" fill="#9aa4b2"/>
  <rect x="110" y="22" width="34" height="40" rx="6" fill="#ffc93c"/>
  <rect x="116" y="29" width="22" height="13" rx="3" fill="#1d3f7a"/>
  <circle cx="121" cy="47" r="3" fill="#1d3f7a"/><circle cx="133" cy="47" r="3" fill="#1d3f7a"/>
  <rect x="0" y="166" width="150" height="6" rx="3" fill="#c9ced6"/>
</svg></div>
 <div class="txt">
  <span class="tag"><i></i>서울 버스 승하차 자료 · 2026년 10월 · 마을버스 {"포함" if village == "포함" else "뺌"} · 기준 하루 {ghost_max}명 이하</span>
  <h1>서울의 <em>썰렁한</em> 버스 정류장</h1>
  <div class="q2">이용객이 적은 정류장은 알맞은 자리에 있을까?</div>
 </div>
 <div class="board">
  <div class="rh">썰렁한 정류장에 서는 버스 · {where}</div>
  <div class="row"><span class="chip" style="background:#3767B0">마을</span><span><b>{hv:,}곳</b> · 마을버스만 서요</span></div>
  <div class="row"><span class="chip" style="background:#56657A">일반</span><span><b>{hb:,}곳</b> · 일반 버스만 서요</span></div>
  <div class="row"><span class="chip" style="background:#9aa4b2">함께</span><span><b>{hg:,}곳</b> · 둘 다 서요</span></div>
  <div class="next">썰렁하다고 <b>필요 없는 건 아니에요</b></div>
 </div>
</div>
</div>""", unsafe_allow_html=True)

# ---------------- 전광판 + 흐르는 글자 ----------------
pct = f"{n_ghost / n_all * 100:.1f}" if n_all else "0"
st.markdown(f"""
<div class="led-board" role="group" aria-label="지금 조건의 요약 숫자">
  <div class="led-cell"><div class="led-label">{where} 정류장</div><div class="led-value">{n_all:,}<small>곳</small></div><div class="led-foot">기준: {basis} · 2026년 10월{" · 마을버스 뺌" if village == "빼고 보기" else ""}</div></div>
  <div class="led-cell"><div class="led-label">썰렁한 정류장</div><div class="led-value">{n_ghost:,}<small>곳</small></div><div class="led-foot">하루 {ghost_max}명 이하 · 전체의 {pct}%</div></div>
  <div class="led-cell"><div class="led-label">합치거나 옮길 후보</div><div class="led-value blue">{n_cand:,}<small>곳</small></div><div class="led-foot">걸어서 {walk_max}분 안에 대안 있음</div></div>
  <div class="led-cell"><div class="led-label">지켜야 할 정류장</div><div class="led-value orange">{n_keep:,}<small>곳</small></div><div class="led-foot">대안까지 {walk_max}분 넘게 걸림</div></div>
</div>""", unsafe_allow_html=True)
low5 = d.nsmallest(5, "승하차")
items = " &nbsp;·&nbsp; ".join(f"<b>{r.정류소명}</b>({r.구}) 하루 {r.승하차:.1f}명" for r in low5.itertuples())
st.markdown(f'<div class="ticker"><span class="run">이번 정류장은 … 이용객이 적은 정류장입니다 ▶ {items}</span></div>',
            unsafe_allow_html=True)

# ---------------- 한눈에 정리: 세 질문과 답 ----------------
top_gu = ghosts["구"].value_counts()
top_txt = "·".join(top_gu.index[:2]) if pick_gu == "서울 전체" and len(top_gu) else where
v_cnt = int((ghosts["노선종류"] == VILLAGE_ORDER[0]).sum())
n_wd = int((d["평일승하차"] <= ghost_max).sum())
n_we = int((d["주말승하차"] <= ghost_max).sum())
n_weekend_only = int((d["유형"] == TYPE_ORDER[2]).sum())
n_always = int(d["유형"].isin(TYPE_ORDER[:2]).sum())
pct = lambda a, b: f"{a / b * 100:.0f}%" if b else "0%"
if n_ghost:
    a1 = f"<b>{n_ghost:,}곳</b> <span style='font-size:0.95rem'>/ 전체 {n_all:,}곳 ({n_ghost / n_all * 100:.1f}%)</span>"
    s1 = (f"{top_txt}에 많고, {pct(v_cnt, n_ghost)}는 마을버스만 서는 정류장이에요."
          if pick_gu == "서울 전체" else f"{where} 정류장 {n_all:,}곳 중이에요. {pct(v_cnt, n_ghost)}는 마을버스만 서요.")
else:
    a1, s1 = "<b>0곳</b>", f"지금 조건에서는 {where}에 썰렁한 정류장이 없어요."
a2 = f"평일 <b>{n_wd:,}곳</b> → 주말 <b>{n_we:,}곳</b>"
s2 = (f"늘 비는 곳({n_always:,}곳)보다 주말에만 비는 곳({n_weekend_only:,}곳)이 많아요. "
      "회사·학교 앞처럼 쓰는 날이 정해진 정류장이에요.")
a3 = f"합치거나 옮길 후보 <b>{n_cand:,}곳</b><br>지켜야 할 곳 <b class='o'>{n_keep:,}곳</b>"
s3 = f"걸어서 {walk_max}분 안에 같은 버스를 탈 수 있으면 후보, 더 멀면 지켜야 할 곳이에요."
if "학교_300m" in ghosts.columns and n_cand:
    _c = ghosts[ghosts["대안가까움"]]
    _none = int(((_c["학교_300m"].fillna(0) == 0) & (_c["병원_300m"].fillna(0) == 0)
                 & (_c["대학_500m"].fillna(0) == 0 if "대학_500m" in _c else True)).sum())
    _mg = load_merge()
    if _mg is not None:
        _cc = _c.assign(NODE_ID=_c["NODE_ID"].astype(str)).merge(_mg[["NODE_ID", "합친후간격_m"]], on="NODE_ID", how="left")
        _nf = (_cc["학교_300m"].fillna(0) == 0) & (_cc["병원_300m"].fillna(0) == 0) & (_cc["대학_500m"].fillna(0) == 0 if "대학_500m" in _cc else True)
        _first = int((_nf & (_cc["합친후간격_m"] <= MERGE_GAP)).sum())
        s3 += f" 주변에 학교·대학·병원이 없고 합쳐도 간격이 괜찮은 <b>{_first:,}곳</b>부터 살펴봐요."
    else:
        s3 += f" 후보 중 주변에 학교·대학·병원이 없는 <b>{_none:,}곳</b>부터 살펴봐요."
st.markdown(f"""<div class="sum">
 <div class="sum-h">한눈에 정리 <span>· 지금 고른 조건 기준 ({basis}, 하루 {ghost_max}명 이하, {walk_max}분)</span></div>
 <div class="sum-row">
  <div class="sum-c"><div class="q">① 어디에 있나?</div><div class="a">{a1}</div><div class="s">{s1}</div></div>
  <div class="sum-c"><div class="q">② 왜 비었을까?</div><div class="a">{a2}</div><div class="s">{s2}</div></div>
  <div class="sum-c"><div class="q">③ 알맞은 자리에 있나?</div><div class="a">{a3}</div><div class="s">{s3}</div></div>
 </div>
 <div class="sum-k">정리하면, <b>이용객 수만 보고 판단하면 안 돼요.</b> 언제 비는지와 대안이 얼마나 먼지를 같이 보고,
 후보부터 현장을 살펴봐요.</div>
 <div class="sum-l"><b>데이터의 한계</b> 2026년 10월 한 달 자료예요. 내릴 때 카드를 안 찍은 사람은 빠지고, 거리는 직선거리예요.
 20명 기준은 공식 기준이 아니고, 옮길 자리는 앞뒤 정류장 한가운데만 제시했어요. <span>(자세한 내용은 ④ 탭)</span></div>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["어디에 있나", "왜 비었을까", "알맞은 자리에 있나", "데이터는 이렇게"])

# ======================= 탭 1: 어디에 있나 =======================
with tab1:
    # ---- 그래프 1: 지도 ----
    section("01", f"{where} 정류장 {n_all:,}곳 중 {n_ghost:,}곳은 하루 {ghost_max}명도 안 탄다",
            "회색 점은 모든 정류장, 파란 점은 썰렁한 정류장이에요. 점에 마우스를 올리면 이름과 이용객 수가 나와요.")
    with st.container(key="chart_bar_map"):
        bar_title("이 지도에만 걸리는 조건")
        m1, m2, _ = st.columns([1, 1, 2])
        show_all = m1.toggle("일반 정류장도 회색으로 보기", True)
        dot = m2.selectbox("썰렁한 정류장 점 크기", ["보통", "크게"], index=1)
    fig = go.Figure()
    if show_all:
        others = d[~d["유령"]]
        fig.add_trace(go.Scattermap(lat=others["Y좌표"], lon=others["X좌표"], mode="markers", name="일반 정류장",
                                    marker=dict(size=4, color=GRAY, opacity=0.55), hoverinfo="skip"))
    fig.add_trace(go.Scattermap(
        lat=ghosts["Y좌표"], lon=ghosts["X좌표"], mode="markers", name=f"썰렁한 정류장 (하루 {ghost_max}명 이하)",
        marker=dict(size=11 if dot == "크게" else 8, color=BLUE),
        customdata=ghosts[["정류소명", "구", "승하차", "걷는시간_분"]].values,
        hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>하루 %{customdata[2]:.1f}명<br>"
                      "대안 정류장까지 걸어서 %{customdata[3]:.1f}분<extra></extra>"))
    center = ({"lat": 37.5625, "lon": 126.98} if pick_gu == "서울 전체" else {"lat": d["Y좌표"].mean(), "lon": d["X좌표"].mean()}) if n_all else {"lat": 37.562, "lon": 126.98}
    fig.update_layout(map=dict(style="white-bg", center=center, zoom=10 if pick_gu == "서울 전체" else 12,
                               layers=[{"source": GU, "type": "fill", "color": "#f3f5f9", "below": "traces"},
                                       {"source": GU, "type": "line", "color": "#9aa4b2", "line": {"width": 1}, "below": "traces"}]),
                      height=680, margin=dict(l=0, r=0, t=0, b=0), legend=dict(y=0.99, x=0.01, bgcolor="rgba(255,255,255,0.85)"))
    # 확대는 자유롭게, 축소는 서울 전체가 보이는 크기까지만. 끌어도 서울 밖으로는 못 나간다.
    # 움직일 수 있는 범위를 처음 화면 크기와 거의 같게 잡는다.
    # 범위가 화면보다 크면 끌었을 때 서울이 한쪽으로 밀려 잘리고, 작으면 처음부터 강제로 확대되어 잘린다.
    fig.update_layout(map_bounds=dict(west=126.50, east=127.46, south=37.355, north=37.77))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displayModeBar": True, "displaylogo": False,
                                                   "modeBarButtons": [["resetViewMap"]]})
    st.markdown('<p class="foot">휠로 확대할 수 있어요. 위치가 틀어지면 지도 오른쪽 위의 집 모양 단추를 누르면 처음 화면으로 돌아가요.</p>',
                unsafe_allow_html=True)

    # ---- 그래프 2: 구별 막대 ----
    gu = base.groupby("구").agg(전체=("유령", "size"), 유령=("유령", "sum")).drop("서울 밖", errors="ignore").reset_index()
    cand_by_gu = base[base["유령"] & base["대안가까움"]].groupby("구").size()
    gu["합치거나 옮길 후보"] = gu["구"].map(cand_by_gu).fillna(0).astype(int)
    gu["지켜야 할 정류장"] = gu["유령"] - gu["합치거나 옮길 후보"]
    gu["비율"] = gu["유령"] / gu["전체"] * 100
    corr = gu["전체"].corr(gu["유령"]) if len(gu) > 2 else float("nan")
    top_ratio = gu.sort_values("비율", ascending=False).iloc[0]
    zero = gu[gu["유령"] == 0]["구"].tolist()
    section("02-1", "구마다 썰렁한 정류장은 몇 곳일까",
            "막대는 구별 썰렁한 정류장 수예요. 파랑은 합치거나 옮길 후보, 주황은 지켜야 할 정류장이고, "
            "끝의 글자는 그 구 전체 정류장 중 몇 곳인지예요.")
    with st.container(key="chart_bar_gu"):
        bar_title("이 그래프에만 걸리는 조건")
        s1, s2, _ = st.columns([1, 1, 2])
        view = s1.selectbox("무엇을 볼까?", ["썰렁한 정류장 전체 (파랑 + 주황)", "지켜야 할 정류장만 (주황)"],
                            help="주황은 수가 적어서 전체와 같이 보면 얇아요. '지켜야 할 정류장만'을 고르면 눈금이 주황에 맞춰 커져요.")
        sort_by = s2.selectbox("정렬", ["썰렁한 정류장 많은 순", "지켜야 할 정류장 많은 순", "썰렁한 정류장 비율 높은 순", "전체 정류장 많은 순"])
    key = {"썰렁한 정류장 많은 순": "유령", "지켜야 할 정류장 많은 순": "지켜야 할 정류장",
           "썰렁한 정류장 비율 높은 순": "비율", "전체 정류장 많은 순": "전체"}[sort_by]
    only_keep = view.startswith("지켜야")
    if only_keep:
        gu = gu[gu["지켜야 할 정류장"] > 0]
        key = "지켜야 할 정류장" if key in ("유령", "비율") else key
    gu = gu.sort_values([key, "유령"])
    ylab = [f"▶ {g}" if g == pick_gu else g for g in gu["구"]]
    fig2 = go.Figure()
    series = [("지켜야 할 정류장", ORANGE)] if only_keep else [("합치거나 옮길 후보", BLUE), ("지켜야 할 정류장", ORANGE)]
    for name, color in series:
        fig2.add_trace(go.Bar(
            x=gu[name], y=ylab, orientation="h",
            name=f"{name} ({'걸어서 ' + str(walk_max) + '분 이내 대안' if color == BLUE else '대안까지 ' + str(walk_max) + '분 넘음'})",
            marker=dict(color=color, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>" + name + " %{x}곳<extra></extra>"))
    if only_keep:
        labels2 = [f"   {k}곳 (썰렁 {g}곳 중)" for k, g in zip(gu["지켜야 할 정류장"], gu["유령"])]
        xend = gu["지켜야 할 정류장"]
    else:
        labels2 = [f"   전체 {t:,}곳 중 {g}곳 ({r:.1f}%)" + (f" · 주황 {k}곳" if k else "")
                   for t, g, r, k in zip(gu["전체"], gu["유령"], gu["비율"], gu["지켜야 할 정류장"])]
        xend = gu["유령"]
    fig2.add_trace(go.Scatter(x=xend, y=ylab, mode="text", showlegend=False, hoverinfo="skip", text=labels2,
                              textposition="middle right", textfont=dict(size=12, color=MUTED), cliponaxis=False))
    xmax = max(1, xend.max()) if len(gu) else 1
    fig2.update_layout(barmode="stack", height=max(300, 28 * len(gu) + 80), bargap=0.3,
                       xaxis=dict(title="지켜야 할 정류장 수 (곳)" if only_keep else "썰렁한 정류장 수 (곳)",
                                  range=[0, xmax * (1.9 if only_keep else 1.75) + 0.5], dtick=1 if only_keep else None),
                       yaxis=dict(title=None), legend=dict(orientation="h", y=1.04, x=0, traceorder="normal"))
    st.plotly_chart(fig2, width="stretch", config=CHART_CFG)
    if pick_gu != "서울 전체":
        st.markdown(f'<p class="foot">▶ 표시가 고른 구({pick_gu})예요. 이 그래프는 비교를 위해 늘 서울 전체 구를 보여 줘요.</p>',
                    unsafe_allow_html=True)

    # ---- 그래프 02-2: 전체 정류장 수 × 썰렁한 정류장 수 (산점도 + 추세선) ----
    rel = (base[base["구"] != "서울 밖"].groupby("구")
           .agg(전체=("유령", "size"), 유령=("유령", "sum")).reset_index())
    slope, intercept = np.polyfit(rel["전체"], rel["유령"], 1) if len(rel) > 2 else (0.0, 0.0)
    rel["추세"] = slope * rel["전체"] + intercept
    rel["벗어남"] = rel["유령"] - rel["추세"]
    sd = rel["벗어남"].std()
    rel["유독"] = rel["벗어남"] > sd  # 추세선보다 표준편차 1개 이상 위에 있는 구
    corr = rel["전체"].corr(rel["유령"]) if len(rel) > 2 else float("nan")
    strength = "뚜렷한 편" if corr >= 0.7 else ("어느 정도 있지만 흩어진 편" if corr >= 0.4 else "약한 편")
    odd = rel[rel["유독"]].sort_values("벗어남", ascending=False)
    odd_names = "·".join(odd["구"].head(3))
    if corr >= 0.4:
        title22 = (f"정류장이 많은 구가 썰렁한 정류장도 많은 편이지만, {odd_names}는 그보다 더 많다" if len(odd)
                   else "정류장이 많은 구일수록 썰렁한 정류장도 많은 편이다")
    else:
        title22 = "정류장 수와 썰렁한 정류장 수는 뚜렷한 관계가 없다"
    section("02-2", title22,
            "점 하나가 자치구 하나예요. 가로는 구의 전체 정류장 수, 세로는 썰렁한 정류장 수, 점선은 둘의 관계를 나타낸 추세선이에요. "
            "점들이 추세선을 따라 오른쪽 위로 모이면 정류장이 많은 구일수록 썰렁한 정류장도 많다는 뜻이고, 흩어져 있으면 뚜렷한 관계가 없다는 뜻이에요. "
            f"지금 상관계수는 {corr:.2f}로 관계가 {strength}예요. "
            f"추세선보다 유독 위에 있는 구는 {', '.join(odd['구']) if len(odd) else '없어요'}" + ("예요." if len(odd) else ""))

    xmin_r, xmax_r = max(0, rel["전체"].min() - 40), rel["전체"].max() * 1.06
    ymax_r = max(rel["유령"].max(), slope * xmax_r + intercept) * 1.15 + 2
    # 이름표가 점이나 다른 이름표와 겹치지 않게 위/아래/오른쪽/왼쪽 중 빈자리를 고른다
    px_x, px_y = (xmax_r - xmin_r) / 950, (ymax_r + 3) / 400
    placed = [(x - 6 * px_x, y - 6 * px_y, x + 6 * px_x, y + 6 * px_y) for x, y in zip(rel["전체"], rel["유령"])]
    positions = {}
    for r in rel.sort_values("유령", ascending=False).itertuples():
        w, h = len(r.구) * 13 * px_x, 15 * px_y
        cands = {"top center": (r.전체 - w / 2, r.유령 + 8 * px_y), "bottom center": (r.전체 - w / 2, r.유령 - 8 * px_y - h),
                 "middle right": (r.전체 + 9 * px_x, r.유령 - h / 2), "middle left": (r.전체 - 9 * px_x - w, r.유령 - h / 2)}
        choice = "top center"
        for pos, (x0, y0) in cands.items():
            box = (x0, y0, x0 + w, y0 + h)
            if all(box[2] < q[0] or box[0] > q[2] or box[3] < q[1] or box[1] > q[3] for q in placed):
                choice = pos
                break
        x0, y0 = cands[choice]
        placed.append((x0, y0, x0 + w, y0 + h))
        positions[r.구] = choice

    fig_r = go.Figure()
    fig_r.add_trace(go.Scatter(
        x=[xmin_r, xmax_r], y=[slope * xmin_r + intercept, slope * xmax_r + intercept], mode="lines",
        name=f"추세선 (상관계수 {corr:.2f})", line=dict(color=INK, dash="dash", width=2), hoverinfo="skip"))
    sizes = [17 if g_ == pick_gu else 13 for g_ in rel["구"]]
    fig_r.add_trace(go.Scatter(
        x=rel["전체"], y=rel["유령"], mode="markers+text", name="자치구",
        text=rel["구"], textposition=[positions[g_] for g_ in rel["구"]], textfont=dict(size=12, color=INK),
        marker=dict(size=sizes, color=[NAVY if g_ == pick_gu else (ORANGE if u else "#9aa4b2")
                                       for g_, u in zip(rel["구"], rel["유독"])],
                    line=dict(color="white", width=2)),
        showlegend=False,
        customdata=rel[["추세"]].values,
        hovertemplate="<b>%{text}</b><br>전체 %{x}곳 · 썰렁 %{y}곳<br>추세선대로라면 %{customdata[0]:.1f}곳<extra></extra>"))
    for nm, colr in ((f"추세선보다 유독 많은 구 ({len(odd)}곳)", ORANGE), ("다른 구", "#9aa4b2")):
        fig_r.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm,
                                   marker=dict(size=12, color=colr, line=dict(color="white", width=2))))
    fig_r.update_layout(height=520, margin=dict(l=0, r=10, t=40, b=0),
                        xaxis=dict(title="구의 전체 버스 정류장 수 (곳)", range=[xmin_r, xmax_r]),
                        yaxis=dict(title="구의 썰렁한 정류장 수 (곳)", range=[-3, ymax_r]),
                        legend=dict(orientation="h", y=1.08, x=0, traceorder="normal"))
    st.plotly_chart(fig_r, width="stretch", config=CHART_CFG)
    if pick_gu != "서울 전체":
        st.markdown(f'<p class="foot">진한 큰 점이 고른 구({pick_gu})예요.</p>', unsafe_allow_html=True)

# ======================= 탭 2: 왜 비었을까 =======================
with tab2:
    typed = d[d["유형"].notna()]

    # ---- 그래프 03-1: 정류장 하나의 10월 날짜별 이용객 (line) ----
    section("03-1", "날짜별로 보면 이유가 보인다",
            "정류장 하나를 골라 10월 한 달 하루 이용객을 선으로 그렸어요. 회색 띠는 주말과 연휴예요. "
            "회사·학교 앞 정류장은 평일엔 사람이 많다가 회색 띠마다 뚝 떨어져요. 늘 쓸모없는 게 아니라 특정 날에만 비는 거예요.")
    cand = typed[typed["NODE_ID"].isin(set(DAILY["NODE_ID"]))].copy()
    cand["표시"] = cand["정류소명"] + " (" + cand["구"] + " · " + cand["ARS_ID"] + ") · " + cand["유형"].astype(str)
    cand = cand.sort_values(["유형", "평일승하차"], ascending=[True, False])
    with st.container(key="chart_bar_line"):
        bar_title("이 그래프에만 걸리는 조건")
        l1, l2, _ = st.columns([1.2, 2, 0.8])
        line_type = l1.selectbox("유형", TYPE_ORDER, index=2, key="line_type")
        opts = cand[cand["유형"] == line_type]
        if line_type == TYPE_ORDER[2]:
            opts = opts.sort_values("평일승하차", ascending=False)
        elif line_type == TYPE_ORDER[3]:
            opts = opts.sort_values("주말승하차", ascending=False)
        labels_l = opts["표시"].tolist()
        default_i = next((i for i, t in enumerate(labels_l) if t.startswith("대륭테크노타운12차")), 0)
        pick_stop = l2.selectbox("정류장 고르기 (유형 안에서 차이가 큰 순)", labels_l, index=default_i if labels_l else None,
                                 key="line_stop") if labels_l else None
    if pick_stop:
        row = opts[opts["표시"] == pick_stop].iloc[0]
        ser = (DAILY[DAILY["NODE_ID"] == row["NODE_ID"]].set_index("날짜")["승하차"]
               .reindex(pd.date_range("2026-10-01", "2026-10-31")))  # 10/27은 자료가 없어 빈칸
        off = [dd_ for dd_ in ser.index if dd_.dayofweek >= 5 or dd_ in HOLIDAYS]
        figl = go.Figure()
        for dd_ in off:
            figl.add_vrect(x0=dd_ - pd.Timedelta(hours=12), x1=dd_ + pd.Timedelta(hours=12),
                           fillcolor="#e9edf4", line_width=0, layer="below")
        groups, cur = [], []
        for dd_ in off:
            if cur and (dd_ - cur[-1]).days > 1:
                groups.append(cur)
                cur = []
            cur.append(dd_)
        if cur:
            groups.append(cur)
        for g in groups:
            figl.add_annotation(x=g[0] + (g[-1] - g[0]) / 2, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                                text="연휴" if any(x in HOLIDAYS for x in g) else "주말", font=dict(color=MUTED, size=12))
        figl.add_trace(go.Scatter(
            x=ser.index, y=ser.values, mode="lines+markers", connectgaps=False, name=row["정류소명"],
            line=dict(color=TYPE_COLOR[row["유형"]], width=3),
            marker=dict(size=8, color=TYPE_COLOR[row["유형"]], line=dict(color="white", width=1.5)),
            hovertemplate="10월 %{x|%d}일<br>%{y}명<extra></extra>"))
        figl.add_annotation(x=pd.Timestamp("2026-10-27"), y=0.5, yref="paper", text="자료 없음", showarrow=False,
                            font=dict(color=MUTED, size=11))
        figl.update_layout(height=380, showlegend=False, margin=dict(l=0, r=10, t=40, b=0),
                           xaxis=dict(range=[pd.Timestamp("2026-09-30 12:00"), pd.Timestamp("2026-10-31 12:00")],
                                      dtick=86400000, tickformat="%d", title="10월 (일)"),
                           yaxis=dict(title="하루 승하차 (명)", rangemode="tozero"))
        st.plotly_chart(figl, width="stretch", config=CHART_CFG)
        st.markdown(f'<p class="foot">{row["정류소명"]}({row["구"]}): 평일 하루 평균 {row["평일승하차"]:.0f}명, '
                    f'주말·연휴 하루 평균 {row["주말승하차"]:.0f}명</p>', unsafe_allow_html=True)

    # ---- 그래프 03-2: 어느 날 기준으로 세느냐에 따라 유령 수가 달라진다 ----
    wd_tot = d["평일승하차"] <= ghost_max
    we_tot = d["주말승하차"] <= ghost_max
    all_tot = (d["전체_승차"] + d["전체_하차"]) <= ghost_max
    n_wd, n_all30, n_we = int(wd_tot.sum()), int(all_tot.sum()), int(we_tot.sum())
    hidden = int((we_tot & ~all_tot).sum())
    section("03-2", "이런 정류장은 얼마나 될까: 평일과 주말을 나눠 세면 달라진다",
            f"같은 기준(하루 {ghost_max}명 이하)인데 어느 날로 세느냐에 따라 썰렁한 정류장 수가 달라요. "
            f"평일로 세면 {n_wd:,}곳, 주말·공휴일로 세면 {n_we:,}곳이에요. "
            f"주말엔 썰렁한데 30일 평균으로는 잡히지 않는 정류장이 <b>{hidden:,}곳</b>이에요. "
            "그래서 아래에서는 평일과 주말을 나눠 유형을 만들었어요.")
    labels0 = ["평일만 보면", "30일 평균으로 보면", "주말·공휴일만 보면"]
    vals0 = [n_wd, n_all30, n_we]
    fig0 = go.Figure(go.Bar(
        x=labels0, y=vals0, marker=dict(color=["#9aa4b2", BLUE, AQUA], line=dict(width=0)),
        text=[f"{v:,}곳" for v in vals0], textposition="outside", textfont=dict(size=14, color=INK), cliponaxis=False,
        hovertemplate="%{x}<br>썰렁한 정류장 %{y:,}곳<extra></extra>"))
    fig0.update_layout(height=340, showlegend=False, bargap=0.45, margin=dict(l=0, r=10, t=30, b=0),
                       yaxis=dict(title=f"썰렁한 정류장 수 (하루 {ghost_max}명 이하, 곳)", range=[0, max(vals0 + [1]) * 1.2]),
                       xaxis=dict(title=None))
    st.plotly_chart(fig0, width="stretch", config=CHART_CFG)
    st.markdown('<p class="foot">평일 19일, 주말·공휴일 11일(10/3, 10/5 대체공휴일, 10/9 포함), 30일 평균은 둘을 합친 값이에요. '
                '10/27은 원본에 자료가 없어요.</p>', unsafe_allow_html=True)

    cnt = typed["유형"].value_counts().reindex(TYPE_ORDER, fill_value=0)
    biggest = cnt.idxmax() if cnt.sum() else TYPE_ORDER[0]
    section("03-3", "썰렁한 정류장이라고 다 같은 이유로 비지는 않는다",
            f"평일과 주말을 따로 보면 이유가 보여요. 평일 또는 주말 하루 {ghost_max}명 이하인 정류장 {int(cnt.sum()):,}곳 중 "
            f"가장 많은 유형은 <b>{biggest}</b>({cnt[biggest]:,}곳)이에요.")

    def example(t):
        x = typed[typed["유형"] == t]
        if x.empty:
            return "해당 정류장 없음"
        if t == TYPE_ORDER[2]:
            r = x.loc[x["평일승하차"].idxmax()]
            return f"예: {r.정류소명}({r.구})<br>평일 {r.평일승하차:.0f}명 · 주말 {r.주말승하차:.0f}명"
        if t == TYPE_ORDER[3]:
            r = x.loc[x["주말승하차"].idxmax()]
            return f"예: {r.정류소명}({r.구})<br>평일 {r.평일승하차:.0f}명 · 주말 {r.주말승하차:.0f}명"
        if t == TYPE_ORDER[0]:
            r = x.loc[x["앞뒤최소거리_m"].idxmin()]
            return f"예: {r.정류소명}({r.구})<br>{r.앞뒤최소거리_m:.0f}m 옆에 같은 노선 정류장"
        r = x.loc[x["앞뒤최소거리_m"].idxmax()]
        return f"예: {r.정류소명}({r.구})<br>대안까지 걸어서 {r.걷는시간_분:.0f}분"

    DESC = {TYPE_ORDER[0]: "평일·주말 모두 비고, 걸어서 몇 분 안에 같은 노선 정류장이 있어요.",
            TYPE_ORDER[1]: "평일·주말 모두 비지만, 합치거나 옮기면 한참 걸어야 해요.",
            TYPE_ORDER[2]: "평일엔 사람이 있어요. 회사·학교 앞처럼 쓰임새가 분명한 곳이에요.",
            TYPE_ORDER[3]: "주말엔 사람이 있어요. 공원·산·경기장 입구 같은 곳이에요."}
    cards = "".join(f'<div class="card" style="--c:{TYPE_COLOR[t]}"><div class="t">{t}</div>'
                    f'<div class="n">{cnt[t]:,}<small>곳</small></div><div class="e">{DESC[t]}</div>'
                    f'<div class="e" style="margin-top:6px;color:#1f2733">{example(t)}</div></div>' for t in TYPE_ORDER)
    st.markdown(f'<div class="cards">{cards}</div>', unsafe_allow_html=True)

    fig3 = go.Figure(go.Bar(
        x=cnt.values, y=cnt.index, orientation="h",
        marker=dict(color=[TYPE_COLOR[t] for t in cnt.index], line=dict(color="white", width=2)),
        text=[f"  {v:,}곳" for v in cnt.values], textposition="outside", textfont=dict(color=INK, size=13), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x}곳<extra></extra>"))
    fig3.update_layout(height=260, yaxis=dict(autorange="reversed", title=None),
                       xaxis=dict(title="정류장 수 (곳)", range=[0, max(1, cnt.max()) * 1.18]), showlegend=False)
    st.plotly_chart(fig3, width="stretch", config=CHART_CFG)

    # ---- 그래프 03-4: 어떤 버스가 서는 정류장이 유령이 될까 ----
    vk = (d.groupby("노선종류").agg(전체=("유령", "size"), 유령=("유령", "sum"))
          .reindex(VILLAGE_ORDER + ["노선 정보 없음"]).dropna().astype(int))
    vk = vk[vk["전체"] > 0]
    vk["비율"] = vk["유령"] / vk["전체"] * 100
    v_n = int(vk.loc[VILLAGE_ORDER[0], "유령"]) if VILLAGE_ORDER[0] in vk.index else 0
    v_share = v_n / n_ghost * 100 if n_ghost else 0
    if village == "빼고 보기":
        sub4 = ("지금은 위쪽 조건에서 마을버스만 서는 정류장을 뺐어요. '포함'으로 바꾸면 그 정류장들이 다시 들어와요. "
                f"남은 썰렁한 정류장은 {n_ghost:,}곳이에요.")
    else:
        sub4 = (f"{where} 썰렁한 정류장 {n_ghost:,}곳 중 <b>{v_n:,}곳({v_share:.0f}%)</b>은 마을버스만 서는 정류장이에요. "
                "원은 썰렁한 정류장이 어떤 종류로 나뉘는지, 오른쪽 글은 그 종류 정류장 중 몇 %가 썰렁한 정류장인지예요. "
                "일반 버스가 하나라도 서는 정류장은 썰렁해지는 일이 드물어요.")
    section("03-4", "썰렁한 정류장은 대부분 마을버스 정류장이다" if village == "포함" and v_share >= 50
            else "어떤 버스가 서는 정류장이 썰렁할까", sub4)
    vk = vk[vk["유령"] > 0]
    if len(vk) == 0:
        st.info("지금 조건에서는 썰렁한 정류장이 없어요.")
    else:
        pie_col, txt_col = st.columns([1.1, 1])
        pie_colors = {VILLAGE_ORDER[0]: BLUE, VILLAGE_ORDER[1]: "#c9ced6", VILLAGE_ORDER[2]: "#9aa4b2", "노선 정보 없음": "#e3e7ee"}
        fig_v = go.Figure(go.Pie(
            labels=vk.index, values=vk["유령"], hole=0.58, sort=False, direction="clockwise", rotation=0,
            marker=dict(colors=[pie_colors[k] for k in vk.index], line=dict(color="white", width=3)),
            texttemplate="%{value:,}곳", textposition="outside", textfont=dict(size=14, color=INK),
            hovertemplate="<b>%{label}</b><br>썰렁 %{value:,}곳 (%{percent})<extra></extra>"))
        top = vk["유령"].idxmax()
        fig_v.add_annotation(text=f"<b>{vk.loc[top, '유령'] / vk['유령'].sum() * 100:.0f}%</b><br>"
                                  f"<span style='font-size:13px'>{top.replace(' 서는 정류장', '')}</span>",
                             x=0.5, y=0.5, showarrow=False, font=dict(size=30, color=NAVY))
        fig_v.update_layout(height=360, showlegend=True, margin=dict(l=10, r=10, t=20, b=10),
                            legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        pie_col.plotly_chart(fig_v, width="stretch", config=CHART_CFG)
        # 파이는 '유령 중 몫'만 보여 주므로, '그 종류 정류장 중 몇 %가 유령인지'는 옆에 글로 붙인다
        rows = "".join(
            f'<div class="vrow"><i style="background:{pie_colors[k]}"></i><div><b>{k}</b><br>'
            f'전체 {t:,}곳 중 {g:,}곳이 썰렁 <span class="pct">({r:.1f}%)</span></div></div>'
            for k, t, g, r in zip(vk.index, vk["전체"], vk["유령"], vk["비율"]))
        txt_col.markdown(f'<div class="vbox"><div class="vh">그 종류 정류장 중 썰렁한 곳은 몇 %일까?</div>{rows}</div>',
                         unsafe_allow_html=True)
    st.markdown('<p class="foot">마을버스는 구 이름으로 시작하는 노선(예: 종로13, 강서05)으로 나눴어요. '
                '마을버스도 교통카드로 타면 같은 승하차 자료에 잡혀요.</p>', unsafe_allow_html=True)

# ======================= 탭 3: 알맞은 자리에 있나 =======================
    # ---- 그래프 03-5: 구 × 유형 (heatmap) ----
    hm_src = base[base["유형"].notna() & (base["구"] != "서울 밖")]
    hm = pd.crosstab(hm_src["구"], hm_src["유형"]).reindex(columns=TYPE_ORDER, fill_value=0)
    hm = hm.loc[hm.sum(axis=1).sort_values().index]
    section("03-5", "유형별 정류장 목록",
            "유형을 고르면 그 유형에 속한 정류장을 볼 수 있어요. 구마다 유형이 어떻게 나뉘는지는 아래 펼치기 칸의 히트맵으로 볼 수 있어요.")
    hm_y = [f"▶ {g}" if g == pick_gu else g for g in hm.index]
    figh = go.Figure(go.Heatmap(
        z=hm.values, x=[c.replace(", ", ",<br>") for c in hm.columns], y=hm_y,
        text=hm.astype(str).where(hm > 0, "").values, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[0, "#f4f7fc"], [0.15, "#cfe2fb"], [0.5, "#6fa8ec"], [1, NAVY]], xgap=3, ygap=3,
        colorbar=dict(title="정류장 수", thickness=12), hovertemplate="<b>%{y}</b> · %{x}<br>%{z}곳<extra></extra>"))
    figh.update_layout(height=max(500, 28 * len(hm) + 90), margin=dict(l=0, r=10, t=70, b=0),
                       xaxis=dict(side="top", showgrid=False), yaxis=dict(showgrid=False))
    with st.expander("구 × 유형 히트맵 보기 (눌러서 펼치기): 칸이 진할수록 정류장이 많아요"):
        st.plotly_chart(figh, width="stretch", config=CHART_CFG)

    with st.container(key="chart_bar_type"):
        bar_title("아래 목록에만 걸리는 조건")
        t1, _ = st.columns([1.3, 2.7])
        pick_type = t1.selectbox("어떤 유형의 정류장을 볼까?", TYPE_ORDER, index=2)
    lst = typed[typed["유형"] == pick_type].copy()
    sort_col = {TYPE_ORDER[0]: ("앞뒤최소거리_m", True), TYPE_ORDER[1]: ("앞뒤최소거리_m", False),
                TYPE_ORDER[2]: ("평일승하차", False), TYPE_ORDER[3]: ("주말승하차", False)}[pick_type]
    lst = lst.sort_values(sort_col[0], ascending=sort_col[1])
    st.dataframe(lst[["정류소명", "구", "평일승하차", "주말승하차", "걷는시간_분", "노선수"]].rename(columns={
        "정류소명": "정류장", "평일승하차": "평일 하루 승하차", "주말승하차": "주말 하루 승하차",
        "걷는시간_분": "대안까지 걷는 시간(분)", "노선수": "노선 수"}).round(1),
        hide_index=True, width="stretch", height=300)

with tab3:
    walk = ghosts["걷는시간_분"].dropna()
    edges = [0, 1, 2, 3, 4, 5, 6, 8, 10_000]
    labels = ["1분 이내", "1~2분", "2~3분", "3~4분", "4~5분", "5~6분", "6~8분", "8분 넘음"]
    binned = pd.cut(walk, edges, labels=labels, include_lowest=True).value_counts().reindex(labels, fill_value=0)
    upper = [edges[i + 1] for i in range(len(labels))]
    in_near = int(sum(v for v, u in zip(binned.values, upper) if u <= walk_max))
    # 노선이 여러 개 서는 정류장: 기준을 '모든 노선'으로 바꿔도 결과가 달라지는지 바로 보여 준다
    _w = ghosts.dropna(subset=["걷는시간_분"])
    n_multi = int((_w["노선수"] > 1).sum()) if "노선수" in _w else 0
    near_one = int((_w["앞뒤최소거리_m"] / WALK_M_PER_MIN <= walk_max).sum())
    near_all = int((_w["모든노선대안_m"] / WALK_M_PER_MIN <= walk_max).sum())
    multi_note = (f"노선이 2개 이상 서는 곳은 {n_multi:,}곳이에요. 모든 노선에서 대안이 가까워야 한다고 봐도 {near_all:,}곳"
                  f"(한 노선 기준 {near_one:,}곳)이라 {'결과가 그대로예요.' if near_all == near_one else '조금 달라져요.'}")
    section("04", f"썰렁한 정류장 {len(walk):,}곳 중 {in_near:,}곳은 걸어서 {walk_max}분 안에 같은 버스를 탈 수 있다",
            f"정류장을 합치거나 옮기면 같은 노선의 앞 또는 뒤 정류장까지 걸어가야 해요. 그 거리를 분당 {WALK_M_PER_MIN}m로 걸었을 때의 시간이에요. "
            f"파랑은 {walk_max}분 이내(합치거나 옮길 후보), 주황은 {walk_max}분 넘게 걸리는 곳(지켜야 할 정류장)이에요. "
            f"그중 {int(binned.iloc[0]):,}곳은 1분(80m) 안에 다른 정류장이 있어 사실상 겹쳐요. "
            + multi_note)
    # ---- 펼치기: 썰렁한 정류장 하나를 골라 안내판 + 노선 선 그림으로 보기 ----
    with st.expander("🚏 정류장 하나를 골라 보기: 이 정류장을 합치거나 옮기면 어디까지 걸어야 할까? (눌러서 펼치기)"):
        ROUTES = load_routes()
        NB = load_neighbors()
        pick_list = ghosts.sort_values("승하차")
        if pick_list.empty:
            st.info("지금 조건에는 썰렁한 정류장이 없어요.")
        else:
            lbls = (pick_list["정류소명"] + " (" + pick_list["구"] + " · " + pick_list["ARS_ID"] + ")").tolist()
            default_card = next((i for i, t in enumerate(lbls) if t.startswith("형제봉입구")), 0)
            chosen = st.selectbox("정류장 고르기 (이용객 적은 순)", lbls, index=default_card, key="card_stop")
            row = pick_list.iloc[lbls.index(chosen)]
            rts = ROUTES.get(row["NODE_ID"], [])

            def route_color(n):
                if n.startswith("N"):
                    return "#1d3f7a"   # 심야
                if not n[:1].isdigit():
                    return "#5bb025"   # 마을버스(구 이름으로 시작)
                if len(n) == 2:
                    return "#f2b705"   # 순환
                if len(n) == 3:
                    return "#3b6fc4"   # 간선
                if n.startswith("9"):
                    return "#e6443a"   # 광역
                return "#5bb025"       # 지선

            nb = NB[NB["NODE_ID"] == row["NODE_ID"]].copy()
            nb["가까운쪽"] = nb[["앞_거리", "뒤_거리"]].min(axis=1)
            main = nb.sort_values("가까운쪽").iloc[0] if len(nb) else None
            main_rt = main["노선명"] if main is not None else (rts[0] if rts else "-")
            mc = route_color(main_rt)
            others = [n for n in rts if n != main_rt]
            more = "".join(f'<div><b style="color:{route_color(n)}">{n}</b><span>같은 정류장</span></div>' for n in others[:5])
            ars = f"{row['ARS_ID'][:2]}-{row['ARS_ID'][2:]}"
            kind = "합치거나 옮길 후보" if row["대안가까움"] else "지켜야 할 정류장"
            st.markdown(f"""
<div class="bis2">
  <div class="brand">서울의 썰렁한 버스 정류장 · {row['구']}</div>
  <div class="grid">
    <div class="box"><div class="lab">이 정류장<br>하루 승하차</div>
      <div class="big" style="color:{mc}">{main_rt}</div>
      <div class="low"><span class="amber">하루 {row['승하차']:.1f}명</span><span class="slash">/ 평일 {row['평일승하차']:.1f}명</span></div></div>
    <div class="box"><div class="lab">대안 정류장까지<br>걸어서</div>
      <div class="big" style="color:#ffffff">{row['걷는시간_분']:.1f}<span style="font-size:1.6rem">분</span></div>
      <div class="low"><span class="amber">약 {row['앞뒤최소거리_m']:.0f}m</span><span class="slash">/ 주말 {row['주말승하차']:.1f}명</span></div></div>
    <div class="side">
      <div>🏷 {kind}</div>
      <div>🚌 지나가는 노선 {int(row['노선수'])}개</div>
      <div>📍 {row['정류소명']}</div>
    </div>
  </div>
  <div class="more">{more}</div>
  <div class="ars">{ars}</div>
</div>""", unsafe_allow_html=True)

            if main is not None:
                def short(x):
                    x = x if isinstance(x, str) else "(기점·종점)"
                    return x if len(x) <= 9 else x[:8] + "…"

                def seg(dist):
                    return f"{dist:.0f}m · 걸어서 {dist / WALK_M_PER_MIN:.1f}분" if pd.notna(dist) else "-"
                pd_, nd_ = main["앞_거리"], main["뒤_거리"]
                near_prev = pd.notna(pd_) and (pd.isna(nd_) or pd_ <= nd_)
                svg = f"""<svg viewBox="0 0 900 150" width="100%" role="img" aria-label="{main_rt}번 노선에서 이 정류장과 앞뒤 정류장">
<line x1="30" y1="62" x2="870" y2="62" stroke="{mc}" stroke-width="10" stroke-linecap="round" opacity="0.25"/>
<line x1="150" y1="62" x2="750" y2="62" stroke="{mc}" stroke-width="10" stroke-linecap="round"/>
<text x="30" y="40" font-size="15" fill="#5b6573" font-weight="700">{main_rt}번 노선 →</text>
<text x="300" y="44" font-size="15" text-anchor="middle" fill="{'#1d3f7a' if near_prev else '#5b6573'}" font-weight="{'800' if near_prev else '500'}">{seg(pd_)}</text>
<text x="600" y="44" font-size="15" text-anchor="middle" fill="{'#1d3f7a' if not near_prev else '#5b6573'}" font-weight="{'800' if not near_prev else '500'}">{seg(nd_)}</text>
<circle cx="150" cy="62" r="13" fill="#fff" stroke="{mc}" stroke-width="5"/>
<circle cx="750" cy="62" r="13" fill="#fff" stroke="{mc}" stroke-width="5"/>
<circle cx="450" cy="62" r="22" fill="#ffc93c" stroke="#1d3f7a" stroke-width="5"/>
<path d="M440 66 q0 -14 10 -14 q10 0 10 14 v9 l-3.3 -3 l-3.3 3 l-3.4 -3 l-3.3 3 l-3.4 -3 l-3.3 3 z" fill="#fff" stroke="#1d3f7a" stroke-width="1.5"/>
<circle cx="446" cy="64" r="1.6" fill="#1d3f7a"/><circle cx="454" cy="64" r="1.6" fill="#1d3f7a"/>
<text x="150" y="105" font-size="16" text-anchor="middle" fill="#1f2733">{short(main['앞_이름'])}</text>
<text x="150" y="126" font-size="13" text-anchor="middle" fill="#8a93a0">앞 정류장</text>
<text x="450" y="112" font-size="18" text-anchor="middle" fill="#1d3f7a" font-weight="800">{short(row['정류소명'])}</text>
<text x="450" y="134" font-size="13" text-anchor="middle" fill="#8a93a0">고른 썰렁한 정류장 · 하루 {row['승하차']:.1f}명</text>
<text x="750" y="105" font-size="16" text-anchor="middle" fill="#1f2733">{short(main['뒤_이름'])}</text>
<text x="750" y="126" font-size="13" text-anchor="middle" fill="#8a93a0">뒤 정류장</text>
</svg>"""
                st.markdown(f'<div class="routeline">{svg}<p class="cap">이 정류장을 합치거나 옮기면 같은 {main_rt}번 버스를 타러 '
                            f'굵게 표시한 쪽 정류장까지 걸어가면 돼요. 거리는 직선거리예요.</p></div>', unsafe_allow_html=True)

    with st.container(key="chart_bar_walk"):
        bar_title("이 그래프에만 걸리는 조건")
        w1, _ = st.columns([1.3, 2.7])
        show_names = w1.toggle("막대 위에 정류장 수 보기", True)
    bar_colors = [BLUE if u <= walk_max else ORANGE for u in upper]
    fig4 = go.Figure(go.Bar(
        x=labels, y=binned.values, marker=dict(color=bar_colors, line=dict(color="white", width=2)),
        text=[f"{v:,}곳" for v in binned.values] if show_names else None, textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>%{y}곳<extra></extra>"))
    fig4.add_trace(go.Bar(x=[None], y=[None], marker_color=BLUE, name=f"합치거나 옮길 후보 ({walk_max}분 이내)"))
    fig4.add_trace(go.Bar(x=[None], y=[None], marker_color=ORANGE, name=f"지켜야 할 정류장 ({walk_max}분 넘음)"))
    fig4.data[0].showlegend = False
    fig4.update_layout(height=400, xaxis=dict(title="대안 정류장까지 걷는 시간", type="category"),
                       yaxis=dict(title="썰렁한 정류장 수 (곳)", range=[0, max(1, binned.max()) * 1.2]), bargap=0.25)
    st.plotly_chart(fig4, width="stretch", config=CHART_CFG)

    # ---- 04-2: 후보 주변에 학교·병원이 있나 ----
    if "학교_300m" not in ghosts.columns:
        st.warning("04-2(주변 학교·대학·병원)는 stops_facility.csv 파일이 있어야 보여요. "
                   "GitHub 저장소의 app.py와 같은 폴더에 stops_facility.csv, gu_elderly.csv, facilities.csv를 올려 주세요.")
    if "학교_300m" in ghosts.columns:
        cg = ghosts[ghosts["대안가까움"]].copy()
        sch = (cg["학교_300m"].fillna(0) > 0) | (cg.get("대학_500m", 0).fillna(0) > 0 if "대학_500m" in cg else False)
        hos = cg["병원_300m"].fillna(0) > 0
        fac_order = ["학교·대학과 병원 둘 다", "학교·대학만", "병원만", "아무것도 없음"]
        fac_n = [int((sch & hos).sum()), int((sch & ~hos).sum()), int((~sch & hos).sum()), int((~sch & ~hos).sum())]
        old_gu = int((cg["고령비율"] >= ELDER_AVG).sum()) if "고령비율" in cg.columns else 0
        section("04-2", f"후보 {len(cg):,}곳 중 {fac_n[3]:,}곳은 주변에 학교·대학·병원이 없다",
                "학교(초중고 300m, 대학 500m)나 병원(300m)이 가까우면 학생, 환자, 어르신이 쓰는 정류장일 수 있어서 더 신중하게 봐야 해요. "
                "그래서 합치거나 옮길 후보를 주변 시설로 한 번 더 나눴어요. <b>둘 다 없는 곳부터</b> 현장을 살펴보면 돼요. "
                f"후보 중 {old_gu:,}곳은 65세 이상 비율이 서울 평균({ELDER_AVG}%)보다 높은 구에 있어요.")
        st.markdown(f"""<div class="fac2">
 <div class="fc b"><div class="k">먼저 살펴볼 곳</div><div class="v">{fac_n[3]:,}<small>곳</small></div>
  <div class="d">걸어서 {walk_max}분 안에 같은 버스가 있고, 주변에 학교·대학·병원도 없어요.</div></div>
 <div class="fc o"><div class="k">신중하게 볼 곳</div><div class="v">{fac_n[0] + fac_n[1] + fac_n[2]:,}<small>곳</small></div>
  <div class="d">대안은 가깝지만 주변에 시설이 있어요.<br>학교·대학만 {fac_n[1]:,}곳 · 병원만 {fac_n[2]:,}곳 · 둘 다 {fac_n[0]:,}곳</div></div>
</div>""", unsafe_allow_html=True)
        # ---- 정류장 하나를 골라 주변 시설을 지도로 확인 ----
        with st.container(key="chart_bar_facpick"):
            bar_title("정류장 하나를 골라 주변 시설 보기")
            p1, p2 = st.columns([1.2, 2.8])
            fac_kind = p1.radio("어떤 후보?", ["신중하게 볼 곳", "먼저 살펴볼 곳"], horizontal=False)
            pool = cg[(sch | hos)] if fac_kind == "신중하게 볼 곳" else cg[~(sch | hos)]
            if fac_kind == "신중하게 볼 곳":  # 시설이 많이 모인 곳부터 보여 준다
                pool = pool.assign(_n=pool["학교_300m"].fillna(0) + pool["병원_300m"].fillna(0)
                                   + pool.get("대학_500m", 0)).sort_values(["_n", "승하차"], ascending=[False, True])
            else:
                pool = pool.sort_values("승하차")
            q = p2.text_input("정류장 이름으로 찾기", placeholder="예: 대동, 마곡, 평창", key="facpick_q").strip()
            if q:
                hit = pool[pool["정류소명"].str.contains(q, regex=False, na=False)]
                if hit.empty:
                    other = cg[cg["정류소명"].str.contains(q, regex=False, na=False)]
                    p2.caption(f"'{q}'가 들어간 정류장이 이 그룹에 없어요."
                               + (f" 다른 그룹에 {len(other)}곳 있어요. 위에서 그룹을 바꿔 보세요." if len(other) else
                                  " 합치거나 옮길 후보 243곳 중에 없는 이름이에요."))
                pool = hit
            if len(pool):
                labels_p = (pool["정류소명"] + " (" + pool["구"] + ", 하루 " + pool["승하차"].round(1).astype(str) + "명)").tolist()
                pick_i = p2.selectbox(f"정류장 ({len(pool):,}곳 · 칸에 글자를 쳐도 찾아져요)", range(len(pool)), format_func=lambda i: labels_p[i])
        if len(pool):
            row = pool.iloc[pick_i]
            FAC = load_facilities()
            lat0, lon0 = float(row["Y좌표"]), float(row["X좌표"])
            dy = (FAC["위도"] - lat0) * 111_000
            dx = (FAC["경도"] - lon0) * 111_000 * math.cos(math.radians(lat0))
            FAC = FAC.assign(거리=np.hypot(dx, dy).round(0))
            near = FAC[FAC["거리"] <= 700]
            figp = go.Figure()
            for rad, colr in ((300, "#3767B0"), (500, "#7d5bb5")):
                ang = np.linspace(0, 2 * np.pi, 73)
                figp.add_trace(go.Scattermap(
                    lat=lat0 + rad / 111_000 * np.sin(ang), lon=lon0 + rad / (111_000 * math.cos(math.radians(lat0))) * np.cos(ang),
                    mode="lines", line=dict(color=colr, width=2), hoverinfo="skip",
                    name="300m (초중고·병원 기준)" if rad == 300 else "500m (대학 기준)"))
            for kind, colr, sym in (("초중고", "#2f9e6e", "school"), ("대학", "#7d5bb5", "college"), ("병원", "#d9534f", "hospital")):
                fk = near[near["종류"] == kind]
                if len(fk):
                    figp.add_trace(go.Scattermap(lat=fk["위도"], lon=fk["경도"], mode="markers+text", name=kind,
                                                 marker=dict(size=13, color=colr), text=fk["이름"], textposition="top center",
                                                 textfont=dict(size=12, color=colr),
                                                 hovertemplate="%{text}<br>정류장에서 %{customdata:,}m<extra></extra>",
                                                 customdata=fk["거리"]))
            figp.add_trace(go.Scattermap(lat=[lat0], lon=[lon0], mode="markers+text", name="고른 정류장",
                                         marker=dict(size=18, color=ORANGE if fac_kind == "신중하게 볼 곳" else BLUE),
                                         text=[row["정류소명"]], textposition="bottom center",
                                         textfont=dict(size=14, color=INK), hoverinfo="skip"))
            figp.update_layout(map=dict(style="white-bg", center={"lat": lat0, "lon": lon0}, zoom=14.6,
                                        layers=[{"source": GU, "type": "fill", "color": "#f3f5f9", "below": "traces"},
                                                {"source": GU, "type": "line", "color": "#c9ced6", "line": {"width": 1}, "below": "traces"}]),
                               height=460, margin=dict(l=0, r=0, t=0, b=0),
                               legend=dict(y=0.99, x=0.01, bgcolor="rgba(255,255,255,0.9)"))
            mcol2, tcol2 = st.columns([1.7, 1])
            mcol2.plotly_chart(figp, width="stretch", config={"scrollZoom": True, "displaylogo": False,
                                                               "displayModeBar": True, "modeBarButtons": [["resetViewMap"]]})
            in300 = near[((near["종류"] != "대학") & (near["거리"] <= 300)) | ((near["종류"] == "대학") & (near["거리"] <= 500))]
            items = "".join(f"<li><b>{r.이름}</b> <span>{r.종류} · {int(r.거리)}m</span></li>"
                            for r in in300.sort_values("거리").itertuples()) or "<li>기준 거리 안에 학교·대학·병원이 없어요.</li>"
            tcol2.markdown(f"""<div class="vbox"><div class="vh">{row['정류소명']} 주변</div>
<ul class="faclist">{items}</ul>
<div style="color:#5b6573;font-size:0.85rem;margin-top:8px">원 안쪽(초중고·병원 300m, 대학 500m)에 있는 시설만 세었어요.
대안 정류장까지 걸어서 {row['걷는시간_분']:.1f}분이에요.</div></div>""", unsafe_allow_html=True)
        st.markdown('<p class="foot">학교는 서울 초·중·고등학교 1,313곳(전국초중등학교위치표준데이터)과 대학 캠퍼스 57곳(대학 주소를 '
                    '카카오 주소 검색으로 좌표로 바꿈, 캠퍼스가 넓어 500m), 병원은 병원급 이상 '
                    '의료기관과 보건소 685곳(서울시 병의원 위치 정보)이에요. 동네 의원은 1만 곳이 넘어 거의 모든 정류장 근처에 '
                    '있어서 뺐어요. 300m는 걸어서 약 4분 거리예요.</p>', unsafe_allow_html=True)

    # ---- 목록: 막대에 어떤 정류장이 들어 있나 ----
    with st.container(key="chart_bar_walklist"):
        bar_title("막대 속 정류장 목록")
        wl1, wl2 = st.columns([1.6, 2.4])
        groups = [f"합치거나 옮길 후보 전체 ({walk_max}분 이내)", f"지켜야 할 정류장 전체 ({walk_max}분 넘음)"] + labels
        pick_grp = wl1.selectbox("어떤 정류장을 볼까?", groups, index=1,
                                 help="위 막대 하나(걷는 시간 구간)를 고르거나, 합치거나 옮길 후보 / 지켜야 할 정류장 전체를 고를 수 있어요.")
        find = wl2.text_input("정류장 이름으로 찾기", placeholder="예: 마곡, 평창")
    gl = ghosts.dropna(subset=["걷는시간_분"]).copy()
    gl["구간"] = pd.cut(gl["걷는시간_분"], edges, labels=labels, include_lowest=True).astype(str)
    if pick_grp == groups[0]:
        gl = gl[gl["걷는시간_분"] <= walk_max]
    elif pick_grp == groups[1]:
        gl = gl[gl["걷는시간_분"] > walk_max]
    else:
        gl = gl[gl["구간"] == pick_grp]
    if find.strip():
        gl = gl[gl["정류소명"].str.contains(find.strip(), regex=False, na=False)]
    # 가장 가까운 대안 정류장 이름: 같은 노선의 앞뒤 정류장 중 더 가까운 쪽
    nbr = load_neighbors()
    nb_long = pd.concat([nbr[["NODE_ID", "노선명", "앞_이름", "앞_거리"]].set_axis(["NODE_ID", "노선", "이름", "거리"], axis=1),
                         nbr[["NODE_ID", "노선명", "뒤_이름", "뒤_거리"]].set_axis(["NODE_ID", "노선", "이름", "거리"], axis=1)]).dropna()
    nb_best = nb_long.sort_values("거리").drop_duplicates("NODE_ID")
    nb_best["대안"] = nb_best["이름"] + " (" + nb_best["노선"].str.strip() + ")"
    gl = gl.merge(nb_best[["NODE_ID", "대안"]], on="NODE_ID", how="left").sort_values("걷는시간_분", ascending=pick_grp != groups[1])
    st.markdown(f'<p class="foot">{pick_grp} · {len(gl):,}곳. 머리글을 누르면 정렬이 바뀌어요.</p>', unsafe_allow_html=True)
    fac_cols = [c for c in ("학교_300m", "대학_500m", "병원_300m", "고령비율") if c in gl.columns]
    st.dataframe(gl[["정류소명", "ARS_ID", "구", "승하차", "걷는시간_분", "대안", "노선종류"] + fac_cols].rename(columns={
        "학교_300m": "300m 안 초중고", "대학_500m": "500m 안 대학", "병원_300m": "300m 안 병원", "고령비율": "구 65세 이상 비율(%)",
        "정류소명": "정류장", "ARS_ID": "정류장 번호", "승하차": f"하루 승하차 ({basis})",
        "걷는시간_분": "대안까지 걷는 시간(분)", "대안": "가장 가까운 대안 정류장 (노선)", "노선종류": "서는 버스"}).round(1),
        hide_index=True, width="stretch", height=320)

    # ---- 04-3: 합치면? 옮기면? ----
    mg = load_merge()
    if mg is None:
        st.warning("04-3(합치면? 옮기면?)은 stops_merge.csv 파일이 있어야 보여요. app.py와 같은 폴더에 올려 주세요.")
    else:
        cm = ghosts[ghosts["대안가까움"]].copy()
        cm["NODE_ID"] = cm["NODE_ID"].astype(str)
        cm = cm.merge(mg, on="NODE_ID", how="left")
        if len(cm):
            ok = cm["합친후간격_m"] <= MERGE_GAP
            n_ok, n_mv = int(ok.sum()), int((~ok).sum())
            nofac = None
            if "학교_300m" in cm.columns:
                nofac = (cm["학교_300m"].fillna(0) == 0) & (cm["병원_300m"].fillna(0) == 0) & (cm.get("대학_500m", pd.Series(0, index=cm.index)).fillna(0) == 0)
            mv_m = cm.loc[~ok, "가운데까지_m"].mean() if n_mv else 0
            section("04-3", f"후보 {len(cm):,}곳 중 {n_ok:,}곳은 합쳐도 앞뒤 간격이 서울 보통 수준이다",
                    f"후보 정류장을 하나 빼면 앞 정류장과 뒤 정류장 사이가 얼마나 벌어지는지 쟀어요(직선거리). "
                    f"서울 버스 정류장 사이 간격은 4곳 중 3곳이 약 {MERGE_GAP}m 이하예요. 빼도 이 안이면 <b>합쳐도 무리 없음</b>, "
                    f"넘으면 간격이 너무 벌어지니 <b>옮기기 검토</b>로 나눴어요. 옮길 자리는 앞뒤 정류장의 한가운데를 출발점으로 잡았어요.")
            first = f"<br><b>그중 주변 시설도 없는 {int((ok & nofac).sum()):,}곳</b>이 가장 먼저 볼 곳이에요." if nofac is not None else ""
            st.markdown(f"""<div class="fac2">
 <div class="fc b"><div class="k">합쳐도 무리 없음</div><div class="v">{n_ok:,}<small>곳</small></div>
  <div class="d">이 정류장을 빼도 앞뒤 정류장 사이가 {MERGE_GAP}m 이하예요.{first}</div></div>
 <div class="fc o"><div class="k">옮기기 검토</div><div class="v">{n_mv:,}<small>곳</small></div>
  <div class="d">빼면 앞뒤 간격이 {MERGE_GAP}m를 넘어요.<br>앞뒤 정류장 한가운데로 옮기면 평균 <b>{mv_m:,.0f}m</b>만 움직이면 돼요.</div></div>
</div>""", unsafe_allow_html=True)
            with st.expander("정류장별로 보기 (눌러서 펼치기)"):
                cm["판정"] = np.where(ok, "합쳐도 무리 없음", "옮기기 검토")
                q = st.text_input("정류장 이름으로 찾기", key="merge_q", placeholder="예: 형제봉입구")
                view = cm[cm["정류소명"].str.contains(q, na=False)] if q else cm
                st.dataframe(view.sort_values(["판정", "합친후간격_m"])[["정류소명", "구", "노선명", "앞_이름", "뒤_이름", "합친후간격_m", "판정", "가운데까지_m"]].rename(columns={
                    "정류소명": "정류장", "노선명": "노선", "앞_이름": "앞 정류장", "뒤_이름": "뒤 정류장",
                    "합친후간격_m": "빼면 앞뒤 간격(m)", "가운데까지_m": "한가운데까지(m)"}),
                    hide_index=True, width="stretch", height=320)

    # ---- 확인: 썰렁한 정류장은 정말 더 붙어 있나 ----
    others = d[~d["유령"]]
    if len(ghosts) and len(others):
        a = (ghosts["걷는시간_분"] <= walk_max).mean() * 100
        b = (others["걷는시간_분"] <= walk_max).mean() * 100
        section("05", "확인: 썰렁한 정류장은 다른 정류장보다 대안과 더 가까이 붙어 있을까?",
                "서울 정류장은 원래 촘촘해요. 그래서 썰렁한 정류장만 보지 않고 일반 정류장과 나란히 비교해요. "
                "썰렁한 정류장 대부분이 마을버스 정류장이라, 같은 종류끼리도 나눠서 비교했어요.")
        cmp_rows = []
        for k in (VILLAGE_ORDER[0], VILLAGE_ORDER[2]):
            gk_, ok_ = ghosts[ghosts["노선종류"] == k], others[others["노선종류"] == k]
            if len(gk_) >= 5 and len(ok_):
                cmp_rows.append((k, (gk_["걷는시간_분"] <= walk_max).mean() * 100, len(gk_),
                                 (ok_["걷는시간_분"] <= walk_max).mean() * 100, len(ok_)))
        # 묶은 막대: 전체 / 종류별로 유령과 일반 정류장의 '대안 가까운 비율'
        cats = ["전체"] + [c[0].replace(" 서는 정류장", "") for c in cmp_rows]
        gv = [a] + [c[1] for c in cmp_rows]
        ov = [b] + [c[3] for c in cmp_rows]
        gn = [len(ghosts)] + [c[2] for c in cmp_rows]
        on = [len(others)] + [c[4] for c in cmp_rows]
        fig5 = go.Figure()
        fig5.add_trace(go.Bar(name="썰렁한 정류장", x=cats, y=gv, marker_color=BLUE, customdata=gn,
                              text=[f"{v:.1f}%" for v in gv], textposition="outside", cliponaxis=False,
                              hovertemplate="%{x} · 썰렁 %{customdata:,}곳<br>%{y:.1f}%<extra></extra>"))
        fig5.add_trace(go.Bar(name="일반 정류장", x=cats, y=ov, marker_color="#9aa4b2", customdata=on,
                              text=[f"{v:.1f}%" for v in ov], textposition="outside", cliponaxis=False,
                              hovertemplate="%{x} · 일반 %{customdata:,}곳<br>%{y:.1f}%<extra></extra>"))
        fig5.update_layout(barmode="group", height=360, bargap=0.3, bargroupgap=0.08,
                           yaxis=dict(title=f"걸어서 {walk_max}분 안에 대안이 있는 비율 (%)", range=[0, 112]),
                           legend=dict(orientation="h", y=1.1, x=0))
        st.plotly_chart(fig5, width="stretch", config=CHART_CFG)
        flipped = [c for c in cmp_rows if c[1] <= c[3]]
        if a > b and flipped:
            msg = (f"전체로 보면 썰렁한 정류장이 {a - b:.1f}%p 더 붙어 있어 보여요. 그런데 "
                   f"<b>{flipped[0][0].replace(' 서는 정류장', '')}</b> 정류장끼리 비교하면 썰렁한 곳 {flipped[0][1]:.1f}%, "
                   f"일반 {flipped[0][3]:.1f}%로 차이가 없거나 오히려 반대예요. 썰렁한 정류장이 특별히 붙어 있는 게 아니라, "
                   "<b>썰렁한 정류장 대부분이 원래 촘촘한 마을버스 정류장</b>이라서 생긴 차이예요.")
        elif a > b:
            msg = f"썰렁한 정류장이 {a - b:.1f}%p 더 붙어 있고, 같은 종류끼리 비교해도 마찬가지예요."
        else:
            msg = "썰렁한 정류장이 특별히 더 붙어 있지는 않아요. 합치거나 옮기면 걷는 부담이 생길 수 있어요."
        st.markdown(f"""<div class="announce"><div class="ic">📢</div><div>
<div class="hd">안내 말씀 드립니다</div>
<div>걸어서 {walk_max}분 안에 대안 정류장이 있는 비율은 썰렁한 정류장 <span class="big">{a:.1f}%</span>,
일반 정류장 <span class="big">{b:.1f}%</span>예요 (썰렁 {len(ghosts):,}곳, 일반 {len(others):,}곳).<br>{msg}<br>
그래서 이 결과는 "썰렁하니까 없애도 된다"가 아니라, <b>대안이 가까운 곳부터 현장을 살펴보자</b>는 근거로만 써요.</div></div></div>""",
                    unsafe_allow_html=True)

# ======================= 탭 4: 데이터는 이렇게 =======================
with tab4:
    section("06", "데이터는 이렇게 만들었다")
    st.markdown("""
**자료**
- 서울 열린데이터광장 **서울시 버스노선별 정류장별 승하차 인원 정보** (OA-12912), 2026년 10월. 10월 27일 자료가 없어 30일(평일 19일, 주말·공휴일 11일)
- 서울 열린데이터광장 **서울시 버스 노선 정보 조회** (OA-1095)의 노선별 정류소 정보 파일(2026.11.02 기준): 노선별 정류장 순서와 좌표
- 서울 자치구 경계: 통계청 2013 경계(github.com/southkorea/seoul-maps)
- 공공데이터포털 **전국초중등학교위치표준데이터** (서울 초·중·고 1,313곳), 대학 목록 주소를 카카오 주소 검색 API로 좌표로 바꾼 **서울 대학 캠퍼스 57곳**, 서울 열린데이터광장 **서울시 병의원 위치 정보** (병원급 이상과 보건소 685곳), **구별 65세 이상 인구** (2026년 3분기): 정류장 300m 안 시설과 구 고령 비율
""")
    n_base, n_base_g = len(base), int(base["유령"].sum())
    st.markdown(f"""<div class="pipe-h">만든 순서</div>
<div class="pipe">
 <div class="st"><div class="k">원본 승하차 자료</div><div class="v">1,233,359<small>줄</small></div><div class="d">노선 × 정류장 × 날짜(30일)</div></div>
 <div class="ar">→</div>
 <div class="st"><div class="k">정류장으로 합치기</div><div class="v">12,529<small>곳</small></div><div class="d">여러 노선을 정류장 하나로</div></div>
 <div class="ar">→</div>
 <div class="st"><div class="k">위치·노선 짝 맞추기</div><div class="v">12,399<small>곳</small></div><div class="d">'(가상)' 경로점 빼기</div></div>
 <div class="ar">→</div>
 <div class="st"><div class="k">기본 제외 후</div><div class="v">{n_base:,}<small>곳</small></div><div class="d">기점·종점, 회차지, 임시, 서울 밖{", 마을버스" if village == "빼고 보기" else ""} 빼기</div></div>
 <div class="ar">→</div>
 <div class="st hi"><div class="k">썰렁한 정류장</div><div class="v">{n_base_g:,}<small>곳</small></div><div class="d">{basis} 기준 하루 {ghost_max}명 이하 · 서울 전체</div></div>
</div>""", unsafe_allow_html=True)
    with st.expander("단계별 자세한 설명 (눌러서 펼치기)"):
        st.markdown("""
1. 한 정류장에 여러 노선이 서서, 날짜와 정류장(표준버스정류장ID = NODE_ID)으로 승하차를 합쳤다. 승하차 줄의 99.6%가 노선 정보와 짝을 찾았다.
2. 승하차 기록이 없는 날은 0명으로 채운 뒤 하루 평균을 냈다.
3. 버스가 지나가기만 하는 '(가상)' 경로점 112개를 뺐다. 빼지 않으면 썰렁한 정류장 1~10위가 모두 '마포대교(가상)' 같은 점이었다.
4. 노선마다 정류장 순서대로 앞뒤 정류장까지 직선거리를 구하고, 노선이 여러 개면 가장 짧은 값을 썼다. 이 거리를 분당 80m로 나눠 걷는 시간으로 바꿨다.
5. 기점·종점, 회차지·차고지, 임시 정류장, 서울 밖 구간은 기본으로 뺐다(아래에서 바꿀 수 있음).
6. 노선 이름이 구 이름 + 숫자(종로13, 강서05)로 시작하면 마을버스로 보고, 정류장을 '마을버스만 / 둘 다 / 일반 버스만'으로 나눴다. 위쪽 조건의 '마을버스 정류장'과 03-4 그래프가 이 구분을 쓴다.
7. 노선이 여러 개 서는 정류장은 노선마다 앞뒤 정류장 거리가 다르다. 기본은 가장 가까운 노선의 값이고, 위쪽 조건의 '대안 기준'에서 '모든 노선에서 가까워야'를 고르면 노선마다 구한 거리 중 가장 먼 값을 쓴다.
8. 후보 정류장을 뺐을 때 앞 정류장과 뒤 정류장 사이 직선거리를 구했다(노선이 여러 개면 가장 먼 값). 서울 정류장 간격의 75%인 약 490m 이하면 '합쳐도 무리 없음', 넘으면 '옮기기 검토'로 나누고, 앞뒤 정류장의 한가운데를 옮길 자리의 출발점으로 잡았다(prep_merge.py).
""")
    # 왜 20명인가: 기준별로 몇 곳이 들어오는지
    med = base["승하차"].median()
    rows = [(n, int((base["승하차"] <= n).sum()), (base["승하차"] <= n).mean()*100) for n in [5, 10, 20, 30, 50, 100]]
    cells = "".join(
        f'<div class="thr{" on" if n == ghost_max else ""}"><div class="n">{n}명 이하</div>'
        f'<div class="c">{c:,}<small>곳</small></div><div class="p">하위 {p:.1f}%</div></div>' for n, c, p in rows)
    st.markdown(f"""<div class="pipe-h">왜 {ghost_max}명인가</div>
<div class="why">
 <div class="lead">이 기준은 <b>정부나 서울시가 정한 기준이 아니에요.</b> 이 프로젝트에서 정했어요.<br>
 서울 정류장의 하루 승하차는 가운데 값(중앙값)이 <b class="big">{med:,.0f}명</b>이에요.
 {ghost_max}명은 그 <b class="big">{ghost_max/med*100:.0f}%</b> 정도라, 아주 아래쪽 정류장만 골라져요.</div>
 <div class="thrs">{cells}</div>
 <div class="tail">기준을 바꾸면 개수가 크게 달라져요. 그래서 위쪽 조건 줄에서 5명~100명으로 바꿔 볼 수 있게 했어요. (기본 제외 후 {len(base):,}곳 기준)</div>
</div>""", unsafe_allow_html=True)

    st.markdown("""
**한계**
- 내릴 때 카드를 찍지 않는 사람이 있어 하차는 실제보다 적게 잡힐 수 있다.
- 거리는 직선거리라 실제로 걷는 길은 더 길 수 있다.
- 이용이 적어도 병원, 복지관, 학교 앞처럼 꼭 필요한 정류장일 수 있다. 그래서 결론은 '없앨 정류장'이 아니라 '먼저 살펴볼 정류장'이다.
- 한 달(2026년 10월) 자료라 계절에 따라 달라질 수 있다. 다만 10월을 앞 절반과 뒤 절반으로 나눠 다시 세어 봐도 기본 설정의 썰렁한 정류장 267곳 중 257곳은 두 기간 모두 20명 이하였고, 267곳 모두 30명 이하였다. 한 달 안에서 우연히 적게 나온 정류장은 거의 없다.
- 썰렁 기준(기본 하루 승하차 20명)은 공식 기준이 아니라 이 프로젝트에서 정한 값이다.
- 옮길 자리는 앞뒤 정류장의 한가운데를 출발점으로만 잡았다. 실제 자리는 주변 인구, 걷는 길, 버스가 설 수 있는지를 보고 정해야 해서 다음 단계로 남긴다.
""")
    with st.container(key="chart_bar_exclude"):
        bar_title("제외 기준 (바꾸면 모든 그래프가 다시 계산돼요)")
        cols = st.columns(4)
        for c, (k, (_, label)) in zip(cols, EXCLUDE.items()):
            c.checkbox(label, value=st.session_state.get(k, True), key=k)

    with st.expander("자세히 보기: 정류장 전체 산점도 (이용객 수 × 대안까지 걷는 시간)"):
        sc = d[d["걷는시간_분"].notna()].copy()
        sc["표시"] = sc["승하차"].clip(lower=0.1)
        sc["그룹"] = sc["유령"].map({True: "썰렁한 정류장", False: "일반 정류장"})
        fig5 = px.scatter(sc.sort_values("유령"), x="표시", y="걷는시간_분", color="그룹", log_x=True,
                          color_discrete_map={"썰렁한 정류장": BLUE, "일반 정류장": GRAY}, hover_name="정류소명",
                          labels={"표시": f"하루 평균 승하차 (명, {basis}, 로그 눈금)", "걷는시간_분": "대안까지 걷는 시간 (분)"},
                          height=460)
        fig5.update_traces(marker=dict(size=6, opacity=0.7))
        fig5.add_vline(x=ghost_max, line_dash="dash", line_color=MUTED)
        fig5.add_hline(y=walk_max, line_dash="dash", line_color=MUTED)
        fig5.update_layout(yaxis=dict(range=[0, 15]),
                           xaxis=dict(range=[-1, math.log10(max(10, sc["표시"].max() * 1.5))]))
        st.plotly_chart(fig5, width="stretch", config=CHART_CFG)
        st.caption("가로축은 0.1, 1, 10, 100처럼 열 배씩 늘어나는 눈금이에요. 걷는 시간 15분이 넘는 몇 곳은 화면 위로 잘려요.")

    section("07", "지금 조건의 정류장 표")
    out = d[["정류소명", "ARS_ID", "구", "승차", "하차", "승하차", "걷는시간_분", "노선수", "유형"]].sort_values("승하차")
    st.dataframe(out.round(1), hide_index=True, width="stretch", height=380)
    st.download_button("이 표를 CSV로 받기", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="ghost_stops_filtered.csv", mime="text/csv")

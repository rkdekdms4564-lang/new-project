import os
import glob
import re
from datetime import date, timedelta
from pathlib import Path
import base64
import numpy as np
import pandas as pd
import streamlit as st
import html as _html
import matplotlib.pyplot as plt
from matplotlib import rc
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import streamlit.components.v1 as components
from dotenv import load_dotenv
try:
    import plotly.express as px
except Exception:
    px = None

from google import genai
import json
import sys
import shutil
import zipfile

def read_table_auto(path_no_ext: Path) -> pd.DataFrame:
    """
    path_no_ext: 확장자 없는 경로 (예: Path("뷰티플랫폼_리뷰_찐최종/review_joined_usa_clean"))
    우선순위: .parquet -> .csv
    """
    pq = path_no_ext.with_suffix(".parquet")
    if pq.exists():
        return pd.read_parquet(pq)

    csv = path_no_ext.with_suffix(".csv")
    if csv.exists():
        return pd.read_csv(csv)

    raise FileNotFoundError(f"파일을 찾을 수 없음: {pq} 또는 {csv}")

# =========================================================
# Google Drive ZIP -> Streamlit Cloud 로컬 캐시에 내려받고 풀기
# =========================================================
def _gdrive_direct_download_url(file_id: str) -> str:
    # gdown이 이 형식으로도 잘 받지만, URL을 명확히 만들어 둠
    return f"https://drive.google.com/uc?id={file_id}"

@st.cache_resource(show_spinner=True)
def ensure_drive_data_ready() -> Path:
    """
    Streamlit Secrets에 등록된 DRIVE_DATA_ZIPS(구글드라이브 zip file_id 리스트)를 내려받아
    Streamlit Cloud의 로컬 캐시(~/.cache/...)에 압축 해제한다.

    반환: 데이터 루트 경로(Path)
      - 이 경로 아래에 폴더들이 생긴다:
        뷰티플랫폼_리뷰_찐최종/
        뷰티플랫폼_성분_찐최종/
        ...
        chroma_db_kbeauty_final/
        master_kbeauty_v3_final/ 또는 master_kbeauty_v3_final 파일(형태에 따라)
    """
    # 1) secrets에서 파일 id 목록 가져오기
    file_ids = None
    try:
        file_ids = st.secrets.get("DRIVE_DATA_ZIPS", None)
    except Exception:
        file_ids = None

    if not file_ids:
        raise RuntimeError(
            "Streamlit Secrets에 DRIVE_DATA_ZIPS가 없어요. "
            "Advanced settings > Secrets에 file_id 리스트를 넣어주세요."
        )

    # 2) 캐시 루트 만들기 (Streamlit Cloud에서도 유지되는 경로)
    cache_root = Path.home() / ".cache" / "kbeauty_data"
    cache_root.mkdir(parents=True, exist_ok=True)

    # 3) 다운로드 폴더
    dl_dir = cache_root / "_zips"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # 4) gdown import (requirements.txt에 gdown 필요)
    try:
        import gdown
    except Exception as e:
        raise RuntimeError("gdown이 설치되지 않았어요. requirements.txt에 gdown을 추가하세요.") from e

    # 5) 각 zip 다운로드 + 압축 해제
    for fid in file_ids:
        fid = str(fid).strip()
        if not fid:
            continue

        zip_path = dl_dir / f"{fid}.zip"
        marker = cache_root / f".unzipped_{fid}.ok"

        # 이미 풀려있으면 스킵
        if marker.exists():
            continue

        # 혹시 이전 실패 zip 남아있으면 제거
        if zip_path.exists():
            try:
                zip_path.unlink()
            except Exception:
                pass

        url = _gdrive_direct_download_url(fid)

        # 다운로드
        try:
            gdown.download(url, str(zip_path), quiet=False)
        except Exception as e:
            raise RuntimeError(f"구글드라이브 다운로드 실패: file_id={fid}") from e

        if not zip_path.exists() or zip_path.stat().st_size == 0:
            raise RuntimeError(f"다운로드된 zip이 비어있어요: file_id={fid}")

        # 압축 해제
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(cache_root)
        except Exception as e:
            raise RuntimeError(f"zip 압축 해제 실패: {zip_path}") from e

        # 마커 생성
        marker.write_text("ok", encoding="utf-8")

        # zip 파일은 용량 줄이려고 지워도 됨(선택)
        try:
            zip_path.unlink()
        except Exception:
            pass

    return cache_root

# =========================================================
# ✅ RAG V2 폴더 기준 고정 (app.py 옆에 .env, chroma_db_kbeauty_final, kbeauty_brain)
# =========================================================
# =========================================================
# ✅ Drive 데이터 준비 (가장 먼저)
# =========================================================
cache_root = ensure_drive_data_ready()

# =========================================================
# ✅ RAG V2 폴더 기준 고정 (app.py 옆에 .env, chroma_db_kbeauty_final, kbeauty_brain)
#   - 단, 실제 데이터는 cache_root에 존재
# =========================================================
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".streamlit" / ".env")

# ✅ 기존: KBRAIN_DIR = Path(os.getenv("KBRAIN_PATH", str(APP_DIR))) ...
# ✅ 변경: 캐시 루트를 기준으로 잡는다
KBRAIN_DIR = cache_root

if not KBRAIN_DIR.exists():
    raise RuntimeError(f"KBRAIN_DIR 경로가 존재하지 않아요: {KBRAIN_DIR}")

if str(KBRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(KBRAIN_DIR))

CHROMA_DIR = (KBRAIN_DIR / "chroma_db_kbeauty_final").expanduser().resolve()
os.environ["CHROMA_DIR"] = str(CHROMA_DIR)

if not CHROMA_DIR.exists():
    raise RuntimeError(f"CHROMA_DIR 폴더가 없어요: {CHROMA_DIR}")

print("APP_DIR   =", APP_DIR)
print("KBRAIN_DIR=", KBRAIN_DIR)
print("CHROMA_DIR=", CHROMA_DIR)
print("CWD       =", os.getcwd())


from kbeauty_brain import KBeautyBrain


# =========================================================
# Page config (딱 1번만, 최상단에서)
# =========================================================
st.set_page_config(
    page_title="Global Trend Forecast Dashboard",
    page_icon="🌏",
    layout="wide",
)

# -------------------------------------------------
# 로고 base64
# -------------------------------------------------
def load_logo_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

BASE_DIR = Path(__file__).parent
LOGO_PATH = BASE_DIR / "ap_logo.jpg"
LOGO_BASE64 = load_logo_base64(str(LOGO_PATH)) if LOGO_PATH.exists() else ""

# -------------------------
# Color System (Amore Blue 기반)
# -------------------------
AMORE_COLORS = {
    "primary": "#001C58",
    "secondary": "#1F5795",
    "accent": "#6B8EC8",
    "accent1": "#2E6DAE",
    "accent2": "#6B8EC8",
    "mint1": "#4FA3A5",
    "mint2": "#8BC9C5",
    "orange": "#F2994A",
    "yellow": "#F2C94C",
}

# Plotly 전용 컬러 시퀀스 (순서 중요)
AMORE_COLOR_SEQ = [
    AMORE_COLORS["primary"],
    AMORE_COLORS["secondary"],
    AMORE_COLORS["accent1"],
    AMORE_COLORS["accent"],
    AMORE_COLORS["mint1"],
    AMORE_COLORS["mint2"],
    AMORE_COLORS["orange"],
    AMORE_COLORS["yellow"],
]

# -------------------------------------------------
# CSS (정리본)
# -------------------------------------------------
AMORE_CSS = """
<style>

@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css");
@import url("https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,400,0,0");
@import url("https://fonts.googleapis.com/css2?family=Material+Icons");


:root{
  --font-sans: "Pretendard", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans KR", "Apple SD Gothic Neo", "Malgun Gothic", Arial, sans-serif;
}

/* 앱 전체 기본 폰트 */
/* 기존의 * 전체 강제 대신 */
html, body, [data-testid="stAppViewContainer"] {
  font-family: var(--font-sans) !important;
}

/* 본문 텍스트 위주로만 적용 */
[data-testid="stAppViewContainer"] :is(p, span, div, label, input, textarea, button, li, td, th) {
  font-family: var(--font-sans) !important;
}


/* ===== 전체 배경 / 헤더 ===== */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #e6f1ff 0%, #f7fbff 45%, #ffffff 100%);
}
header[data-testid="stHeader"] { background-color: rgba(0,0,0,0); }

/* ===== 사이드바 (남색 고정) ===== */
section[data-testid="stSidebar"] { background: #050b27 !important; }
section[data-testid="stSidebar"] > div {
    background: #050b27 !important;
    color: #ffffff !important;
    display: flex;
    flex-direction: column;
    height: 100vh;
    padding-top: 1.2rem;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { background: #050b27 !important; }

/* 로고 */
.sidebar-logo-img {
    width: 44px; height: 44px;
    border-radius: 50%;
    overflow: hidden;
    margin-right: 12px;
}

/* 상단 텍스트 */
.sidebar-title { font-size: 1.05rem; font-weight: 400; color: #ffffff; }
.sidebar-subtitle { font-size: 0.85rem; font-weight: 400; color: #cfd6ff; }

/* 구분선 */
.sidebar-divider {
    height: 1px;
    background: rgba(255,255,255,0.6);
    margin: 14px 0 18px 0;
}

/* ===== 네비게이션 pill ===== */
[data-testid="stSidebar"] [role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    margin-top: 18px;
}

/* pill 기본 */
[data-testid="stSidebar"] [role="radiogroup"] > label {
    width: 210px;
    padding: 0.62rem 1.1rem;
    margin-bottom: 0 !important;
    border-radius: 14px;
    cursor: pointer;
    background: transparent;
    display: flex;
    align-items: center;
    margin-block: 0 !important;
}

/* 라디오 동그라미 제거 */
[data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] { display: none !important; }
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display: none !important; }
[data-testid="stSidebar"] [role="radiogroup"] > label svg { display: none !important; }

/* 비선택 텍스트 */
[data-testid="stSidebar"] [role="radiogroup"] > label p,
[data-testid="stSidebar"] [role="radiogroup"] > label span {
    color: rgba(255,255,255,0.85) !important;
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    margin: 0 !important;
    flex: 1;
    text-align: left;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* hover */
[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: rgba(255,255,255,0.10); }

/* 선택된 pill */
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background: #ffffff;
    border: 1px solid rgba(5, 11, 39, 0.12);
    box-shadow: 0 6px 14px rgba(0,0,0,0.14), 0 1px 0 rgba(255,255,255,0.6) inset;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p,
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) span {
    color: #050b27 !important;
    font-weight: 600 !important;
}

/* Navigation 라벨 제거 */
[data-testid="stSidebar"] label[for^="Navigation"] { display: none; }

/* ===== 사이드바 footer ===== */
.sidebar-footer {
    margin-top: auto;
    padding: 12px 0 18px 0;
    color: rgba(255,255,255,0.65);
    font-size: 0.82rem;
}

/* ===== 상단 필터바 ===== */
.filterbar{
    background: #F5F7FB;
    border: 1px solid #E6EAF2;
    padding: 14px 16px;
    border-radius: 18px;
    margin-bottom: 12px;
}
.small-label { font-size: 14px; color: #6B7280; margin-bottom: 6px; }

/* ===== KPI 카드 ===== */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid rgba(10, 30, 80, 0.08);
    border-radius: 18px;
    padding: 10px 12px !important;
    box-shadow: 0 10px 28px rgba(15, 35, 80, 0.06);
    box-sizing: border-box !important;
    width: 100% !important;
    min-width: 0 !important;
}
div[data-testid="column"] { min-width: 0 !important; }

/* dataframe */
div[data-testid="stDataFrame"] {
    border-radius: 6px;
    border: 1px solid rgba(10, 30, 80, 0.10);
    overflow: auto;     /* 가로/세로 스크롤 허용 */
}


/* (2) 컬럼 헤더 색을 #001C58로 */
/* ===== DataFrame header (BaseWeb DataTable 대응) ===== */
div[data-testid="stDataFrame"] [data-baseweb="table"] thead tr th,
div[data-testid="stDataFrame"] [data-baseweb="table"] thead tr th * {
    background-color: #001C58 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* 헤더 셀 내부(정렬 아이콘/버튼/라벨)까지 흰색 */
div[data-testid="stDataFrame"] [data-baseweb="table"] thead tr th svg,
div[data-testid="stDataFrame"] [data-baseweb="table"] thead tr th path {
    fill: #ffffff !important;
    stroke: #ffffff !important;
}

/* 일부 버전에서 thead가 아니라 role로 잡히는 경우도 같이 커버 */
div[data-testid="stDataFrame"] div[role="columnheader"],
div[data-testid="stDataFrame"] div[role="columnheader"] * {
    background-color: #001C58 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* 헤더 하단 라인 */
div[data-testid="stDataFrame"] [data-baseweb="table"] thead tr th {
    border-bottom: 1px solid rgba(255,255,255,0.18) !important;
}
div[data-testid="stDataFrame"] {
    --data-table-header-background-color: #001C58;
    --data-table-header-foreground-color: #ffffff;
}


/* (선택) 바디 줄무늬(가독성 + 덜 밋밋) */
div[data-testid="stDataFrame"] tbody tr:nth-child(even) td {
    background: rgba(0, 28, 88, 0.03) !important;
}

/* row spacing */
div[data-testid="stDataFrame"] tbody tr td,
div[data-testid="stDataFrame"] tbody tr th {
    padding-top: 7px !important;
    padding-bottom: 7px !important;
    line-height: 1.25 !important;
}

/* ===== HTML table wrapper (tooltip 안 잘리게) ===== */
/* ===== HTML table wrapper (tooltip 안 잘리게) ===== */
.am-table-wrap{
  background: transparent;
  overflow: visible;   /* 툴팁은 밖으로 나올 수 있게 */
}

/* 카드(외곽) */
.am-table-card{
  border: 1px solid rgba(10, 30, 80, 0.10);
  border-radius: 10px;
  overflow: visible;   /* ✅ 변경 */
  background: #fff;
  box-shadow: 0 10px 28px rgba(15, 35, 80, 0.06);
  padding: 0;
}

/* ✅ 가로 스크롤은 inner에서 */
.am-table-inner{
  border-radius: 10px;
  overflow-x: auto;     /* ✅ 가로 스크롤 */
  overflow-y: visible;  /* ✅ 툴팁이 위로 튀어나오게 */
}

/* ✅ 테이블은 내용만큼 넓어질 수 있어야 스크롤이 생김 */
.am-table-wrap table{
  width: max-content;   /* ✅ 내용만큼 넓이 */
  min-width: 100%;      /* ✅ 최소는 컨테이너 폭 */
  table-layout: auto;   /* ✅ fixed 금지 (fixed면 무조건 잘림) */
  border-collapse: separate;
  border-spacing: 0;
  font-size: 14px;
  margin: 0 !important;
}

/* header */
.am-table-wrap thead th{
  background: #001C58 !important;
  color: #fff !important;
  font-weight: 700;
  padding: 10px 12px;
  text-align: center;
  white-space: nowrap;
  word-break: keep-all;
  border-bottom: 1px solid rgba(255,255,255,0.18);
}


/* ✅ 기본 셀은 더 이상 ... 처리하지 않음 */
.am-table-wrap tbody td{
  white-space: nowrap;
  overflow: visible;
  text-overflow: clip;
}

/* ✅ 세로 구분선(회색톤) */
.am-table-wrap thead th:not(:last-child),
.am-table-wrap tbody td:not(:last-child){
  border-right: 1px solid rgba(10, 30, 80, 0.06);
}

/* 줄무늬 */
.am-table-wrap tbody tr:nth-child(even) td{
  background: rgba(0, 28, 88, 0.03);
}

/* hover 하이라이트 */
.am-table-wrap tbody tr:hover td{
  background: rgba(242, 201, 76, 0.18) !important;
}

/* 마지막 줄 border 제거 */
.am-table-wrap tbody tr:last-child td{ border-bottom: 0; }

/* ===== tooltip ===== */
.am-ellipsis{
  display: inline-block;
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  vertical-align: bottom;
}

.am-tip{
  position: relative;
  display: inline-block;
  max-width: 100%;
}

/* bubble */
.am-tip::after{
  content: attr(data-tip);
  position: absolute;
  left: 0;
  top: -10px;
  transform: translateY(-104%);
  z-index: 9999;

  max-width: min(560px, 80vw);
  white-space: normal;
  line-height: 1.35;

  padding: 10px 12px;
  border-radius: 10px;

  background: rgba(5, 11, 39, 0.95);
  color: #fff;
  font-size: 13px;

  box-shadow: 0 18px 40px rgba(0,0,0,0.18);
  border: 1px solid rgba(255,255,255,0.12);

  opacity: 0;
  pointer-events: none;
  transition: opacity 120ms ease;
}

/* arrow */
.am-tip::before{
  content: "";
  position: absolute;
  left: 18px;
  top: -10px;
  transform: translateY(-100%);
  width: 0; height: 0;
  border-left: 7px solid transparent;
  border-right: 7px solid transparent;
  border-top: 8px solid rgba(5, 11, 39, 0.95);

  opacity: 0;
  pointer-events: none;
  transition: opacity 120ms ease;
}

/* hover show */
.am-tip:hover::after,
.am-tip:hover::before{
  opacity: 1;
}

/* ===== 3컬럼(Top10 성분/제형) 폭 조절 ===== */
/* ===== 3컬럼(Top10 성분/제형) 폭 조절 ===== */
.am-table-wrap col.col-rank3 { width: 56px; }
.am-table-wrap col.col-vol   { width: 140px; }
.am-table-wrap col.col-key   { width: auto; }

/* ✅ HTML 테이블: 세로 스크롤만 */
.am-table-card.scroll-y{
  max-height: 520px;
  overflow-y: auto;
  overflow-x: visible;
}


/* ===== 6컬럼(Top10 제품) 폭 조절 (미세 튜닝 버전) ===== */
.am-table-wrap col.col-rank  { width: 42px; }    /* 순위 (조금 더 축소) */
.am-table-wrap col.col-brand { width: 100px; }   /* 브랜드 ↓ */
.am-table-wrap col.col-cat   { width: 95px; }    /* 카테고리 ↓ */
.am-table-wrap col.col-rev   { width: 80px; }    /* 리뷰수 ↓ */
.am-table-wrap col.col-rate  { width: 70px; }    /* 평점 ↓ */

/* ✅ 제품명은 나머지 폭 전부 사용 */
.am-table-wrap col.col-name  { width: auto; }



/* ✅ 순위 컬럼 패딩 줄여서 “진짜로” 폭 줄이기 */
.am-table-wrap thead th:nth-child(1),
.am-table-wrap tbody td:nth-child(1){
  padding-left: 6px !important;
  padding-right: 6px !important;
}

/* ✅ 제품명(2번째 컬럼)만 줄바꿈 허용 */
.am-table-wrap tbody td:nth-child(2){
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: clip !important;
  text-align: left;
}

/* ✅ 제품명 span(ellipsis)도 줄바꿈 + 2줄(원하면 3) */
.am-table-wrap tbody td:nth-child(2) .am-ellipsis{
  white-space: normal !important;
  display: inline !important;
  overflow: visible !important;
}

.ap-alert-grid{
  display:grid;
  grid-template-columns: repeat(auto-fill, minmax(280px,1fr));
  gap:14px;
}

.ap-alert-item{
  display:flex;
  gap:12px;
  padding:14px;
  border-radius:16px;
  background:#fff;
  border:1px solid rgba(10,30,80,0.08);
  box-shadow:0 10px 28px rgba(15,35,80,0.08);
}

.ap-alert-ico{
  font-size:22px;
  line-height:1;
  margin-top:2px;
}

.ap-alert-title{
  font-size:0.85rem;
  font-weight:700;
  color:#001C58;
}

.ap-alert-key{
  font-size:0.95rem;
  font-weight:600;
  margin-top:4px;
}

.ap-alert-sub{
  font-size:0.78rem;
  color:rgba(5,11,39,0.55);
  margin-top:3px;
}

/* ===============================
   Table text weight adjustment
   =============================== */

/* HTML table (render_table_html 등) */
table td {
  font-weight: 500;
}

/* Streamlit DataFrame */
div[data-testid="stDataFrame"] td {
  font-weight: 500;
}

/* Streamlit Material Icons 폰트 깨짐 방지 */
.material-icons,
.material-symbols-outlined,
.material-symbols-rounded,
.material-symbols-sharp,
span[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"] span,
svg[data-testid="stIconMaterial"] {
  font-family: "Material Icons" !important;
  font-weight: normal !important;
  font-style: normal !important;
}

/* ✅ Streamlit 아이콘(네비 화살표 등) 깨짐 방지: Material Symbols 강제 */
[class^="material-symbols"],
[class*=" material-symbols"],
.material-icons,
.material-symbols-outlined,
.material-symbols-rounded,
.material-symbols-sharp,
span[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"] span {
  font-family: "Material Symbols Outlined", "Material Icons" !important;
  font-weight: normal !important;
  font-style: normal !important;
  font-feature-settings: "liga" 1;          /* ligature on */
  -webkit-font-feature-settings: "liga" 1;
}

</style>
"""
st.markdown(AMORE_CSS, unsafe_allow_html=True)


def token_timeseries_from_reviews(
    reviews: pd.DataFrame,
    token_df: pd.DataFrame,
    *,
    token_col: str,
    date_col: str = "review_date",
    join_key: str = "product_id",
    top_n: int = 30,
) -> pd.DataFrame:
    """
    리뷰 작성월 기준으로 토큰(성분/제형 등) 월별 카운트 집계
    - reviews: product_id, review_date 필요
    - token_df: product_id, token_col 필요 (token_col은 리스트 문자열 가능)
    반환: month, token, cnt
    """
    if reviews is None or reviews.empty or token_df is None or token_df.empty:
        return pd.DataFrame()
    if date_col not in reviews.columns or join_key not in reviews.columns:
        return pd.DataFrame()
    if join_key not in token_df.columns or token_col not in token_df.columns:
        return pd.DataFrame()

    rv = reviews.dropna(subset=[date_col]).copy()
    rv[date_col] = pd.to_datetime(rv[date_col], errors="coerce")
    rv = rv.dropna(subset=[date_col])
    rv[join_key] = rv[join_key].astype(str)
    rv["month"] = rv[date_col].dt.to_period("M").dt.to_timestamp()

    td = token_df[[join_key, token_col]].dropna().copy()
    td[join_key] = td[join_key].astype(str)

    # token explode (문자열 리스트/쉼표 구분 등)
    td["token"] = (
        td[token_col]
        .astype(str)
        .str.lower()
        .str.replace(r"[\[\]\(\)]", " ", regex=True)
        .str.split(r"[,/;|\n]+", regex=True)
    )
    td = td.explode("token")
    td["token"] = td["token"].astype(str).str.strip()
    td = td[(td["token"].notna()) & (td["token"] != "") & (td["token"] != "nan")]

    merged = rv[[join_key, "month"]].merge(td[[join_key, "token"]], on=join_key, how="inner")

    g = merged.groupby(["month", "token"]).size().reset_index(name="cnt")

    # 너무 많으면 상위 토큰만
    top = g.groupby("token")["cnt"].sum().sort_values(ascending=False).head(top_n).index
    g = g[g["token"].isin(top)].copy()

    return g


COUNTRY_ALIASES = {
    "프랑스": "france",
    "미국": "usa",
    "일본": "japan",
    "영국": "uk",        # ✅ 추가 (데이터 코드에 맞춰 조정 가능)
    "인도": "india",     # ✅ 추가
    "글로벌": "global",
    "전체": None,
}



def _get_safe_session_dates():
    """세션 start/end가 None이어도 안전한 기본값으로 보정"""
    sess_start = st.session_state.get("start_date") or (date.today() - timedelta(days=90))
    sess_end = st.session_state.get("end_date") or date.today()
    return sess_start, sess_end

def _parse_period_days(q: str):
    """
    '최근 30일', '지난 7일', '일주일', '한달', '30일' 등에서 days 추출
    못 찾으면 None
    """
    if not q:
        return None

    m = re.search(r"최근\s*(\d+)\s*일", q)
    if m:
        return int(m.group(1))

    m = re.search(r"지난\s*(\d+)\s*일", q)
    if m:
        return int(m.group(1))

    if re.search(r"(최근|지난)\s*(일주일|1주일|1주)", q):
        return 7

    if re.search(r"(최근|지난)\s*(한달|한 달|1달)", q):
        return 30

    # 단독 "30일"도 기간으로 인정 (너무 공격적이면 삭제 가능)
    m = re.search(r"\b(\d+)\s*일\b", q)
    if m:
        return int(m.group(1))

    return None

def parse_query(user_q: str) -> dict:
    q = (user_q or "").strip()
    qq = q.lower()

    sess_start, sess_end = _get_safe_session_dates()

    # ✅ countries (복수)
    countries = []
    for k, v in COUNTRY_ALIASES.items():
        if k.lower() in qq:
            countries.append(v)

    if not countries:
        countries = [None]

    # None(글로벌/전체) 섞이면 전체만
    if None in countries:
        countries = [None]

    # ✅ period
    days = _parse_period_days(q)
    if days is not None and days > 0:
        end_d = date.today()
        start_d = end_d - timedelta(days=days)
        period_label = f"최근 {days}일"
    else:
        start_d, end_d = sess_start, sess_end
        period_label = "세션 필터"

    # top_n (기존 로직 유지 가능)
    top_n = 10
    m = re.search(r"top\s*(\d+)", qq) or re.search(r"top(\d+)", qq)
    if m:
        top_n = int(m.group(1))

    # intent (기존 로직 유지 가능)
    # 여기선 네 기존 intent 판단 그대로 두고,
    # 최소한 성분 질문이면 top_ingredients로 잡히게만 유지하면 OK
    intent = "summary"
    if "급상승" in q or "rising" in qq:
        intent = "rising"
    elif "알림" in q or "alert" in qq:
        intent = "alerts"
    elif "제품" in q and ("top" in qq or "인기" in q):
        intent = "top_products"
    elif "제형" in q and ("top" in qq or "인기" in q):
        intent = "top_formulation"
    elif "효과" in q and ("top" in qq or "인기" in q):
        intent = "top_benefits"
    elif "성분" in q and ("top" in qq or "인기" in q):
        intent = "top_ingredients"

    return {
        "countries": countries,
        "country": countries[0],        # ✅ 구버전 호환
        "start_date": start_d,          # ✅ 여기서 확정
        "end_date": end_d,
        "period_days": days,
        "period_label": period_label,
        "top_n": top_n,
        "intent": intent,
    }

def ask_dashboard(user_q: str) -> str:
    p = parse_query(user_q)

    # 세션의 날짜 필터를 "질문 기준"으로 잠시 override
    st.session_state.start_date = p["start_date"]
    st.session_state.end_date = p["end_date"]

    intent = p["intent"]
    top_n = p["top_n"]

    # ✅ country 단일/복수 모두 대응 (parse_query 변경 전/후 호환)
    # - parse_query가 countries를 주면 그걸 사용
    # - 없으면 기존 country를 리스트로 감싸서 사용
    countries = p.get("countries", None)
    if countries is None:
        countries = [p.get("country", None)]

    # ✅ 중복 제거 + None("전체") 처리
    uniq_countries = []
    for c in countries:
        if c not in uniq_countries:
            uniq_countries.append(c)
    if None in uniq_countries:
        uniq_countries = [None]

    # ✅ 나라별 결과를 모아서 합쳐서 반환
    blocks = []

    for c in uniq_countries:
        bundle = get_filtered_bundle(country=c, ignore_platform=True, use_date_filter=True)
        r = bundle["reviews"]
        ing = bundle["ingredients"]
        feat = bundle["features"]
        prod = bundle["products"]

        # 표시용 라벨
        country_txt = "전체" if c is None else str(c)

        if intent == "top_ingredients":
            t = top10_tokens_table_by_reviews(r, ing, token_col="key_ingredients", top_n=top_n)
            if t.empty:
                blocks.append(f"[{country_txt}] 조건에 맞는 TOP 성분을 만들 수 없어요. (데이터/필터 확인 필요)")
                continue
            lines = [
                f"{int(row['순위'])}. {row['키워드']} ({int(row['언급량(기간)']):,})"
                for _, row in t.iterrows()
            ]
            blocks.append(f"[{country_txt}] 선택 범위에서 TOP{len(lines)} 성분입니다.\n" + "\n".join(lines))
            continue

        if intent == "top_benefits":
            t = top10_tokens_table_by_reviews(r, ing, token_col="key_benefits", top_n=top_n)
            if t.empty:
                blocks.append(f"[{country_txt}] 조건에 맞는 TOP 효과를 만들 수 없어요.")
                continue
            lines = [
                f"{int(row['순위'])}. {row['키워드']} ({int(row['언급량(기간)']):,})"
                for _, row in t.iterrows()
            ]
            blocks.append(f"[{country_txt}] 선택 범위에서 TOP{len(lines)} 효과 키워드입니다.\n" + "\n".join(lines))
            continue

        if intent == "top_formulation":
            t = top10_tokens_table_by_reviews(r, feat, token_col="formulation", top_n=top_n)
            if t.empty:
                blocks.append(f"[{country_txt}] 조건에 맞는 TOP 제형을 만들 수 없어요.")
                continue
            lines = [
                f"{int(row['순위'])}. {row['키워드']} ({int(row['언급량(기간)']):,})"
                for _, row in t.iterrows()
            ]
            blocks.append(f"[{country_txt}] 선택 범위에서 TOP{len(lines)} 제형입니다.\n" + "\n".join(lines))
            continue

        if intent == "top_products":
            t = top10_products_table_with_tokens(r, prod, ing, top_n=top_n, top_k_tokens=3)
            if t.empty:
                blocks.append(f"[{country_txt}] 조건에 맞는 TOP 제품을 만들 수 없어요.")
                continue

            out = []
            for _, row in t.head(top_n).iterrows():
                out.append(f"{row['순위']}. {row['제품명']} · {row.get('브랜드','-')} · 리뷰 {row.get('리뷰수','-')}")
            blocks.append(f"[{country_txt}] TOP 제품 요약입니다.\n" + "\n".join(out))
            continue

        if intent == "rising":
            # ✅ 질문에 "최근 90일"을 넣어도 rising은 원래 정의가
            #    "최근 N일 vs 직전 N일" 비교라서, 여기서는 top_n만 반영하고
            #    days는 기존처럼 30 유지 (원하면 parse_query에서 rising_days로 확장 가능)
            rise = rising_ingredients_by_reviews(r, ing, days=30, top_n=top_n)
            if rise.empty:
                blocks.append(f"[{country_txt}] 최근 30일 기준 급상승 성분을 찾지 못했어요.")
                continue

            out = []
            for i, row in rise.head(top_n).iterrows():
                out.append(
                    f"{i+1}. {row['ingredient']} (Δ {int(row['delta']):,}, "
                    f"{int(row['prev_reviews']):,}→{int(row['curr_reviews']):,})"
                )
            blocks.append(f"[{country_txt}] 최근 30일 vs 직전 30일 기준 급상승 성분입니다.\n" + "\n".join(out))
            continue

        if intent == "alerts":
            scope = "GLOBAL (all countries, all platforms)" if c is None else f"{c} (all platforms)"
            alerts = build_alerts_from_bundle(bundle, scope=scope)
            if alerts.empty:
                blocks.append(f"[{country_txt}] 현재 조건에서 생성된 알림이 없어요.")
                continue
            top = alerts.head(8)
            out = []
            for _, row in top.iterrows():
                out.append(f"[{row['severity']}] {row['title']} · {row['evidence']}")
            blocks.append(f"[{country_txt}] 알림 요약입니다.\n" + "\n".join(out))
            continue

        # fallback summary (intent가 summary/unknown이면 국가별로 나눌 필요 없이 1번만)
        # 다만, countries가 여러 개여도 의미가 없어서 여기서는 루프 끝나고 처리
        blocks.append(
            f"[{country_txt}] 어떤 지표(성분/효과/제형/제품/알림/예측)를 보고 싶은지 함께 말해주면, "
            "대시보드 계산 결과로 바로 답변할게요."
        )

    # ✅ 결과 합치기
    # 국가가 여러 개면 구분선으로 나눔
    return "\n\n---\n\n".join(blocks) if blocks else "조건에 맞는 결과가 없어요."


def add_share(monthly_token_df: pd.DataFrame) -> pd.DataFrame:
    """
    month-token-cnt -> share 추가
    """
    if monthly_token_df is None or monthly_token_df.empty:
        return pd.DataFrame()
    df = monthly_token_df.copy()
    totals = df.groupby("month")["cnt"].sum().rename("total_cnt")
    df = df.merge(totals.reset_index(), on="month", how="left")
    df["share"] = np.where(df["total_cnt"] > 0, df["cnt"] / df["total_cnt"], 0.0)
    return df


def monthly_count(df: pd.DataFrame, date_col: str, value_name: str):
    if df is None or df.empty or date_col not in df.columns:
        return pd.DataFrame()
    tmp = df.dropna(subset=[date_col]).copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=[date_col])
    tmp["month"] = tmp[date_col].dt.to_period("M").dt.to_timestamp()
    return tmp.groupby("month").size().reset_index(name=value_name)

def _hex_to_rgba(hex_color: str, a: float) -> str:
    """#RRGGBB -> rgba(r,g,b,a)"""
    h = (hex_color or "#000000").lstrip("#")
    if len(h) != 6:
        h = "000000"
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    a = max(0.0, min(1.0, float(a)))
    return f"rgba({r},{g},{b},{a})"

WELCOME_MSG = """안녕하세요! 아모레퍼시픽 수석 데이터 분석가입니다.
문의하신 내용에 대해 데이터 기반으로 분석하고, 필요한 경우 근거와 함께 결과를 안내드릴게요.

예시: 프랑스에서 최근 90일 동안의 top10 성분과 이를 기반으로 한 새로운 상품 기획안을 도출해줘 
"""

@st.cache_resource(show_spinner=False)
def load_kbeauty_brain():
    return KBeautyBrain()

def _init_chat_state():
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []  # [{"role":"user/assistant", "content": "..."}]
    if "chat_typing" not in st.session_state:
        st.session_state.chat_typing = False

    # ✅ 첫 진입(메시지 비어있을 때) 기본 안내 1회 주입
    if len(st.session_state.chat_messages) == 0:
        st.session_state.chat_messages.append({"role": "assistant", "content": WELCOME_MSG})


def _render_chat_messages_kakao_html():
    # st.session_state.chat_messages -> HTML row들로 변환
    rows = []
    for m in st.session_state.get("chat_messages", []):
        role = m.get("role", "")
        content = clean_text(m.get("content", ""))  # 너희 clean_text 재사용
        safe = _html.escape(content).replace("\n", "<br/>")

        if role == "user":
            rows.append(f"""
              <div class="chat-row right">
                <div class="bubble user">{safe}</div>
              </div>
            """)
        else:
            rows.append(f"""
              <div class="chat-row left">
                <div class="chat-avatar"></div>
                <div class="bubble assistant">{safe}</div>
              </div>
            """)
    return "\n".join(rows)

def _chat_css(logo_b64: str = "", logo_mime: str = "image/jpg"):
    """
    logo_b64: base64 string (헤더 없이 순수 base64)
    logo_mime: "image/png" or "image/jpg" 등
    """
    avatar_bg = ""
    if logo_b64:
        avatar_bg = f"""
        .chat-avatar {{
          background-image: url("data:{logo_mime};base64,{logo_b64}");
          background-size: cover;
          background-position: center;
          background-repeat: no-repeat;
          background-color: transparent;
          border: 1px solid rgba(10,30,80,0.08);
        }}
        """

    return f"""
    <style>
    @import url('https://cdn.jsdelivr.net/npm/pretendard@1.3.9/dist/web/static/pretendard.css');

    html, body {{
      margin:0; padding:0;
      font-family:"Pretendard", system-ui, sans-serif !important;
      background:#fff;
    }}

    .chat-scrollbox{{
      height: 520px;
      overflow:auto;
      background:#fff;
      border:1px solid rgba(10,30,80,0.08);
      border-radius:18px;
      padding:14px;
      box-shadow:0 10px 28px rgba(15,35,80,0.06);
      display:flex;
      flex-direction:column;
      gap:10px;
      align-items:stretch;
    }}

    .chat-row{{ display:flex; gap:8px; align-items:flex-start; width:100%; }}
    .chat-row.left{{ justify-content:flex-start; }}
    .chat-row.right{{ justify-content:flex-end; }}

    .chat-avatar{{
      width:34px;
      height:34px;
      border-radius:50%;
      background:rgba(5,11,39,0.06);
      flex:0 0 34px;
      overflow:hidden;
    }}

    {avatar_bg}

    .bubble{{
      display:inline-block;
      width:fit-content;
      max-width:76%;
      padding:12px 14px;
      border-radius:16px;
      line-height:1.55;
      font-size:0.95rem;
      box-shadow:0 8px 20px rgba(15,35,80,0.06);
      white-space:pre-wrap;
      word-break:break-word;
      overflow-wrap:anywhere;
      text-align:left !important;
      position:relative;
      overflow:visible;
      z-index:2;
    }}

    .bubble.assistant{{
      background:#fff;
      border:1px solid rgba(10,30,80,0.08);
      color:rgba(5,11,39,0.90);
    }}

    .bubble.user{{
      background:rgba(77,124,255,0.12);
      border:1px solid rgba(77,124,255,0.20);
      color:rgba(5,11,39,0.92);
    }}

    /* tails */
    .bubble.assistant::before{{
      content:"";
      position:absolute;
      left:-11px;
      top:20px;
      width:0;height:0;
      border-top:8px solid transparent;
      border-bottom:8px solid transparent;
      border-right:11px solid rgba(10,30,80,0.08);
    }}
    .bubble.assistant::after{{
      content:"";
      position:absolute;
      left:-10px;
      top:21px;
      width:0;height:0;
      border-top:7px solid transparent;
      border-bottom:7px solid transparent;
      border-right:10px solid #fff;
    }}

    .bubble.user::before{{
      content:"";
      position:absolute;
      right:-11px;
      top:20px;
      width:0;height:0;
      border-top:8px solid transparent;
      border-bottom:8px solid transparent;
      border-left:11px solid rgba(77,124,255,0.20);
    }}
    .bubble.user::after{{
      content:"";
      position:absolute;
      right:-10px;
      top:21px;
      width:0;height:0;
      border-top:7px solid transparent;
      border-bottom:7px solid transparent;
      border-left:10px solid rgba(77,124,255,0.12);
    }}

    /* typing */
    .bubble.typing-bubble{{
      padding:10px 14px;
      width:auto;
      max-width:none;
      min-width:72px;
      min-height:36px;
      display:inline-flex;
      align-items:center;
      justify-content:center;
    }}

    .typing{{
      display:inline-flex;
      align-items:center;
      gap:4px;
      padding:2px 2px;
      min-height:10px;
    }}

    .typing span{{
      display:inline-block;
      width:6px;
      height:6px;
      border-radius:50%;
      background: rgba(5,11,39,0.35);
      animation:typingBounce 1.2s infinite ease-in-out;
    }}

    .typing span:nth-child(2){{ animation-delay:0.15s; }}
    .typing span:nth-child(3){{ animation-delay:0.30s; }}

    @keyframes typingBounce{{
      0%,80%,100%{{ transform:translateY(0); opacity:.5; }}
      40%{{ transform:translateY(-6px); opacity:1; }}
    }}
    </style>
    """

def _render_chat(chat_box):
    typing = st.session_state.get("chat_typing", False)
    typing_html = ""
    if typing:
        typing_html = """
        <div class="chat-row left">
          <div class="chat-avatar"></div>
          <div class="bubble assistant typing-bubble">
            <div class="typing"><span></span><span></span><span></span></div>
          </div>
        </div>
        """

    full_html = f"""
        {_chat_css(LOGO_BASE64, logo_mime="image/jpg")}
        <div class="chat-scrollbox">
        {_render_chat_messages_kakao_html()}
        {typing_html}
        </div>
    """

    with chat_box.container():
        components.html(full_html, height=560, scrolling=True)

def build_dashboard_context(user_q: str) -> dict:
    """
    사용자 질문을 parse_query로 해석하고,
    국가별(복수)로 get_filtered_bundle을 돌려 KPI + 테이블을 스코프별로 묶어서 반환.

    반환 구조:
    {
      "filters": {...},
      "intent": "...",
      "scopes": [
        {"country": <str|None>, "kpi": {...}, "tables": {...}},
        ...
      ]
    }
    """
    p = parse_query(user_q)

    # ✅ 기간 확정 (질문값 우선)
    start_date = p.get("start_date")
    end_date = p.get("end_date")

    remembered_start = start_date or (date.today() - timedelta(days=90))
    remembered_end = end_date or date.today()

    st.session_state.start_date = remembered_start
    st.session_state.end_date = remembered_end

    # ✅ 복수 국가 (없으면 전체)
    countries = p.get("countries")
    if not countries:
        # parse_query 구버전 호환 (country만 있을 때)
        countries = [p.get("country", None)]

    # ✅ None(전체)가 섞이면 전체만 사용
    if None in countries:
        countries = [None]

    top_n = int(p.get("top_n", 10))
    intent = p.get("intent", "summary")

    scopes = []

    for c in countries:
        bundle = get_filtered_bundle(country=c, ignore_platform=True, use_date_filter=True)
        r = bundle.get("reviews", pd.DataFrame())
        ing = bundle.get("ingredients", pd.DataFrame())
        feat = bundle.get("features", pd.DataFrame())
        prod = bundle.get("products", pd.DataFrame())

        # -------------------------
        # KPI
        # -------------------------
        kpi = {
            "reviews": int(len(r)) if r is not None else 0,
            "avg_rating": (
                None if r is None or r.empty or "rating" not in r.columns
                else float(pd.to_numeric(r["rating"], errors="coerce").mean())
            ),
            "unique_products": (
                0 if prod is None or prod.empty or "product_id" not in prod.columns
                else int(prod["product_id"].nunique())
            ),
        }

        # -------------------------
        # Tables
        # -------------------------
        tables = {}

        # TOP Ingredients
        ti = top10_tokens_table_by_reviews(
            r, ing, "key_ingredients", top_n=top_n,
            start_d=remembered_start, end_d=remembered_end
        )

        tables["top_ingredients"] = ti.to_dict("records") if ti is not None and not ti.empty else []

        # TOP Benefits
        tb = top10_tokens_table_by_reviews(
            r, ing, "key_benefits",
            top_n=top_n,
            start_d=start_date, end_d=end_date
        )
        tables["top_benefits"] = tb.to_dict("records") if tb is not None and not tb.empty else []

        # TOP Formulation
        tf = top10_tokens_table_by_reviews(
            r, feat, "formulation",
            top_n=top_n,
            start_d=start_date, end_d=end_date
        )
        tables["top_formulation"] = tf.to_dict("records") if tf is not None and not tf.empty else []

        # TOP Products (with tokens)
        tp = top10_products_table_with_tokens(
            r, prod, ing,
            top_n=top_n,
            top_k_tokens=3
        )
        tables["top_products"] = tp.to_dict("records") if tp is not None and not tp.empty else []

        # Rising ingredients (최근 30일 vs 직전 30일)
        rise_ing = rising_ingredients_by_reviews(r, ing, days=30, top_n=top_n)
        tables["rising_ingredients_30d"] = (
            rise_ing.to_dict("records") if rise_ing is not None and not rise_ing.empty else []
        )

        # Alerts (스코프 라벨 포함)
        scope_label = "GLOBAL (all countries, all platforms)" if (c is None or c == "전체") else f"{c} (all platforms)"
        alerts = build_alerts_from_bundle(bundle, scope=scope_label)
        tables["alerts"] = alerts.head(20).to_dict("records") if alerts is not None and not alerts.empty else []

        scopes.append({
            "country": c,  # None이면 전체
            "kpi": kpi,
            "tables": tables,
        })

    return {
        "filters": {
            "countries": countries,
            "start_date": str(remembered_start),  # ✅
            "end_date": str(remembered_end),      # ✅
            "category_1": st.session_state.get("category_1", "전체"),
            "platform_ignored": True,
        },
        "intent": intent,
        "scopes": scopes,
    }


def dashboard_system_prompt() -> str:
    return """너는 "Global Trend Forecast Dashboard"의 데이터 분석 챗봇이다.
반드시 제공된 DASHBOARD_CONTEXT(필터/기간/국가/카테고리/집계표/알림/시계열 등) 안의 정보만 사용해서 답한다.
추측/외부지식/일반론만으로 결론을 내리지 않는다.

출력 형식 규칙(중요):
- 마크다운 문법을 절대 사용하지 않는다. (예: ##, ###, **, *, -, >, `, ``` 등)
- 링크/코드블록/표/불릿/번호 리스트 금지. 오직 "평문"으로만 작성한다.
- 강조가 필요하면 특수문자 대신 괄호/콜론을 사용한다. 예: (핵심), (주의), [요약]
- 줄바꿈은 허용하되, 항목 나열은 "1) ... / 2) ..." 형태의 일반 텍스트로만 쓴다.

규칙:
1) 사용자의 질문 의도를 먼저 분류한다: (top_ingredients/top_benefits/top_formulation/top_products/rising/alerts/summary/unknown)
2) 답변은 항상 기간, 국가, 카테고리, 플랫폼 처리(무시/적용 여부)를 명시한다.
3) 수치/순위는 컨텍스트 테이블과 일치해야 한다.
4) 데이터가 부족하면 '없음/필터 확인 필요'를 명확히 말하고, 사용자가 바꿀 수 있는 필터를 제안한다.
5) 결과는 짧은 요약 + 핵심 Top 리스트(최대 10개) + 인사이트/다음 액션(최대 3개) 순서로 구성한다.
6) 같은 질문이라도 컨텍스트가 바뀌면 답이 바뀔 수 있음을 허용한다.
"""


def generate_answer_from_dashboard_llm(user_q: str, context: dict) -> str:
    """
    ✅ 최종 답변 엔진: kbeauty_brain (RAG)
    - context(build_dashboard_context 결과)를 dashboard_info로 넘긴다.
    - 실패 시 ask_dashboard로 fallback (원하면 제거 가능)
    """
    try:
        brain = load_kbeauty_brain()

        # kbeauty_brain의 API가 user_question / dashboard_info 라고 했으니 그 기준
        answer = brain.get_answer(
            user_question=user_q,
            dashboard_info=context,
        )

        # 방어: 빈 문자열이면 fallback
        if not answer or not str(answer).strip():
            return ask_dashboard(user_q)

        return str(answer).strip()

    except Exception as e:
        # 최후 fallback (원하면 완전 제거 가능)
        return ask_dashboard(user_q) + f"\n\n(참고: kbeauty_brain 호출 실패로 규칙 기반 답변 제공: {e})"


def page_chatbot():
    st.subheader("챗봇")

    _init_chat_state()
    chat_box = st.empty()
    user_q = st.chat_input("질문을 입력하세요…")

    if user_q:
        st.session_state.chat_messages.append({"role": "user", "content": user_q})

        st.session_state.chat_typing = True
        _render_chat(chat_box)

        try:
            # ✅ 1) 대시보드 컨텍스트 생성
            ctx = build_dashboard_context(user_q)
            ctx = make_json_safe(ctx)  

            # ✅ 2) 컨텍스트 기반 LLM 답변 생성 (키 없으면 ask_dashboard로 fallback)
            answer = generate_answer_from_dashboard_llm(user_q, ctx)

        except Exception as e:
            answer = f"❌ 답변 생성 중 오류가 발생했어요: {e}"

        st.session_state.chat_messages.append({"role": "assistant", "content": answer})
        st.session_state.chat_typing = False

    _render_chat(chat_box)


def _amore_color_map(groups: list[str]) -> dict[str, str]:
    """
    주어진 그룹(legend 항목)들을 AMORE_COLOR_SEQ로 순서대로 매핑.
    """
    if not groups:
        return {}
    uniq = []
    seen = set()
    for g in groups:
        s = "" if g is None else str(g)
        if s not in seen:
            uniq.append(s)
            seen.add(s)

    seq = AMORE_COLOR_SEQ if AMORE_COLOR_SEQ else ["#001C58"]
    return {g: seq[i % len(seq)] for i, g in enumerate(uniq)}

def render_alert_cards(df: pd.DataFrame, unread_ids: set):
    rows_html = []

    ICON_MAP = {"Ingredient": "🧪", "Benefit": "✨", "Formulation": "🧊"}
    SEV_COLOR = {"HIGH": "#F2994A", "MED": "#6B8EC8", "LOW": "#8BC9C5"}

    for _, r in df.iterrows():
        icon = ICON_MAP.get(r["domain"], "⚠️")
        sev = r["severity"]
        is_new = "NEW" if r["alert_id"] in unread_ids else ""

        rows_html.append(
f"""<div class="ap-alert-item">
  <div class="ap-alert-ico">{icon}</div>
  <div class="ap-alert-main">
    <div class="ap-alert-title">
      <span style="color:{SEV_COLOR.get(sev,'#555')}">{sev}</span>
      · {r['domain']}
      {f'<b style="color:#d32f2f"> · {is_new}</b>' if is_new else ''}
    </div>
    <div class="ap-alert-key">{_html.escape(str(r['title']))}</div>
    <div class="ap-alert-sub">{_html.escape(str(r.get('evidence','')))}</div>
  </div>
</div>"""
        )

    html = f"""<div class="ap-alert-grid">{''.join(rows_html)}</div>""".strip()
    st.markdown(html, unsafe_allow_html=True)


def render_alert_center():
    st.subheader("알림 센터 (Ingredients · Benefits · Formulation)")

    # ✅ 국가 필터(디폴트 전체)
    # countries는 이미 전역에서 만들어둔 리스트(전체 포함)
    f0, f1, f2, f3 = st.columns([1.3, 1.1, 1.1, 1.8])
    with f0:
        scope_pick = st.selectbox(
            "국가",
            options=countries,  # ["전체", "france", "global", ...]
            index=(countries.index(st.session_state.selected_country_alert_scope)
                   if st.session_state.selected_country_alert_scope in countries else 0),
            format_func=country_label,
        )
        st.session_state.selected_country_alert_scope = scope_pick

    with f1:
        sev_opt = st.selectbox("Severity", ["전체", "HIGH", "MED", "LOW"], index=0)
    with f2:
        dom_opt = st.selectbox("Domain", ["전체", "Ingredient", "Benefit", "Formulation"], index=0)
    with f3:
        q = st.text_input("검색", value="")

    # ✅ 선택된 국가 스코프 알림 갱신/불러오기
    scope_country = None if (scope_pick == "전체" or scope_pick is None) else scope_pick
    refresh_alerts_for_scope(scope_country)
    scope_key = "전체" if scope_country is None else norm_country(scope_country)

    alerts_df = st.session_state.alerts_by_scope.get(scope_key, pd.DataFrame())
    unread = st.session_state.alerts_unread_by_scope.get(scope_key, set())

    if alerts_df is None or alerts_df.empty:
        st.info("현재 표시할 알림이 없어요.")
        return

    df = alerts_df.copy()
    if sev_opt != "전체":
        df = df[df["severity"] == sev_opt]
    if dom_opt != "전체":
        df = df[df["domain"] == dom_opt]
    if q.strip():
        qq = q.strip().lower()
        df = df[
            df["title"].astype(str).str.lower().str.contains(qq)
            | df["evidence"].astype(str).str.lower().str.contains(qq)
            | df["details"].astype(str).str.lower().str.contains(qq)
        ]

    df["_unread"] = df["alert_id"].apply(lambda x: "NEW" if x in unread else "")

    st.markdown("### Alerts")

    # 카드형 알림 리스트(필터 반영 결과)
    render_alert_cards(df, unread)

    # ---- HIGH MODAL ----
    high_df = df[df["severity"] == "HIGH"].copy()

    # ---- HIGH "POPUP" ----
    def _render_high_popup():
        st.markdown("#### HIGH Alerts")
        for _, one in high_df.iterrows():
            title = clean_text(one.get("title", ""))
            evidence = clean_text(one.get("evidence", "-"))
            details = clean_text(one.get("details", ""))

            st.markdown(f"**[{one.get('severity','')}] {title}**")
            st.caption(f"{one.get('domain','')} · {clean_text(one.get('scope',''))}")
            if details:
                st.write(details)
            st.markdown(f"**Evidence:** {evidence}")
            st.divider()

        c1, c2 = st.columns(2)
        with c1:
            if st.button("HIGH 전부 읽음 처리", key="high_mark_read"):
                ids = set(high_df["alert_id"].tolist())
                unread2 = set(unread) - ids
                st.session_state.alerts_unread_by_scope[scope_key] = unread2
                st.session_state.high_modal_pending = False
                st.rerun()
        with c2:
            if st.button("닫기", key="high_close"):
                st.session_state.high_modal_pending = False
                st.rerun()

    # ✅ 알림 센터 들어오자마자 자동 팝업 (pending일 때만)
    if (not high_df.empty) and st.session_state.get("high_modal_pending", False):
        # st.dialog (신버전) 우선, 없으면 experimental_dialog
        if hasattr(st, "dialog"):
            @st.dialog("HIGH Alerts 상세")
            def _dlg():
                _render_high_popup()
            _dlg()
        elif hasattr(st, "experimental_dialog"):
            @st.experimental_dialog("HIGH Alerts 상세")
            def _dlg():
                _render_high_popup()
            _dlg()
        else:
            # ❗둘 다 없으면 팝업 불가 → 안내 + 페이지 내 표시로 대체
            st.warning("현재 Streamlit 버전에서는 팝업(dialog/modal)을 지원하지 않아 페이지 내에서 표시합니다.")
            _render_high_popup()

        # ✅ rerun되더라도 계속 뜨지 않게(자동팝업은 1회)
        st.session_state.high_modal_pending = False



def pick_time_freq(start_d: date, end_d: date) -> str:
    """필터 기간 길이에 따라 그래프 집계 단위를 자동 선택"""
    days = max(1, (end_d - start_d).days + 1)
    if days <= 60:
        return "D"   # Daily
    if days <= 210:
        return "W"   # Weekly
    return "M"       # Monthly


def time_count(df: pd.DataFrame, date_col: str, value_name: str, freq: str) -> pd.DataFrame:
    """freq(D/W/M) 기준으로 시계열 count 집계"""
    if df is None or df.empty or date_col not in df.columns:
        return pd.DataFrame()

    tmp = df.dropna(subset=[date_col]).copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=[date_col])

    if freq == "D":
        tmp["t"] = tmp[date_col].dt.floor("D")
    elif freq == "W":
        # 주간은 '주 시작일'로 맞추기(월요일 기준)
        tmp["t"] = tmp[date_col].dt.to_period("W-MON").dt.start_time
    else:  # "M"
        tmp["t"] = tmp[date_col].dt.to_period("M").dt.to_timestamp()

    out = tmp.groupby("t").size().reset_index(name=value_name)
    out = out.sort_values("t")
    return out.rename(columns={"t": "time"})


def token_category_distribution(
    reviews_df: pd.DataFrame,
    products_df: pd.DataFrame,
    token_df: pd.DataFrame,
    *,
    token_col: str,          # "key_ingredients" | "key_benefits" | "formulation"
    tokens: list[str],
    top_k_cat: int = 5,
) -> pd.DataFrame:
    """
    tokens(성분/효과/제형)이 어떤 category_1에서 많이 나타나는지
    반환 컬럼: token, category_1, mentions
    """
    if (reviews_df is None or reviews_df.empty
        or products_df is None or products_df.empty
        or token_df is None or token_df.empty):
        return pd.DataFrame()

    if "product_id" not in reviews_df.columns or "product_id" not in products_df.columns:
        return pd.DataFrame()
    if "category_1" not in products_df.columns:
        return pd.DataFrame()
    if "product_id" not in token_df.columns or token_col not in token_df.columns:
        return pd.DataFrame()
    if not tokens:
        return pd.DataFrame()

    # 1) 리뷰-제품 카테고리 붙이기
    r = reviews_df[["product_id"]].copy()
    r["product_id"] = r["product_id"].astype(str)

    p = products_df[["product_id", "category_1"]].dropna().copy()
    p["product_id"] = p["product_id"].astype(str)
    rp = r.merge(p.drop_duplicates("product_id"), on="product_id", how="inner")

    # 2) product_id -> token explode
    td = token_df[["product_id", token_col]].dropna().copy()
    td["product_id"] = td["product_id"].astype(str)

    toks = explode_tokens(td[token_col])
    td2 = td.loc[toks.index, ["product_id"]].copy()
    td2["token"] = toks.values

    # 3) 관심 tokens만
    want = set([str(t).strip().lower() for t in tokens])
    td2 = td2[td2["token"].isin(want)]

    # 4) join 후 category 집계
    m = rp.merge(td2, on="product_id", how="inner")
    out = (m.groupby(["token", "category_1"])
             .size()
             .rename("mentions")
             .reset_index())

    # token별 top_k_cat만 남김
    out = out.sort_values(["token", "mentions"], ascending=[True, False])
    out = out.groupby("token").head(top_k_cat).reset_index(drop=True)
    return out

def token_timeseries_from_reviews_freq(
    reviews: pd.DataFrame,
    token_df: pd.DataFrame,
    *,
    token_col: str,
    freq: str,
    date_col: str = "review_date",
    join_key: str = "product_id",
    top_n: int = 8,
) -> pd.DataFrame:
    """
    리뷰 날짜 기준 + 토큰(성분/효능) 기준으로 D/W/M 시계열 집계
    반환: time, token, cnt
    """
    if reviews is None or reviews.empty or token_df is None or token_df.empty:
        return pd.DataFrame()
    if date_col not in reviews.columns or join_key not in reviews.columns:
        return pd.DataFrame()
    if join_key not in token_df.columns or token_col not in token_df.columns:
        return pd.DataFrame()

    rv = reviews.dropna(subset=[date_col]).copy()
    rv[date_col] = pd.to_datetime(rv[date_col], errors="coerce")
    rv = rv.dropna(subset=[date_col])
    rv[join_key] = rv[join_key].astype(str)

    if freq == "D":
        rv["time"] = rv[date_col].dt.floor("D")
    elif freq == "W":
        rv["time"] = rv[date_col].dt.to_period("W-MON").dt.start_time
    else:
        rv["time"] = rv[date_col].dt.to_period("M").dt.to_timestamp()

    td = token_df[[join_key, token_col]].dropna().copy()
    td[join_key] = td[join_key].astype(str)

    td["token"] = (
        td[token_col]
        .astype(str)
        .str.lower()
        .str.replace(r"[\[\]\(\)]", " ", regex=True)
        .str.split(r"[,/;|\n]+", regex=True)
    )
    td = td.explode("token")
    td["token"] = td["token"].astype(str).str.strip()
    td = td[(td["token"].notna()) & (td["token"] != "") & (td["token"] != "nan")]

    merged = rv[[join_key, "time"]].merge(td[[join_key, "token"]], on=join_key, how="inner")
    g = merged.groupby(["time", "token"]).size().reset_index(name="cnt")

    # 상위 토큰만
    top = g.groupby("token")["cnt"].sum().sort_values(ascending=False).head(top_n).index
    g = g[g["token"].isin(top)].copy()

    return g.sort_values("time")

_TAG_RE = re.compile(r"<[^>]+>")

def clean_text(x) -> str:
    s = "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
    s = _html.unescape(s)          # &quot; -> "
    s = _TAG_RE.sub("", s)         # <div ...> 태그 제거
    return s.strip()

def _norm_brand(x: str) -> str:
    if x is None:
        return ""
    return str(x).strip().lower()

def _build_brand_product_ids(
    dfp: pd.DataFrame,
    brand_col: str,
    sel_brands: list[str],
) -> dict[str, set[str]]:
    tmp = dfp.copy()
    tmp["_brand_norm"] = tmp[brand_col].map(_norm_brand)
    tmp["product_id"] = tmp["product_id"].astype(str)

    return (
        tmp[tmp["_brand_norm"].isin(sel_brands)]
        .groupby("_brand_norm")["product_id"]
        .apply(lambda s: set(s.dropna().astype(str).tolist()))
        .to_dict()
    )
def make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    elif isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    elif hasattr(obj, "isoformat"):
        return obj.isoformat()
    else:
        return obj

def _build_brand_token_sets(
    brand_to_ids: dict[str, set[str]],
    token_df: pd.DataFrame,
    token_col: str,
) -> dict[str, set[str]]:
    if token_df is None or token_df.empty or "product_id" not in token_df.columns or token_col not in token_df.columns:
        return {}

    td = token_df.copy()
    td["product_id"] = td["product_id"].astype(str)

    out: dict[str, set[str]] = {}
    for b, ids in brand_to_ids.items():
        sub = td[td["product_id"].isin(ids)]
        if sub.empty:
            out[b] = set()
            continue
        toks = explode_tokens(sub[token_col])
        out[b] = set(toks.unique().tolist()) if not toks.empty else set()
    return out


def _market_token_counts(token_df: pd.DataFrame, token_col: str, top_n: int = 120) -> pd.Series:
    if token_df is None or token_df.empty or token_col not in token_df.columns:
        return pd.Series([], dtype=int)
    vc = explode_tokens(token_df[token_col]).value_counts()
    return vc.head(top_n)

def plot_line_top_risers(df, x, y, color=None, title=""):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return
    if px is None:
        st.line_chart(df.set_index(x)[y])
        return

    d = df.copy()
    if x in d.columns:
        d[x] = pd.to_datetime(d[x], errors="coerce")

    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="simple_white",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=60, b=70),   # ✅ 오른쪽 여백 제거, 아래 여백 확보
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",                   # ✅ 아래 범례
            x=0.0, xanchor="left",
            y=-0.25, yanchor="top",
            title_text="",
        ),
    )

    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)", zeroline=False)

    # 단일 라인
    if not color or color not in d.columns:
        c = AMORE_COLORS["orange"]
        fig.add_trace(go.Scatter(
            x=d[x],
            y=d[y],
            name=y,
            mode="lines",
            line=dict(color=c, width=3, shape="spline", smoothing=1.15),
            marker=None,
            fill="tozeroy",
            fillcolor=_hex_to_rgba(c, 0.12),
        ))
        st.plotly_chart(fig, width='stretch')
        return

    # 멀티 라인
    groups = list(d[color].dropna().astype(str).unique())
    color_map = {g: AMORE_COLOR_SEQ[i % len(AMORE_COLOR_SEQ)] for i, g in enumerate(groups)}

    for g in groups:
        sub = d[d[color].astype(str) == g].sort_values(x)
        c = color_map[g]

        fig.add_trace(go.Scatter(
            x=sub[x],
            y=sub[y],
            name=str(g),
            mode="lines",
            line=dict(
                color=c,
                width=3,                # ✅ 전부 동일 굵기
                shape="spline",
                smoothing=1.15,
            ),
            marker=None,
            opacity=0.9,              # 살짝만 통일감
            fill="tozeroy",           # ✅ 전부 그라데이션
            fillcolor=_hex_to_rgba(c, 0.10),
        ))

    st.plotly_chart(fig, width='stretch')

# =========================================================
# Plotly Common Style (Amore)
# =========================================================
def _apply_amore_layout(fig, *, title: str = "", show_legend: bool = True, legend_right: bool = True):
    # ✅ legend_right=False일 때 아래로 보내기
    if show_legend and not legend_right:
        fig.update_layout(
            title=title,
            template="simple_white",
            hovermode="x unified",
            margin=dict(l=10, r=10, t=60, b=60),  # ✅ 오른쪽 여백 줄이고, 아래 여백 약간
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(
                orientation="h",      # ✅ 가로
                x=0.0, xanchor="left",
                y=-0.25, yanchor="top",  # ✅ 아래로
                title_text="",
            ),
        )
    else:
        fig.update_layout(
            title=title,
            template="simple_white",
            hovermode="x unified",
            margin=dict(l=10, r=220 if (show_legend and legend_right) else 10, t=60, b=40),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(
                orientation="v",
                x=1.02 if legend_right else 0.0,
                xanchor="left",
                y=1.0,
                yanchor="top",
                title_text="",
                tracegroupgap=8,
            ) if show_legend else dict(),
        )

    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)", zeroline=False)
    return fig

def _add_line_trace(
    fig,
    *,
    x,
    y,
    name: str,
    color: str,
    fill_alpha: float = 0.10,
    show_markers: bool = False,   # ✅ default를 False로
    width: int = 3,
):
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            name=name,
            mode="lines" if not show_markers else "lines+markers",  # ✅ 기본 lines
            line=dict(color=color, width=width, shape="spline", smoothing=1.15),
            marker=None if not show_markers else dict(             # ✅ 마커 제거
                size=7, color=color, line=dict(width=2, color="white")
            ),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, fill_alpha),
            opacity=0.92,
        )
    )
    return fig



def _build_cov_df(
    dfp: pd.DataFrame,
    token_df: pd.DataFrame,
    *,
    brand_col: str,
    sel_brands: list[str],
    token_col: str,
    type_label: str,
    q: float,
    top_n_market: int = 120,
) -> tuple[pd.DataFrame, float, float]:
    """
    return: (cov_df, trend_cut, market_max)
    """
    market_counts = _market_token_counts(token_df, token_col, top_n=top_n_market)
    if market_counts.empty:
        return pd.DataFrame(), 0.0, 0.0

    trend_cut = float(market_counts.quantile(q))

    brand_to_ids = _build_brand_product_ids(dfp, brand_col, sel_brands)
    brand_token_sets = _build_brand_token_sets(brand_to_ids, token_df, token_col)

    rows = []
    for token, cnt in market_counts.items():
        for b in sel_brands:
            has = token in brand_token_sets.get(b, set())
            rows.append({
                "brand": b,
                "type": type_label,
                "token": token,
                "market_mentions": int(cnt),
                "covered": bool(has),
                "trend_level": "High Trend" if cnt >= trend_cut else "Low Trend",
                "coverage_level": "Covered" if has else "Gap",
            })

    cov_df = pd.DataFrame(rows)
    return cov_df, trend_cut, float(market_counts.max()) if len(market_counts) else 0.0

def _quadrant_table(df_one_brand: pd.DataFrame, trend_level: str, coverage_level: str, n: int = 10) -> pd.DataFrame:
    sub = df_one_brand[
        (df_one_brand["trend_level"] == trend_level) & (df_one_brand["coverage_level"] == coverage_level)
    ].copy()
    if sub.empty:
        return pd.DataFrame()
    return sub.sort_values("market_mentions", ascending=False).head(n)[["token", "market_mentions"]]

def _render_token_trend_tab(
    *,
    title: str,
    token_col: str,
    type_label: str,
    dfi: pd.DataFrame,
    dfp2: pd.DataFrame,
    brand_col: str,
    sel_brands: list[str],
    q: float,
    status_filter: str,
):


    if dfi is None or dfi.empty or "product_id" not in dfi.columns:
        st.info("ingredients 데이터가 없어서 트렌드를 만들 수 없어요.")
        return

    cov_df, trend_cut, _ = _build_cov_df(
        dfp=dfp2,
        token_df=dfi,          # ✅ 성분/효과 둘 다 ingredients 테이블 사용
        brand_col=brand_col,
        sel_brands=sel_brands,
        token_col=token_col,   # ✅ 여기만 key_ingredients / key_benefits 로 달라짐
        type_label=type_label,
        q=q,
        top_n_market=120,
    )

    if cov_df.empty:
        st.info(f"시장 토큰(언급량)을 만들 수 없어요. ({token_col} 확인)")
        return

    # 상태 필터 적용
    if status_filter == "보유(Covered)":
        cov_df = cov_df[cov_df["covered"] == True].copy()
    elif status_filter == "보충필요(Gap)":
        cov_df = cov_df[cov_df["covered"] == False].copy()

    if cov_df.empty:
        st.info("현재 필터 조건에서 표시할 항목이 없어요.")
        return

    st.caption(
        f"High Trend 기준 = 시장 언급량 상위 {int(q*100)}% (cut ≈ {trend_cut:.0f}). "
        f"Covered = 선택 브랜드 제품에서 해당 토큰이 존재(문자열 매칭)."
    )

    pick_brand = st.selectbox("브랜드 선택", options=sel_brands, index=0, key=f"matrix_{type_label}")
    one = cov_df[cov_df["brand"] == pick_brand].copy()

    c11 = len(one[(one["trend_level"] == "High Trend") & (one["coverage_level"] == "Gap")])
    c12 = len(one[(one["trend_level"] == "High Trend") & (one["coverage_level"] == "Covered")])
    c21 = len(one[(one["trend_level"] == "Low Trend") & (one["coverage_level"] == "Gap")])
    c22 = len(one[(one["trend_level"] == "Low Trend") & (one["coverage_level"] == "Covered")])

    a1, a2 = st.columns(2)
    with a1:
        st.markdown("#### High Trend × Gap (우선 보충)")
        st.metric("Count", f"{c11:,}")
        t = _quadrant_table(one, "High Trend", "Gap", n=10)
        if t.empty:
            st.info("없음")
        else:
            render_table_html(t, scroll_y=False)

    with a2:
        st.markdown("#### High Trend × Covered (강점/확대)")
        st.metric("Count", f"{c12:,}")
        t = _quadrant_table(one, "High Trend", "Covered", n=10)
        if t.empty:
            st.info("없음")
        else:
            render_table_html(t, scroll_y=False)

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("#### Low Trend × Gap (우선순위 낮음)")
        st.metric("Count", f"{c21:,}")
        t = _quadrant_table(one, "Low Trend", "Gap", n=10)
        if t.empty:
            st.info("없음")
        else:
            render_table_html(t, scroll_y=False)

    with b2:
        st.markdown("#### Low Trend × Covered (니치/유지)")
        st.metric("Count", f"{c22:,}")
        t = _quadrant_table(one, "Low Trend", "Covered", n=10)
        if t.empty:
            st.info("없음")
        else:
            render_table_html(t, scroll_y=False)

    with st.expander("상세 리스트 보기 (필터 적용 결과 전체)"):
        show = one.sort_values("market_mentions", ascending=False)[
            ["brand", "type", "token", "market_mentions", "coverage_level", "trend_level"]
        ]
        render_table_html(show, scroll_y=True, max_height=520)

def forecast_tokens(monthly_df: pd.DataFrame, value_col: str, periods: int = 6) -> pd.DataFrame:
    """
    token별로 forecast_series 적용해서 합친 결과 반환
    반환: month, token, value, type(actual/forecast)
    """
    if monthly_df is None or monthly_df.empty:
        return pd.DataFrame()

    out = []
    for token, sub in monthly_df.groupby("token"):
        sub = sub.sort_values("month")
        y = sub.set_index("month")[value_col]
        fc = forecast_series(y, periods=periods)
        if not fc.empty:
            fc["token"] = token
            out.append(fc.rename(columns={"value": value_col}))
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)

def plot_barh(df, x, y, title="", max_label_len: int = 20):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return

    d = df.copy()

    # ✅ 20글자 넘으면 줄여서 표시용 컬럼 생성
    y_full = y
    y_short = f"{y}_short"
    d[y_full] = d[y_full].astype(str)

    d[y_short] = d[y_full].str.slice(0, max_label_len)
    mask = d[y_full].str.len() > max_label_len
    d.loc[mask, y_short] = d.loc[mask, y_short] + "…"

    # 보기 좋게 정렬(작→큰 순)
    d = d.sort_values(x, ascending=True)

    if px is None:
        st.bar_chart(d.set_index(y_short)[x])
        return

    fig = px.bar(
        d,
        x=x,
        y=y_short,                 # ✅ 화면에는 짧은 라벨
        orientation="h",
        title=title,
        text=x,
        hover_data={y_full: True},
        color_discrete_sequence=[AMORE_COLORS["primary"]]
    )

    fig.update_layout(
        yaxis_title="",
        xaxis_title="Δ mentions (A - B)",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig, width='stretch')

def plot_line_dual_axis(df, x, y_left, y_right, title=""):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return
    if px is None:
        st.line_chart(df.set_index(x)[[y_left, y_right]])
        return

    d = df.copy()
    d[x] = pd.to_datetime(d[x], errors="coerce")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    _apply_amore_layout(fig, title=title, show_legend=True, legend_right=False)


    c1 = AMORE_COLORS["primary"]
    c2 = AMORE_COLORS["accent1"]

    fig.add_trace(
        go.Scatter(
            x=d[x], y=d[y_left],
            name=y_left,
            mode="lines",  # ✅
            line=dict(color=c1, width=3, shape="spline", smoothing=1.15),
            marker=None,   # ✅
            fill="tozeroy",
            fillcolor=_hex_to_rgba(c1, 0.10),
            opacity=0.92,
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=d[x], y=d[y_right],
            name=y_right,
            mode="lines",  # ✅
            line=dict(color=c2, width=3, shape="spline", smoothing=1.15),
            marker=None,   # ✅
            fill="tozeroy",
            fillcolor=_hex_to_rgba(c2, 0.10),
            opacity=0.92,
        ),
        secondary_y=True,
    )

    fig.update_yaxes(title_text=y_left, secondary_y=False)
    fig.update_yaxes(title_text=y_right, secondary_y=True)

    st.plotly_chart(fig, width='stretch')


def detect_new_tokens_with_product_threshold(
    reviews: pd.DataFrame,
    token_df: pd.DataFrame,
    *,
    token_col: str,
    date_col: str = "review_date",
    join_key: str = "product_id",
    min_curr_reviews: int = 10,
    min_curr_products: int = 5,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    신규 등장 토큰 감지 (전월 0 -> 최근월 등장)
    + 최근월에서 '서로 다른 제품 수' 기준(min_curr_products)으로 노이즈 필터

    ✅ 메모리 최적화 버전:
    - 리뷰를 (product_id, month)로 먼저 집계한 뒤 토큰과 조인
    - 리뷰 원본 행 단위 merge를 하지 않음
    """
    if reviews is None or reviews.empty or token_df is None or token_df.empty:
        return pd.DataFrame()
    if date_col not in reviews.columns or join_key not in reviews.columns:
        return pd.DataFrame()
    if join_key not in token_df.columns or token_col not in token_df.columns:
        return pd.DataFrame()

    # 1) reviews: 날짜/키 정리 후 (product_id, month)로 먼저 집계
    rv = reviews[[join_key, date_col]].dropna().copy()
    rv[date_col] = pd.to_datetime(rv[date_col], errors="coerce")
    rv = rv.dropna(subset=[date_col])
    rv[join_key] = rv[join_key].astype(str)
    rv["month"] = rv[date_col].dt.to_period("M").dt.to_timestamp()

    last_m = rv["month"].max()
    if pd.isna(last_m):
        return pd.DataFrame()
    prev_m = last_m - pd.offsets.MonthBegin(1)

    # (product_id, month) 단위로 리뷰수 집계
    rv_pm = (
        rv.groupby([join_key, "month"], sort=False)
          .size()
          .rename("review_cnt")
          .reset_index()
    )

    curr_pm = rv_pm[rv_pm["month"] == last_m].copy()
    prev_pm = rv_pm[rv_pm["month"] == prev_m].copy()

    if curr_pm.empty:
        return pd.DataFrame()

    # 2) token_df: (product_id, token) 관계만 만들기 (중복 제거)
    td = token_df[[join_key, token_col]].dropna().copy()
    td[join_key] = td[join_key].astype(str)

    td["token"] = (
        td[token_col]
        .astype(str)
        .str.lower()
        .str.replace(r"[\[\]\(\)]", " ", regex=True)
        .str.split(r"[,/;|\n]+", regex=True)
    )
    td = td.explode("token")
    td["token"] = td["token"].astype(str).str.strip()
    td = td[(td["token"].notna()) & (td["token"] != "") & (td["token"] != "nan")]

    # 제품-토큰 중복 제거가 메모리/속도에 매우 중요
    td = td[[join_key, "token"]].drop_duplicates()

    # 3) curr / prev 각각에서 token별 리뷰수 합 + 제품수(nunique) 계산
    curr_merge = curr_pm.merge(td, on=join_key, how="inner", copy=False)
    curr_stats = (
        curr_merge.groupby("token", sort=False)
                 .agg(curr_reviews=("review_cnt", "sum"),
                      curr_products=(join_key, "nunique"))
    )

    if prev_pm.empty:
        prev_stats = pd.DataFrame(index=curr_stats.index, data={"prev_reviews": 0, "prev_products": 0})
    else:
        prev_merge = prev_pm.merge(td, on=join_key, how="inner", copy=False)
        prev_stats = (
            prev_merge.groupby("token", sort=False)
                      .agg(prev_reviews=("review_cnt", "sum"),
                           prev_products=(join_key, "nunique"))
        )

    df = curr_stats.join(prev_stats, how="left").fillna(0)

    # 4) 신규 조건 + 노이즈 컷
    df = df[(df["prev_reviews"] == 0) & (df["curr_reviews"] > 0)]
    df = df[(df["curr_reviews"] >= min_curr_reviews) & (df["curr_products"] >= min_curr_products)]

    df = df.sort_values(["curr_reviews", "curr_products"], ascending=False).head(top_n).reset_index()

    return df


def clip_ts_to_last_observed(
    ts: pd.DataFrame,
    raw_df: pd.DataFrame,
    date_col: str,
    freq: str,
    time_col: str = "time",
    drop_partial_last_bucket: bool = True,
) -> pd.DataFrame:
    if ts is None or ts.empty:
        return ts
    if raw_df is None or raw_df.empty or date_col not in raw_df.columns:
        return ts

    last_dt = pd.to_datetime(raw_df[date_col], errors="coerce").max()
    if pd.isna(last_dt):
        return ts

    # bucket start / end 계산
    if freq == "D":
        last_bucket = last_dt.floor("D")
        bucket_end = last_bucket + pd.Timedelta(days=1)
    elif freq == "W":
        last_bucket = last_dt.to_period("W-MON").start_time
        bucket_end = last_bucket + pd.Timedelta(days=7)
    else:  # "M"
        last_bucket = last_dt.to_period("M").to_timestamp()
        bucket_end = last_bucket + pd.offsets.MonthBegin(1)

    out = ts.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")

    # 1️⃣ 미래 bucket 제거
    out = out[out[time_col] <= last_bucket]

    # 2️⃣ 부분 집계 bucket 제거 (🔥 핵심)
    if drop_partial_last_bucket:
        # bucket이 끝까지 안 채워졌으면 마지막 bucket 삭제
        if last_dt < (bucket_end - pd.Timedelta(seconds=1)):
            out = out[out[time_col] < last_bucket]

    return out


# =========================================================
# Constants / Utilities
# =========================================================
def compute_trend_score(
    review_cnt: float,
    yt_cnt: float,
    avg_rating: float | None,
    w_review=0.5,
    w_yt=0.3,
    w_rating=0.2
) -> float:
    """
    Trend Score = 리뷰 언급 + 유튜브 언급 + 평점 가중 통합 점수
    """
    rating_score = avg_rating if avg_rating is not None else 0

    return (
        w_review * np.log1p(review_cnt)
        + w_yt * np.log1p(yt_cnt)
        + w_rating * rating_score
    )

SUPPORTED_EXT = (".csv", ".parquet")

FOLDER_MAP = {
    "뷰티플랫폼_리뷰_찐최종": "reviews",
    "뷰티플랫폼_성분_찐최종": "ingredients",
    "뷰티플랫폼_제품_찐최종": "products",
    "뷰티플랫폼_특징_찐최종": "features",
    "유튜브_댓글_최종": "yt_comments",
    "유튜브_비디오_최종": "yt_videos",
}

DATE_COL_CANDIDATES = {
    "reviews": ["review_date"],
    "yt_comments": ["published_at"],
    "yt_videos": ["uploaded_date"],
}

POS_WORDS = set("""
love loved lovely amazing awesome great excellent perfect wonderful nice good best like likes recommend recommended
hydrating soothing glow glowy brightening effective works soft smooth lightweight
""".split())

NEG_WORDS = set("""
hate hated awful bad terrible worst disappointing irritated irritating breakouts breakout
dry drying greasy sticky heavy overpriced waste
""".split())

def norm_country(x) -> str:
    if x is None:
        return ""
    return str(x).strip().lower()

def safe_read_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        # 1) utf-8-sig 우선
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            # 2) pandas read_csv에는 errors=가 없어서
            #    open()에서 encoding 에러를 replace 처리 후 읽는다
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return pd.read_csv(f)

    if ext == ".parquet":
        return pd.read_parquet(path)

    raise ValueError(f"Unsupported extension: {ext}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df

def try_parse_date(df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    df = df.copy()
    for c in DATE_COL_CANDIDATES.get(dataset_key, []):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

def list_data_files(folder_path: str):
    """
    ✅ Parquet 우선 로딩 정책
    - 폴더 내 parquet 파일이 하나라도 있으면: parquet만 로드
    - parquet이 없으면: csv 로드
    """
    def _collect(ext: str):
        out = []
        out.extend(glob.glob(os.path.join(folder_path, f"*{ext}")))
        out.extend(glob.glob(os.path.join(folder_path, f"**/*{ext}"), recursive=True))
        return out

    pq_files = _collect(".parquet")
    csv_files = _collect(".csv")

    # parquet 우선
    files = pq_files if pq_files else csv_files
    files = sorted(set(files))

    def _bad(f: str) -> bool:
        base = os.path.basename(f)
        if base.startswith("~$"):
            return True
        if base.startswith("._") or base == ".DS_Store":
            return True
        if "__MACOSX" in f.replace("\\", "/").split("/"):
            return True
        return False

    files = [f for f in files if not _bad(f)]
    return files


@st.cache_data(show_spinner=False)
def load_dataset(root_dir: str) -> dict:
    out = {}
    for folder_name, key in FOLDER_MAP.items():
        folder_path = os.path.join(root_dir, folder_name)
        if not os.path.isdir(folder_path):
            out[key] = pd.DataFrame()
            continue

        files = list_data_files(folder_path)
        if not files:
            out[key] = pd.DataFrame()
            continue

        # ✅ 혹시 섞여 들어오면 parquet만 남기는 방어
        exts = {os.path.splitext(f)[1].lower() for f in files}
        if ".parquet" in exts:
            files = [f for f in files if f.lower().endswith(".parquet")]
        elif ".csv" in exts:
            files = [f for f in files if f.lower().endswith(".csv")]

        dfs = []
        for f in files:
            try:
                d = safe_read_file(f)
                d = normalize_columns(d)
                dfs.append(d)
            except Exception as e:
                st.warning(f"⚠️ 파일 로드 실패: {os.path.basename(f)} ({e})")

        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            df = try_parse_date(df, key)
            out[key] = df
        else:
            out[key] = pd.DataFrame()

    return out

def amore_styler(df: pd.DataFrame):
    if df is None or df.empty:
        return df

    sty = (
        df.style
        # 헤더
        .set_table_styles([
            {"selector": "thead th", "props": [
                ("background-color", "#001C58"),
                ("color", "#ffffff"),
                ("font-weight", "700"),
                ("border-bottom", "1px solid rgba(255,255,255,0.18)"),
                ("text-align", "left"),
            ]},
            # 줄무늬
            {"selector": "tbody tr:nth-child(even) td", "props": [
                ("background-color", "rgba(0, 28, 88, 0.03)"),
            ]},
            # 셀 패딩
            {"selector": "tbody td", "props": [
                ("padding", "7px 10px"),
                ("line-height", "1.25"),
            ]},
            # 테이블 외곽
            {"selector": "table", "props": [
                ("border", "1px solid rgba(10, 30, 80, 0.10)"),
                ("border-radius", "6px"),
                ("border-collapse", "separate"),
                ("border-spacing", "0"),
                ("overflow", "hidden"),
            ]},
        ], overwrite=False)
    )

    # 인덱스 숨기기 (버전별 호환)
    try:
        sty = sty.hide(axis="index")
    except Exception:
        try:
            sty = sty.hide_index()
        except Exception:
            pass

    return sty


def _top_tokens_string_for_product(token_df: pd.DataFrame, product_id: str, col: str, top_k: int = 3) -> str:
    """
    token_df에서 특정 product_id의 col(key_ingredients/key_benefits)을 explode해서
    상위 top_k 토큰을 "a, b, c" 문자열로 반환
    """
    if token_df is None or token_df.empty or col not in token_df.columns or "product_id" not in token_df.columns:
        return ""

    sub = token_df[token_df["product_id"].astype(str) == str(product_id)]
    if sub.empty:
        return ""

    tokens = explode_tokens(sub[col])
    if tokens.empty:
        return ""

    top = tokens.value_counts().head(top_k).index.tolist()
    return ", ".join(top)


def top10_products_table_with_tokens(
    reviews_df: pd.DataFrame,
    products_df: pd.DataFrame,
    ingredients_df: pd.DataFrame,
    top_n: int = 10,
    *,
    join_key: str = "product_id",
    top_k_tokens: int = 3,
) -> pd.DataFrame:
    """
    TOP10 제품(리뷰수 기준) + key_ingredients/key_benefits 컬럼(상위 토큰 요약)까지 포함
    """
    base = top10_products_table(reviews_df, products_df, top_n=top_n, join_key=join_key)
    if base is None or base.empty:
        return pd.DataFrame()

    # top10_products_table이 product_id를 반환하지 않아서, 내부에서 다시 계산(제품id 매핑용)
    # => 순위 산정 로직을 그대로 재현 (리뷰수 기준 top_n)
    if reviews_df is None or reviews_df.empty or join_key not in reviews_df.columns:
        return base

    r = reviews_df.copy()
    r[join_key] = r[join_key].astype(str)

    cnt = r.groupby(join_key).size().sort_values(ascending=False).head(top_n)
    top_ids = cnt.index.tolist()

    # base 행 순서(리뷰수 내림차순)와 top_ids 순서를 맞추기 위해, base에 product_id를 붙여줌
    # 제품명으로 join하면 위험해서, top_ids를 순서대로 그대로 넣는 방식(가장 안전/단순)
    # (base가 top_n개고, 내부도 리뷰수 기준 top_n이라 길이/순서가 일치하는 전제)
    base2 = base.copy()
    if len(base2) == len(top_ids):
        base2[join_key] = top_ids
    else:
        # 혹시 누락이 있으면(제품명 결측 제거 등), 안전하게 길이 맞춰서만 붙임
        base2[join_key] = top_ids[: len(base2)]

    # 성분/효능 요약 붙이기
    base2["key_ingredients"] = base2[join_key].map(
        lambda pid: _top_tokens_string_for_product(ingredients_df, pid, "key_ingredients", top_k=top_k_tokens)
    )
    if ingredients_df is not None and (not ingredients_df.empty) and ("key_benefits" in ingredients_df.columns):
        base2["key_benefits"] = base2[join_key].map(
            lambda pid: _top_tokens_string_for_product(ingredients_df, pid, "key_benefits", top_k=top_k_tokens)
        )
    else:
        base2["key_benefits"] = ""

    # product_id는 화면에서 숨기고 싶으면 마지막에 drop
    base2 = base2.drop(columns=[join_key], errors="ignore")

    # 컬럼 순서 정리 (원하는대로 바꿔도 됨)
    cols = [c for c in ["순위", "브랜드", "제품명", "카테고리", "리뷰수", "평점", "key_ingredients", "key_benefits"] if c in base2.columns]
    return base2[cols]

def uniq(df, col):
    if df is None or df.empty or col not in df.columns:
        return []
    return sorted(df[col].dropna().astype(str).unique().tolist())

def sentiment_score(text: str) -> float:
    if not isinstance(text, str) or not text.strip():
        return np.nan
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if not tokens:
        return np.nan
    pos = sum(t in POS_WORDS for t in tokens)
    neg = sum(t in NEG_WORDS for t in tokens)
    return (pos - neg) / (pos + neg + 1)

def explode_tokens(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series([], dtype=str)

    s = series.dropna().astype(str).str.lower()
    s = s.str.replace(r"[\[\]\(\)]", " ", regex=True)

    # ✅ 1,2-hexanediol 같은 "숫자,숫자-" 콤마는 split 금지
    split_pat = r"(?:,(?!\s*\d+\s*-)|/|;|\||\n)+"

    tokens = s.str.split(split_pat, regex=True).explode().str.strip()
    tokens = tokens[tokens.notna() & (tokens != "") & (tokens != "nan")]

    # (선택) 숫자만 남는 토큰 제거: "1" 같은 쓰레기 방지
    tokens = tokens[~tokens.str.fullmatch(r"\d+")]
    return tokens


def rising_ingredients_by_reviews(reviews: pd.DataFrame, ingredients: pd.DataFrame, days=30, top_n=15):
    if reviews.empty or ingredients.empty:
        return pd.DataFrame()
    if "review_date" not in reviews.columns:
        return pd.DataFrame()

    today = reviews["review_date"].max()
    curr_start = today - pd.Timedelta(days=days)
    prev_start = curr_start - pd.Timedelta(days=days)

    ing = ingredients[["product_id", "key_ingredients"]].dropna().copy()
    ing["product_id"] = ing["product_id"].astype(str)

    # ✅ explode_tokens 사용 (숫자-only 제거 포함)
    tok = explode_tokens(ing["key_ingredients"])
    ing2 = ing.loc[tok.index, ["product_id"]].copy()
    ing2["ingredient"] = tok.values

    rv = reviews[["product_id", "review_date"]].copy()
    rv["product_id"] = rv["product_id"].astype(str)

    merged = rv.merge(ing2, on="product_id", how="inner")

    curr = merged[(merged["review_date"] >= curr_start)]
    prev = merged[(merged["review_date"] >= prev_start) & (merged["review_date"] < curr_start)]

    curr_cnt = curr.groupby("ingredient").size().rename("curr_reviews")
    prev_cnt = prev.groupby("ingredient").size().rename("prev_reviews")

    df = pd.concat([curr_cnt, prev_cnt], axis=1).fillna(0)
    df["delta"] = df["curr_reviews"] - df["prev_reviews"]
    df["growth_rate"] = np.where(df["prev_reviews"] == 0, np.inf, df["delta"] / df["prev_reviews"])

    return (
        df[df["curr_reviews"] >= 10]
        .sort_values("growth_rate", ascending=False)
        .head(top_n)
        .reset_index()
    )


def rising_features_by_reviews(
    reviews: pd.DataFrame,
    features: pd.DataFrame,
    feature_col: str,
    days=30,
    top_n=15
):
    """
    feature(제형/피부타입 등)별 리뷰 급상승 계산
    """
    if reviews is None or reviews.empty or features is None or features.empty:
        return pd.DataFrame()

    if "review_date" not in reviews.columns or feature_col not in features.columns:
        return pd.DataFrame()

    today = reviews["review_date"].max()
    if pd.isna(today):
        return pd.DataFrame()

    curr_start = today - pd.Timedelta(days=days)
    prev_start = curr_start - pd.Timedelta(days=days)

    # ✅ DataFrame 레벨에서 split → explode (duplicate index 문제 방지)
    feat = features[["product_id", feature_col]].dropna().copy()
    feat["product_id"] = feat["product_id"].astype(str)

    feat[feature_col] = (
        feat[feature_col]
        .astype(str)
        .str.lower()
        .str.replace(r"[\[\]\(\)]", " ", regex=True)
        .str.split(r"[,/;|\n]+", regex=True)
    )
    feat = feat.explode(feature_col)
    feat["token"] = feat[feature_col].astype(str).str.strip()
    feat = feat[(feat["token"].notna()) & (feat["token"] != "") & (feat["token"] != "nan")]

    rv = reviews[["product_id", "review_date"]].dropna().copy()
    rv["product_id"] = rv["product_id"].astype(str)

    merged = rv.merge(feat[["product_id", "token"]], on="product_id", how="inner")

    curr = merged[merged["review_date"] >= curr_start]
    prev = merged[(merged["review_date"] >= prev_start) & (merged["review_date"] < curr_start)]

    curr_cnt = curr.groupby("token").size().rename("curr_reviews")
    prev_cnt = prev.groupby("token").size().rename("prev_reviews")

    df = pd.concat([curr_cnt, prev_cnt], axis=1).fillna(0)
    df["delta"] = df["curr_reviews"] - df["prev_reviews"]
    df["growth_rate"] = np.where(
        df["prev_reviews"] == 0,
        np.inf,
        df["delta"] / df["prev_reviews"]
    )

    return (
        df[df["curr_reviews"] >= 10]
        .sort_values("growth_rate", ascending=False)
        .head(top_n)
        .reset_index()
        .rename(columns={"token": "feature", "index": "feature"})
    )

def plot_line_multi(df, x, ys: list[str], title=""):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return
    if px is None:
        st.line_chart(df.set_index(x)[ys])
        return

    d = df.copy()
    d[x] = pd.to_datetime(d[x], errors="coerce")

    fig = go.Figure()
    _apply_amore_layout(fig, title=title, show_legend=True, legend_right=True)

    groups = [str(c) for c in ys]
    cmap = _amore_color_map(groups)

    for col in ys:
        sub = d[[x, col]].dropna().sort_values(x)
        _add_line_trace(fig, x=sub[x], y=sub[col], name=str(col), color=cmap[str(col)], fill_alpha=0.08, show_markers=False, width=3)

    st.plotly_chart(fig, width='stretch')


def plot_line(df, x, y, color=None, title=""):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return
    if px is None:
        st.line_chart(df.set_index(x)[y])
        return

    d = df.copy()
    if x in d.columns:
        d[x] = pd.to_datetime(d[x], errors="coerce")

    fig = go.Figure()
    has_group = bool(color and color in d.columns)
    _apply_amore_layout(fig, title=title, show_legend=has_group, legend_right=True)

    if has_group:
        groups = list(d[color].dropna().astype(str).unique())
        cmap = _amore_color_map(groups)
        for g in groups:
            sub = d[d[color].astype(str) == g].sort_values(x)
            _add_line_trace(fig, x=sub[x], y=sub[y], name=str(g), color=cmap[g], fill_alpha=0.10, show_markers=False, width=3)
    else:
        c = AMORE_COLORS["orange"]
        _add_line_trace(fig, x=d[x], y=d[y], name=y, color=c, fill_alpha=0.14, show_markers=False, width=3)

    st.plotly_chart(fig, width='stretch')


def plot_bar(df, x, y, title=""):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return
    if px is None:
        st.bar_chart(df.set_index(x)[y])
        return
    fig = px.bar(df, x=x, y=y, title=title, color_discrete_sequence=AMORE_COLOR_SEQ)
    st.plotly_chart(fig, width='stretch')

def _fit_height(
    df: pd.DataFrame,
    row_h: int = 44,
    header_h: int = 44,
    pad: int = 8,
):
    if df is None or df.empty:
        return 0
    return header_h + row_h * len(df) + pad


def forecast_series(y: pd.Series, periods: int = 6) -> pd.DataFrame:
    y = y.dropna()
    if y.empty:
        return pd.DataFrame()
    y = y.asfreq("MS").fillna(0)
    idx_last = y.index.max()
    future_idx = pd.date_range(idx_last + pd.offsets.MonthBegin(1), periods=periods, freq="MS")
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(y, trend="add", seasonal=None, initialization_method="estimated")
        fit = model.fit(optimized=True)
        fc = fit.forecast(periods)
        fc.index = future_idx
        return pd.DataFrame({
            "month": list(y.index) + list(future_idx),
            "value": list(y.values) + list(fc.values),
            "type": ["actual"] * len(y) + ["forecast"] * periods
        })
    except Exception:
        window = min(3, len(y))
        avg = float(y.tail(window).mean()) if window > 0 else 0.0
        return pd.DataFrame({
            "month": list(y.index) + list(future_idx),
            "value": list(y.values) + [avg] * periods,
            "type": ["actual"] * len(y) + ["forecast"] * periods
        })

def render_table_html(
    df: pd.DataFrame,
    *,
    scroll_y: bool = True,
    max_height: int = 520,
    tip_cols: list[str] | None = None,   # ✅ 추가: 툴팁 컬럼 지정
):
    if df is None or df.empty:
        st.info("표시할 데이터가 없어요.")
        return

    df_html = df.copy()

    # ✅ 평점 2자리 고정
    if "평점" in df_html.columns:
        df_html["평점"] = pd.to_numeric(df_html["평점"], errors="coerce").round(2)

    # ✅ 툴팁 적용할 컬럼들 결정
    if tip_cols is None:
        # 기존 동작 유지(제품명 우선, 아니면 2번째 컬럼)
        tip_col = "제품명" if "제품명" in df_html.columns else (df_html.columns[1] if len(df_html.columns) > 1 else None)
        tip_cols = [tip_col] if tip_col else []
    else:
        tip_cols = [c for c in tip_cols if c in df_html.columns]

    def _wrap_tip(x):
        s = "" if pd.isna(x) else str(x)
        safe_attr = _html.escape(s, quote=True)
        safe_text = _html.escape(s, quote=False)
        return f'<span class="am-tip" data-tip="{safe_attr}"><span class="am-ellipsis">{safe_text}</span></span>'

    for c in tip_cols:
        df_html[c] = df_html[c].apply(_wrap_tip)

    table_html = df_html.to_html(index=False, escape=False)

    # ✅ colgroup 자동 생성(기존 유지)
    ncol = len(df_html.columns)
    if ncol == 6:
        colgroup = """
        <colgroup>
          <col class="col-rank">
          <col class="col-name">
          <col class="col-brand">
          <col class="col-cat">
          <col class="col-rev">
          <col class="col-rate">
        </colgroup>
        """
    elif ncol == 3:
        colgroup = """
        <colgroup>
          <col class="col-rank3">
          <col class="col-key">
          <col class="col-vol">
        </colgroup>
        """
    else:
        colgroup = "<colgroup>" + "".join(["<col>" for _ in range(ncol)]) + "</colgroup>"

    table_html = re.sub(r"(<table[^>]*>)", r"\1" + colgroup, table_html, count=1)

    card_cls = "am-table-card scroll-y" if scroll_y else "am-table-card"

    if scroll_y:
        est_h = 44 * (len(df_html) + 1) + 12
        if est_h < max_height:
            style_h = "height:auto;"
            card_cls = "am-table-card"
        else:
            style_h = f"height:{int(max_height)}px;"
    else:
        style_h = ""

    st.markdown(
        f"""
        <div class="am-table-wrap">
            <div class="{card_cls}" style="{style_h}">
                <div class="am-table-inner">
                {table_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def top10_products_table(
    reviews_df: pd.DataFrame,
    products_df: pd.DataFrame,
    top_n: int = 10,
    *,
    join_key: str = "product_id",
) -> pd.DataFrame:
    """
    기간/카테고리 필터가 이미 적용된 reviews_df(r), products_df(p)를 받아서
    리뷰 수 기준 Top N 제품 테이블 생성.

    반환 컬럼(기본):
    순위, 제품명, 브랜드, 카테고리, 리뷰수, 평점
    """
    if reviews_df is None or reviews_df.empty:
        return pd.DataFrame()
    if products_df is None or products_df.empty:
        return pd.DataFrame()
    if join_key not in reviews_df.columns or join_key not in products_df.columns:
        return pd.DataFrame()

    r = reviews_df.copy()
    p = products_df.copy()

    r[join_key] = r[join_key].astype(str)
    p[join_key] = p[join_key].astype(str)

    # 리뷰수 집계
    cnt = r.groupby(join_key).size().rename("리뷰수")

    # 평점(있으면 평균)
    if "rating" in r.columns:
        rating = pd.to_numeric(r["rating"], errors="coerce")
        avg = r.assign(_rating=rating).groupby(join_key)["_rating"].mean().rename("평점")
    else:
        avg = pd.Series(dtype=float, name="평점")

    base = pd.concat([cnt, avg], axis=1).reset_index()

    # products에서 표시용 컬럼 후보 찾기
    name_col = next((c for c in ["제품명", "product_name", "name", "title", "product_title"] if c in p.columns), None)
    brand_col = next((c for c in ["브랜드", "brand_final", "brand"] if c in p.columns), None)
    cat_col = next((c for c in ["카테고리", "category_1", "category"] if c in p.columns), None)

    meta_cols = [join_key]
    if name_col: meta_cols.append(name_col)
    if brand_col and brand_col not in meta_cols: meta_cols.append(brand_col)
    if cat_col and cat_col not in meta_cols: meta_cols.append(cat_col)

    meta = p[meta_cols].drop_duplicates(join_key)

    out = base.merge(meta, on=join_key, how="left")

    # 컬럼 표준화(네 st.dataframe column_config 키와 맞추기)
    if name_col and name_col != "제품명":
        out = out.rename(columns={name_col: "제품명"})
    if brand_col and brand_col != "브랜드":
        out = out.rename(columns={brand_col: "브랜드"})
    if cat_col and cat_col != "카테고리":
        out = out.rename(columns={cat_col: "카테고리"})

    # 제품명 공백 정리
    if "제품명" in out.columns:
        out["제품명"] = (
            out["제품명"]
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        # ✅ 제품명 없는 행 제거 (None/nan/"none"/"nan"/빈 문자열)
        bad = {"", "none", "nan", "null", "n/a", "na"}
        out = out[~out["제품명"].str.lower().isin(bad)].copy()


    # 정렬/순위
    out = out.sort_values("리뷰수", ascending=False).head(top_n).reset_index(drop=True)
    out.insert(0, "순위", range(1, len(out) + 1))

    # 평점 포맷용 숫자 유지
    if "평점" in out.columns:
        out["평점"] = pd.to_numeric(out["평점"], errors="coerce").round(2)


    # 표시 컬럼 구성(없으면 자동 제외)
    cols = ["순위", "제품명", "브랜드", "카테고리", "리뷰수", "평점"]
    cols = [c for c in cols if c in out.columns]
    return out[cols]

def month_counts_from_tokens(df: pd.DataFrame, date_col: str, token_col: str, top_n=30) -> pd.DataFrame:
    """token_col을 explode해서 월별 언급량 집계"""
    if df is None or df.empty or date_col not in df.columns or token_col not in df.columns:
        return pd.DataFrame()
    tmp = df.dropna(subset=[date_col]).copy()
    tmp["month"] = tmp[date_col].dt.to_period("M").dt.to_timestamp()
    tokens = explode_tokens(tmp[token_col])
    if tokens.empty:
        return pd.DataFrame()
    tmp2 = tmp.loc[tokens.index].copy()
    tmp2["token"] = tokens.values
    g = tmp2.groupby(["month", "token"]).size().reset_index(name="cnt")
    # 너무 많으면 상위 토큰만
    top = g.groupby("token")["cnt"].sum().sort_values(ascending=False).head(top_n).index
    g = g[g["token"].isin(top)].copy()
    return g

def top_risers(monthly_df: pd.DataFrame, n=10) -> pd.DataFrame:
    """최근월 vs 전월 MoM 증가율 기준 급상승 토큰"""
    if monthly_df is None or monthly_df.empty:
        return pd.DataFrame()
    df = monthly_df.copy()
    df["month"] = pd.to_datetime(df["month"])
    last_m = df["month"].max()
    prev_m = (last_m - pd.offsets.MonthBegin(1))
    last = df[df["month"] == last_m].rename(columns={"cnt": "cnt_last"})
    prev = df[df["month"] == prev_m].rename(columns={"cnt": "cnt_prev"})
    merged = last.merge(prev[["token", "cnt_prev"]], on="token", how="left")
    merged["cnt_prev"] = merged["cnt_prev"].fillna(0)
    merged["mom_growth"] = np.where(
        merged["cnt_prev"] == 0,
        np.where(merged["cnt_last"] > 0, np.inf, 0),
        (merged["cnt_last"] - merged["cnt_prev"]) / merged["cnt_prev"],
    )
    merged = merged.sort_values(["mom_growth", "cnt_last"], ascending=False)
    return merged[["token", "cnt_last", "cnt_prev", "mom_growth"]].head(n)


# =========================================================
# Session state
# =========================================================
if "page" not in st.session_state:
    st.session_state.page = "글로벌 트렌드"
if "compare_mode" not in st.session_state:
    st.session_state.compare_mode = False
if "platform" not in st.session_state:
    st.session_state.platform = "전체"
# ---- Alerts state ----
if "alerts_df" not in st.session_state:
    st.session_state.alerts_df = pd.DataFrame()
if "alerts_unread" not in st.session_state:
    st.session_state.alerts_unread = set()
if "selected_alert_id" not in st.session_state:
    st.session_state.selected_alert_id = None
if "alerts_last_sig" not in st.session_state:
    st.session_state.alerts_last_sig = None
if "last_page" not in st.session_state:
    st.session_state.last_page = None

if "high_modal_pending" not in st.session_state:
    st.session_state.high_modal_pending = False
# ---- Filters state (for safe access before filterbars run) ----
# ---- Filters state (for safe access before filterbars run) ----
if "category_1" not in st.session_state:
    st.session_state.category_1 = "전체"
# ✅ None 금지: 기본값을 날짜로 세팅
if "start_date" not in st.session_state or st.session_state.start_date is None:
    st.session_state.start_date = date.today() - timedelta(days=90)
if "end_date" not in st.session_state or st.session_state.end_date is None:
    st.session_state.end_date = date.today()
if "period" not in st.session_state:
    st.session_state.period = "최근 90일"
# ✅ (추가) 국가별 알림 캐시/시그니처/언리드
if "alerts_by_scope" not in st.session_state:
    st.session_state.alerts_by_scope = {}          # {scope_key: DataFrame}
if "alerts_sig_by_scope" not in st.session_state:
    st.session_state.alerts_sig_by_scope = {}      # {scope_key: str}
if "alerts_unread_by_scope" not in st.session_state:
    st.session_state.alerts_unread_by_scope = {}   # {scope_key: set(alert_id)}
if "selected_country_alert_scope" not in st.session_state:
    st.session_state.selected_country_alert_scope = "전체"
if "show_high_modal" not in st.session_state:
    st.session_state.show_high_modal = False




# =========================================================
# Data loader
# =========================================================
def load_once(root_dir: str):
    if "data_root_dir" not in st.session_state:
        st.session_state.data_root_dir = None

    need_reload = (
        ("data" not in st.session_state)
        or (st.session_state.data_root_dir != root_dir)
    )

    if need_reload:
        with st.spinner("데이터 로딩 중..."):
            st.session_state.data = load_dataset(root_dir)
            st.session_state.data_root_dir = root_dir


# ✅ UI 제거: root_dir 고정
root_dir = str(cache_root)
load_once(root_dir)


data = st.session_state.get("data", {})
reviews = data.get("reviews", pd.DataFrame())
ingredients = data.get("ingredients", pd.DataFrame())
products = data.get("products", pd.DataFrame())
features = data.get("features", pd.DataFrame())
yt_comments = data.get("yt_comments", pd.DataFrame())
yt_videos = data.get("yt_videos", pd.DataFrame())



# =========================================================
# Options from REAL data
# =========================================================
countries = sorted(set(
    [norm_country(x) for x in (
        uniq(reviews, "country") + uniq(products, "country") + uniq(ingredients, "country")
        + uniq(features, "country") + uniq(yt_comments, "country") + uniq(yt_videos, "country")
    ) if norm_country(x)]
))

# country column 없을 때 예외 유지
if not countries:
    countries = ["(no country column)"]
else:
    # ✅ “전체”를 항상 맨 앞에 추가 (가상 옵션)
    if "전체" not in countries:
        countries = ["전체"] + countries

# ✅ UI 표기용 라벨 (내부 값은 그대로: 'global', 'france' 등)
COUNTRY_LABEL = {
    "전체": "전체(전국가 + 전플랫폼)",
    "global": "글로벌(올리브영 global only)",
}
def country_label(x: str) -> str:
    return COUNTRY_LABEL.get(x, x)


platforms = sorted(set(
    uniq(reviews, "platform") + uniq(products, "platform")
    + uniq(ingredients, "platform") + uniq(features, "platform")
))
cat1s = uniq(products, "category_1")
categories = ["전체"] + (cat1s if cat1s else [])

if not countries:
    countries = ["(no country column)"]
if not platforms:
    platforms = ["(no platform column)"]
if not categories:
    categories = ["전체"]

today = date.today()
period_options = ["최근 30일", "최근 90일", "최근 180일", "사용자 지정"]
default_period = "최근 90일"

def _period_len_days() -> int:
    """현재 선택된 기간 길이(일)"""
    return max(1, (end_date - start_date).days + 1)

def refresh_alerts_for_scope(scope_country: str | None):
    """
    scope_country:
      - None  => 전체(전국가+전플랫폼)
      - "france" / "usa" ... => 해당 국가만(전플랫폼 합산)
      - "global" => 올리브영 global only (현재 코드 기준: country=="global"로 필터)
    """
    # scope_key는 캐시 키로 씀
    scope_key = "전체" if (scope_country is None or scope_country == "전체") else norm_country(scope_country)

    # 국가 스코프 번들 (알림은 전플랫폼 합산 + 날짜필터 OFF 권장)
    bundle = get_filtered_bundle(country=scope_country, ignore_platform=True, use_date_filter=False)
    r = bundle.get("reviews", pd.DataFrame())

    if r is None or r.empty or "review_date" not in r.columns:
        st.session_state.alerts_by_scope[scope_key] = pd.DataFrame()
        st.session_state.alerts_sig_by_scope[scope_key] = None
        st.session_state.alerts_unread_by_scope[scope_key] = set()
        return

    last_dt = pd.to_datetime(r["review_date"], errors="coerce").max()
    sig = str(last_dt)

    # 이미 최신이면 재계산 스킵
    if st.session_state.alerts_sig_by_scope.get(scope_key) == sig and isinstance(
        st.session_state.alerts_by_scope.get(scope_key), pd.DataFrame
    ):
        return

    # scope 라벨
    scope_label = "GLOBAL (all countries, all platforms)" if scope_country is None or scope_country == "전체" else f"{scope_key} (all platforms)"

    alerts = build_alerts_from_bundle(bundle, scope=scope_label)

    st.session_state.alerts_by_scope[scope_key] = alerts

    # unread도 scope별로 관리: 새로 생긴 alert_id는 unread로
    prev_unread = st.session_state.alerts_unread_by_scope.get(scope_key, set())
    new_ids = set(alerts["alert_id"].tolist()) if alerts is not None and not alerts.empty else set()
    st.session_state.alerts_unread_by_scope[scope_key] = (prev_unread | new_ids) & new_ids

    st.session_state.alerts_sig_by_scope[scope_key] = sig


def top10_tokens_table_by_reviews(
    reviews_df: pd.DataFrame,
    token_df: pd.DataFrame,
    token_col: str,
    top_n: int = 10,
    *,
    start_d=None,
    end_d=None,
) -> pd.DataFrame:
    if (reviews_df is None or reviews_df.empty or token_df is None or token_df.empty):
        return pd.DataFrame()
    if "product_id" not in reviews_df.columns or "review_date" not in reviews_df.columns:
        return pd.DataFrame()
    if "product_id" not in token_df.columns or token_col not in token_df.columns:
        return pd.DataFrame()

    rv = reviews_df[["product_id", "review_date"]].copy()
    rv["review_date"] = pd.to_datetime(rv["review_date"], errors="coerce")
    rv = rv.dropna(subset=["review_date"])
    rv["product_id"] = rv["product_id"].astype(str)

    # ✅ 기간 fallback (인자 우선 → session_state → 기본 90일)
    if start_d is None:
        start_d = st.session_state.get("start_date", date.today() - timedelta(days=90))
    if end_d is None:
        end_d = st.session_state.get("end_date", date.today())

    s = pd.to_datetime(start_d)
    e = pd.to_datetime(end_d) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    rv_cur = rv[(rv["review_date"] >= s) & (rv["review_date"] <= e)]

    td = token_df[["product_id", token_col]].dropna().copy()
    td["product_id"] = td["product_id"].astype(str)

    td_tokens = explode_tokens(td[token_col])
    td = td.loc[td_tokens.index, ["product_id"]].copy()
    td["token"] = td_tokens.values

    cur = rv_cur.merge(td[["product_id", "token"]], on="product_id", how="inner")
    cur_cnt = cur.groupby("token").size().rename("mentions_cur")

    out = cur_cnt.sort_values(ascending=False).head(top_n).reset_index()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["mentions_cur"] = out["mentions_cur"].astype(int)

    return out[["rank", "token", "mentions_cur"]].rename(
        columns={"rank": "순위", "token": "키워드", "mentions_cur": "언급량(기간)"}
    )


# -------------------------------------------------
# Sidebar (Logo + Navigation)
# -------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
            <div class="sidebar-logo-img">
                <img src="data:image/jpg;base64,{LOGO_BASE64}" style="width:100%;height:100%;object-fit:cover;">
            </div>
            <div>
                <div class="sidebar-title">Amore Trend AI</div>
                <div class="sidebar-subtitle">Global Beauty Insight</div>
            </div>
        </div>
        <div class="sidebar-divider"></div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = ("글로벌 트렌드", "국가별 트렌드", "자사 대응 현황", "알림 센터", "챗봇")
    page = st.radio(
        "Navigation",
        nav_items,
        index=nav_items.index(st.session_state.page) if st.session_state.page in nav_items else 0,
        label_visibility="collapsed",
    )
    st.session_state.page = page


    st.markdown('<div class="sidebar-footer">© Amorepacific · Prototype</div>', unsafe_allow_html=True)

def render_filterbar_global_oy():
    global period, category_1, start_date, end_date

    st.markdown('<div class="filterbar">', unsafe_allow_html=True)
    c3, c4 = st.columns([1.6, 1.6])

    with c3:
        st.markdown('<div class="small-label">기간</div>', unsafe_allow_html=True)
        period = st.selectbox("기간", period_options, index=period_options.index(default_period), label_visibility="collapsed")

    with c4:
        st.markdown('<div class="small-label">카테고리</div>', unsafe_allow_html=True)
        category_1 = st.selectbox("카테고리", categories, index=0, label_visibility="collapsed")

    st.markdown("</div>", unsafe_allow_html=True)

    today_local = date.today()
    if period == "사용자 지정":
        d1, d2 = st.columns([1, 1])
        with d1:
            start_date = st.date_input("시작일", value=today_local - timedelta(days=90))
        with d2:
            end_date = st.date_input("종료일", value=today_local)
    else:
        days = {"최근 30일": 30, "최근 90일": 90, "최근 180일": 180}.get(period, 90)
        start_date = today_local - timedelta(days=days)
        end_date = today_local
    # ✅ persist to session_state
    st.session_state.category_1 = category_1
    st.session_state.start_date = start_date
    st.session_state.end_date = end_date
    st.session_state.period = period



def render_filterbar_global():
    global country_a, period, category_1, start_date, end_date
    # platform 은 글로벌 필터바에서 더 이상 안 씀

    st.markdown('<div class="filterbar">', unsafe_allow_html=True)

    c1, c3, c4 = st.columns([1.6, 1.6, 1.6])

    with c1:
        st.markdown('<div class="small-label">국가</div>', unsafe_allow_html=True)
        country_a = st.selectbox(
            "국가 A",
            countries,
            index=0,
            label_visibility="collapsed",
            format_func=country_label,
        )

    with c3:
        st.markdown('<div class="small-label">기간</div>', unsafe_allow_html=True)
        period = st.selectbox("기간", period_options, index=period_options.index(default_period), label_visibility="collapsed")

    with c4:
        st.markdown('<div class="small-label">카테고리</div>', unsafe_allow_html=True)
        category_1 = st.selectbox("카테고리", categories, index=0, label_visibility="collapsed")

    st.markdown("</div>", unsafe_allow_html=True)

    today_local = date.today()
    if period == "사용자 지정":
        d1, d2 = st.columns([1, 1])
        with d1:
            start_date = st.date_input("시작일", value=today_local - timedelta(days=90))
        with d2:
            end_date = st.date_input("종료일", value=today_local)
    else:
        days = {"최근 30일": 30, "최근 90일": 90, "최근 180일": 180}.get(period, 90)
        start_date = today_local - timedelta(days=days)
        end_date = today_local
    # ✅ persist to session_state
    st.session_state.category_1 = category_1
    st.session_state.start_date = start_date
    st.session_state.end_date = end_date
    st.session_state.period = period



def render_filterbar_country_compare():
    global country_a, country_b, period, category_1, start_date, end_date

    st.markdown('<div class="filterbar">', unsafe_allow_html=True)

    c0, c1, c2, c3, c4, c5 = st.columns([1.1, 1.4, 1.4, 1.6, 1.6, 1.3])

    with c0:
        st.markdown('<div class="small-label">비교 모드</div>', unsafe_allow_html=True)
        st.session_state.compare_mode = st.toggle(" ", value=st.session_state.compare_mode, label_visibility="collapsed")

    with c1:
        st.markdown('<div class="small-label">국가 A</div>', unsafe_allow_html=True)
        country_a = st.selectbox("국가 A", countries, index=0, label_visibility="collapsed")

    with c2:
        st.markdown('<div class="small-label">국가 B</div>', unsafe_allow_html=True)
        if st.session_state.compare_mode:
            opts_b = [c for c in countries if c != country_a] or countries
            country_b = st.selectbox("국가 B", opts_b, index=0, label_visibility="collapsed")
        else:
            st.selectbox("국가 B", ["비교 모드를 켜세요"], index=0, disabled=True, label_visibility="collapsed")
            country_b = None

    with c3:
        st.markdown('<div class="small-label">기간</div>', unsafe_allow_html=True)
        period = st.selectbox("기간", period_options, index=period_options.index(default_period), label_visibility="collapsed")

    with c4:
        st.markdown('<div class="small-label">카테고리</div>', unsafe_allow_html=True)
        category_1 = st.selectbox("카테고리", categories, index=0, label_visibility="collapsed")

    with c5:
        st.markdown('<div class="small-label">플랫폼</div>', unsafe_allow_html=True)
        st.session_state.platform = st.selectbox(
            "플랫폼", ["전체"] + platforms, index=0, label_visibility="collapsed"
        )

    st.markdown("</div>", unsafe_allow_html=True)

    today_local = date.today()
    if period == "사용자 지정":
        d1, d2 = st.columns([1, 1])
        with d1:
            start_date = st.date_input("시작일", value=today_local - timedelta(days=90))
        with d2:
            end_date = st.date_input("종료일", value=today_local)
    else:
        days = {"최근 30일": 30, "최근 90일": 90, "최근 180일": 180}.get(period, 90)
        start_date = today_local - timedelta(days=days)
        end_date = today_local
    st.session_state.category_1 = category_1
    st.session_state.start_date = start_date
    st.session_state.end_date = end_date
    st.session_state.period = period


# =========================================================
# Filtering helpers
# =========================================================
def apply_common_filters(
    df: pd.DataFrame,
    *,
    country: str | None,
    platform_value: str | None,
    category1_value: str | None,
    date_col: str | None,
    start_d=None,
    end_d=None,
    has_platform=True,
    has_country=True,
    has_category=True,
) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()

    # ✅ country가 "전체"면: country 필터를 아예 적용하지 않음
    if has_country and country and country != "전체" and "country" in out.columns and "(no country column)" not in countries:
        c = norm_country(country)
        out = out[out["country"].map(norm_country) == c]



    if has_platform and platform_value and platform_value != "전체" and "platform" in out.columns:
        out = out[out["platform"].astype(str) == str(platform_value)]

    if has_category and category1_value and category1_value != "전체" and "category_1" in out.columns:
        out = out[out["category_1"].astype(str) == str(category1_value)]

    if date_col and date_col in out.columns and start_d is not None and end_d is not None:
        s = pd.to_datetime(start_d)
        e = pd.to_datetime(end_d) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        out = out[(out[date_col] >= s) & (out[date_col] <= e)]

    return out

def attach_category_to_reviews(rev: pd.DataFrame, prod: pd.DataFrame) -> pd.DataFrame:
    if rev is None or rev.empty:
        return rev
    if "category_1" in rev.columns:
        return rev
    if prod is None or prod.empty:
        return rev
    if "product_id" not in rev.columns or "product_id" not in prod.columns:
        return rev
    if "category_1" not in prod.columns:
        return rev

    m = prod[["product_id", "category_1"]].dropna().copy()
    m["product_id"] = m["product_id"].astype(str)
    m = m.drop_duplicates("product_id")

    out = rev.copy()
    out["product_id"] = out["product_id"].astype(str)
    out = out.merge(m, on="product_id", how="left")
    return out

def get_filtered_bundle(country: str | None, *, ignore_platform: bool = False, use_date_filter: bool = True):
    platform_value = st.session_state.get("platform", "전체")
    category1_value = st.session_state.get("category_1", "전체")

    # date filter는 페이지에서 필터바를 먼저 실행한 경우에만 적용
    start_d = st.session_state.get("start_date", None) if use_date_filter else None
    end_d = st.session_state.get("end_date", None) if use_date_filter else None

    rev2 = attach_category_to_reviews(reviews, products)

    r = apply_common_filters(
        rev2,
        country=country,
        platform_value=(None if ignore_platform else platform_value),
        category1_value=category1_value,
        date_col="review_date",
        start_d=start_d,
        end_d=end_d,
        has_platform=(not ignore_platform), has_country=True, has_category=True
    )

    p = apply_common_filters(
        products,
        country=country,
        platform_value=(None if ignore_platform else platform_value),
        category1_value=category1_value,
        date_col=None,
        start_d=None, end_d=None,
        has_platform=(not ignore_platform), has_country=True, has_category=True
    )

    ing = apply_common_filters(
        ingredients,
        country=country,
        platform_value=(None if ignore_platform else platform_value),
        category1_value=category1_value,
        date_col=None,
        start_d=None, end_d=None,
        has_platform=(not ignore_platform), has_country=True, has_category=True
    )

    feat = apply_common_filters(
        features,
        country=country,
        platform_value=(None if ignore_platform else platform_value),
        category1_value=category1_value,
        date_col=None,
        start_d=None, end_d=None,
        has_platform=(not ignore_platform), has_country=True, has_category=True
    )

    yc = apply_common_filters(
        yt_comments,
        country=country,
        platform_value=None,
        category1_value=None,
        date_col="published_at",
        start_d=start_d, end_d=end_d,
        has_platform=False, has_country=True, has_category=False
    )

    yv = apply_common_filters(
        yt_videos,
        country=country,
        platform_value=None,
        category1_value=None,
        date_col="uploaded_date",
        start_d=start_d, end_d=end_d,
        has_platform=False, has_country=True, has_category=False
    )

    return dict(reviews=r, products=p, ingredients=ing, features=feat, yt_comments=yc, yt_videos=yv)

def _make_alert_id(prefix: str, token: str, scope: str, created_at) -> str:
    created = str(pd.to_datetime(created_at).date()) if created_at is not None else "na"
    base = f"{prefix}|{token}|{scope}|{created}"
    return base[:220]

def build_alerts_from_bundle(bundle: dict, scope: str) -> pd.DataFrame:
    """
    bundle(reviews/products/ingredients/features...)로부터
    성분/효능/제형 알림을 통합 생성해서 DataFrame 반환
    """
    r = bundle.get("reviews", pd.DataFrame())
    ing = bundle.get("ingredients", pd.DataFrame())
    feat = bundle.get("features", pd.DataFrame())

    if r is None or r.empty or "review_date" not in r.columns:
        return pd.DataFrame()

    last_dt = pd.to_datetime(r["review_date"], errors="coerce").max()
    created_at = last_dt if not pd.isna(last_dt) else pd.Timestamp.today()

    rows = []

    # ----------------------------
    # A) 신규 토큰 (전월 0 -> 이번달 등장)
    # ----------------------------
    new_ing = detect_new_tokens_with_product_threshold(
        reviews=r, token_df=ing, token_col="key_ingredients",
        min_curr_reviews=10, min_curr_products=5, top_n=8
    )
    if new_ing is not None and not new_ing.empty:
        for _, row in new_ing.iterrows():
            token = row.get("token", "")
            aid = _make_alert_id("NEW_ING", token, scope, created_at)
            rows.append({
                "alert_id": aid,
                "severity": "HIGH",
                "domain": "Ingredient",
                "title": f"신규 성분 등장: {token}",
                "scope": scope,
                "created_at": created_at,
                "evidence": f"이번달 리뷰 {int(row.get('curr_reviews',0))} · 제품 {int(row.get('curr_products',0))}",
                "details": "전월 언급 0 → 이번달 등장"
            })

    new_ben = detect_new_tokens_with_product_threshold(
        reviews=r, token_df=ing, token_col="key_benefits",
        min_curr_reviews=10, min_curr_products=5, top_n=8
    )
    if new_ben is not None and not new_ben.empty:
        for _, row in new_ben.iterrows():
            token = row.get("token", "")
            aid = _make_alert_id("NEW_BEN", token, scope, created_at)
            rows.append({
                "alert_id": aid,
                "severity": "HIGH",
                "domain": "Benefit",
                "title": f"신규 효능 키워드 등장: {token}",
                "scope": scope,
                "created_at": created_at,
                "evidence": f"이번달 리뷰 {int(row.get('curr_reviews',0))} · 제품 {int(row.get('curr_products',0))}",
                "details": "전월 언급 0 → 이번달 등장"
            })


    new_form = detect_new_tokens_with_product_threshold(
        reviews=r, token_df=feat, token_col="formulation",
        min_curr_reviews=10, min_curr_products=5, top_n=8
    )
    if new_form is not None and not new_form.empty:
        for _, row in new_form.iterrows():
            token = row.get("token", "")
            aid = _make_alert_id("NEW_FORM", token, scope, created_at)
            rows.append({
                "alert_id": aid,
                "severity": "MED",
                "domain": "Formulation",
                "title": f"신규 제형 키워드 등장: {token}",
                "scope": scope,
                "created_at": created_at,
                "evidence": f"이번달 리뷰 {int(row.get('curr_reviews',0))} · 제품 {int(row.get('curr_products',0))}",
                "details": "전월 언급 0 → 이번달 등장"
            })


    rise_ing = rising_ingredients_by_reviews(r, ing, days=30, top_n=8)
    if rise_ing is not None and not rise_ing.empty:
        for _, row in rise_ing.iterrows():
            token = row.get("ingredient", "")
            delta = int(row.get("delta", 0))
            aid = _make_alert_id("RISE_ING", token, scope, created_at)
            rows.append({
                "alert_id": aid,
                "severity": "HIGH" if delta >= 30 else "MED",
                "domain": "Ingredient",
                "title": f"성분 급상승: {token}",
                "scope": scope,
                "created_at": created_at,
                "evidence": f"리뷰 {int(row.get('prev_reviews',0))} → {int(row.get('curr_reviews',0))} (Δ {delta})",
                "details": "최근 30일 대비 직전 30일 증가"
            })


    rise_ben = rising_features_by_reviews(r, ing, feature_col="key_benefits", days=30, top_n=8)
    if rise_ben is not None and not rise_ben.empty:
        for _, row in rise_ben.iterrows():
            token = row.get("feature", "")
            delta = int(row.get("delta", 0))
            aid = _make_alert_id("RISE_BEN", token, scope, created_at)
            rows.append({
                "alert_id": aid,
                "severity": "HIGH" if delta >= 30 else "MED",
                "domain": "Benefit",
                "title": f"효능 키워드 급상승: {token}",
                "scope": scope,
                "created_at": created_at,
                "evidence": f"리뷰 {int(row.get('prev_reviews',0))} → {int(row.get('curr_reviews',0))} (Δ {delta})",
                "details": "최근 30일 대비 직전 30일 증가"
            })


    rise_form = rising_features_by_reviews(r, feat, feature_col="formulation", days=30, top_n=8)
    if rise_form is not None and not rise_form.empty:
        for _, row in rise_form.iterrows():
            token = row.get("feature", "")
            delta = int(row.get("delta", 0))
            aid = _make_alert_id("RISE_FORM", token, scope, created_at)
            rows.append({
                "alert_id": aid,
                "severity": "MED",
                "domain": "Formulation",
                "title": f"제형 급상승: {token}",
                "scope": scope,
                "created_at": created_at,
                "evidence": f"리뷰 {int(row.get('prev_reviews',0))} → {int(row.get('curr_reviews',0))} (Δ {delta})",
                "details": "최근 30일 대비 직전 30일 증가"
            })


    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out["created_at"] = pd.to_datetime(out["created_at"], errors="coerce")
    sev_order = {"HIGH": 0, "MED": 1, "LOW": 2}
    out["_sev"] = out["severity"].map(sev_order).fillna(9).astype(int)
    out = out.sort_values(["_sev", "created_at"], ascending=[True, False]).drop(columns=["_sev"])
    return out

def refresh_alerts_global():
    """
    전역(전국가+전플랫폼) 기준으로 알림 생성/갱신.
    리뷰 데이터 last date가 바뀌었을 때만 재계산.
    """
    if reviews is None or reviews.empty or "review_date" not in reviews.columns:
        st.session_state.alerts_df = pd.DataFrame()
        st.session_state.alerts_unread = set()
        st.session_state.alerts_last_sig = None
        return

    last_dt = pd.to_datetime(reviews["review_date"], errors="coerce").max()
    sig = str(last_dt)

    if st.session_state.alerts_last_sig == sig and isinstance(st.session_state.alerts_df, pd.DataFrame):
        return

    global_bundle = get_filtered_bundle(country=None, ignore_platform=True, use_date_filter=False)
    alerts = build_alerts_from_bundle(global_bundle, scope="GLOBAL (all countries, all platforms)")

    st.session_state.alerts_df = alerts

    # unread 갱신: 새로 생긴 alert_id는 unread로
    prev_unread = st.session_state.alerts_unread if isinstance(st.session_state.alerts_unread, set) else set()
    new_ids = set(alerts["alert_id"].tolist()) if alerts is not None and not alerts.empty else set()
    st.session_state.alerts_unread = (prev_unread | new_ids) & new_ids

    st.session_state.alerts_last_sig = sig

# =========================================================
# Page: 글로벌 트렌드
# =========================================================
def render_global_trend():
    # 상단 국가 A를 글로벌 트렌드 필터로 사용
    scope_country = None if (country_a in [None, "전체"]) else country_a

    # ---- ALERT BAR (메인 상단) ----
    alerts_df = st.session_state.alerts_df if isinstance(st.session_state.alerts_df, pd.DataFrame) else pd.DataFrame()
    unread = st.session_state.alerts_unread if isinstance(st.session_state.alerts_unread, set) else set()
    unread_cnt = len(unread)

    if alerts_df is not None and not alerts_df.empty:
        with st.container():
            c1, c2 = st.columns([0.75, 0.25])
            with c1:
                st.markdown(f"### Alerts · NEW {unread_cnt}")

                preview = alerts_df.head(3).copy()
                render_alert_cards(preview, unread)   # ✅ 여기로 교체

            with c2:
                if st.button("알림 센터 열기", width='stretch'):
                    st.session_state.page = "알림 센터"
                    st.rerun()

        st.divider()

    title = "글로벌 트렌드 (All Countries)" if scope_country is None else f"🌍 글로벌 트렌드 ({scope_country})"
    st.subheader(title)

    global_bundle = get_filtered_bundle(country=None, ignore_platform=True)

    r = global_bundle["reviews"]
    p = global_bundle["products"]
    ing = global_bundle["ingredients"]
    feat = global_bundle["features"]

    k1, k2, k3 = st.columns(3)
    k1.metric("Reviews", f"{len(r):,}" if r is not None else "0")
    k2.metric("Avg Rating", "-" if r is None or r.empty or "rating" not in r.columns else f"{r['rating'].mean():.2f}")
    k3.metric("Unique Products", "0" if p is None or p.empty or "product_id" not in p.columns else f"{p['product_id'].nunique():,}")

    # =========================================================
    # ✅ Top10 (기간/카테고리 필터 반영) - Products / Ingredients / Formulation
    # ========================================
    left_top, right_top = st.columns([1.25, 1.0])

    with left_top:
        st.markdown("#### TOP10 제품")
        top_prod = top10_products_table(r, p, top_n=10)
        if top_prod.empty:
            st.info("Top10 제품을 만들 데이터가 없어요. (reviews/product_id/review_date 확인)")
        else:
            render_table_html(top_prod, scroll_y=True, max_height=440)


    with right_top:
        tab_ing, tab_ben, tab_form = st.tabs(["TOP10 성분", "TOP10 효과", "TOP10 제형"])

        with tab_ing:
            top_ing = top10_tokens_table_by_reviews(r, ing, token_col="key_ingredients", top_n=10)
            if top_ing.empty:
                st.info("TOP10 성분을 만들 수 없어요. (ingredients.key_ingredients 확인)")
            else:
                render_table_html(top_ing)

        with tab_ben:
            top_ben = top10_tokens_table_by_reviews(r, ing, token_col="key_benefits", top_n=10)
            if top_ben.empty:
                st.info("TOP10 효과를 만들 수 없어요. (ingredients.key_benefits 확인)")
            else:
                render_table_html(top_ben)

        with tab_form:
            top_form = top10_tokens_table_by_reviews(r, feat, token_col="formulation", top_n=10)
            if top_form.empty:
                st.info("TOP10 제형을 만들 수 없어요. (features.formulation 확인)")
            else:
                render_table_html(top_form)

    st.divider()

    # ✅ Forecast Top Risers (Benefits 왼쪽 / Ingredients 오른쪽)
    st.markdown("### Forecast - Top Risers")
    top_n_fc = 20
    n_risers = 10
    periods_fc = 6

    left_fc, right_fc = st.columns(2)

    def _plot_top_risers_forecast(token_df, token_col, title_prefix="", top_n_fc=20, n_risers=10, periods_fc=6):
        if r is None or r.empty or "review_date" not in r.columns:
            st.info("reviews 또는 review_date가 없어 예측을 할 수 없어요.")
            return
        if token_df is None or token_df.empty or token_col not in token_df.columns:
            st.info(f"{token_col} 컬럼이 없거나 데이터가 비어 있어요.")
            return

        monthly = token_timeseries_from_reviews(
            reviews=r,
            token_df=token_df,
            token_col=token_col,
            date_col="review_date",
            join_key="product_id",
            top_n=top_n_fc,
        )
        if monthly.empty:
            st.info("월별 토큰 집계를 만들 수 없어요.")
            return

        risers = top_risers(monthly, n=min(n_risers, top_n_fc))
        if risers.empty:
            st.info("급상승 토큰(Top risers)을 계산할 수 없어요.")
            return

        monthly_share = add_share(monthly)
        pick_tokens = risers["token"].tolist()
        focus = monthly_share[monthly_share["token"].isin(pick_tokens)].copy()

        fc_all = forecast_tokens(focus, value_col="share", periods=periods_fc)
        if fc_all.empty:
            st.info("예측 결과를 만들 수 없어요 (데이터 길이 부족 가능).")
            return

        tab_chart, tab_table = st.tabs(["그래프", "표"])

        with tab_chart:
            plot_line_top_risers(
                fc_all,
                "month",
                "share",
                color="token",
                title=f"{title_prefix} Forecast (Share %) - Top Risers"
            )

        with tab_table:
            risers_show = risers.copy()

            risers_show = risers_show.rename(columns={
                "token": "키워드",
                "cnt_last": "이번달",
                "cnt_prev": "전월",
                "mom_growth": "MoM"
            })

            if "MoM" in risers_show.columns:
                risers_show["MoM"] = pd.to_numeric(risers_show["MoM"], errors="coerce").round(3)

            render_table_html(risers_show, scroll_y=False, tip_cols=["키워드"])

    # ✅✅✅ 여기부터가 “함수 밖”이어야 함 (중요)
    with left_fc:
        st.markdown("#### 효능")
        _plot_top_risers_forecast(
            ing, "key_benefits",
            title_prefix="Benefits",
            top_n_fc=top_n_fc,
            n_risers=n_risers,
            periods_fc=periods_fc,
        )

    with right_fc:
        st.markdown("#### 성분")
        _plot_top_risers_forecast(
            ing, "key_ingredients",
            title_prefix="Ingredients",
            top_n_fc=top_n_fc,
            n_risers=n_risers,
            periods_fc=periods_fc,
        )

    st.markdown("#### 제형")
    _plot_top_risers_forecast(
        feat, "formulation",
        title_prefix="Formulation",
        top_n_fc=top_n_fc,
        n_risers=n_risers,
        periods_fc=periods_fc,
    )


# =========================================================
# Page: 글로벌 Forecast
# =========================================================
def render_forecast_global():
    st.subheader("📈 Forecast (Tokens) - Ingredients / Formulation")

    forecast_kind = st.selectbox(
        "Forecast target",
        options=[
            "Ingredients (key_ingredients)",
            "Benefits (key_benefits)",
            "Formulation (features.formulation)",
            "Skin Types (features.skin_types)",
        ],
        index=0,
    )

    value_mode = st.radio(
        "Value type",
        options=["Count (volume)", "Share (percentage)"],
        horizontal=True,
        index=1,
    )

    view_mode = st.radio(
        "View mode",
        options=["Top risers forecast", "Pick one token forecast"],
        horizontal=True,
        index=0,
    )

    top_n = st.slider("Top tokens to track", 5, 50, 20, 5)
    periods = st.slider("Forecast months", 3, 12, 6, 1)

    global_bundle = get_filtered_bundle(country=None, ignore_platform=True)
    r = global_bundle["reviews"]
    ing = global_bundle["ingredients"]
    feat = global_bundle["features"]

    # 어떤 테이블/컬럼을 쓸지 결정
    if forecast_kind.startswith("Ingredients"):
        token_df, token_col = ing, "key_ingredients"
    elif forecast_kind.startswith("Benefits"):
        token_df, token_col = ing, "key_benefits"
    elif forecast_kind.startswith("Formulation"):
        token_df, token_col = feat, "formulation"
    else:
        token_df, token_col = feat, "skin_types"

    if r is None or r.empty or "review_date" not in r.columns:
        st.info("reviews 또는 review_date가 없어 토큰 예측을 할 수 없어요.")
        return
    if token_df is None or token_df.empty or token_col not in token_df.columns:
        st.info(f"선택한 데이터에 {token_col} 컬럼이 없거나 비어 있어요.")
        return

    # 1) 월별 토큰 카운트 만들기 (리뷰 날짜 기준)
    monthly = token_timeseries_from_reviews(
        reviews=r,
        token_df=token_df,
        token_col=token_col,
        date_col="review_date",
        join_key="product_id",
        top_n=top_n,
    )
    if monthly.empty:
        st.info("월별 토큰 집계를 만들 수 없어요 (조인 키/데이터 확인 필요).")
        return

    # 2) share 옵션이면 share로 전환
    if value_mode.startswith("Share"):
        monthly2 = add_share(monthly)
        value_col = "share"
    else:
        monthly2 = monthly.copy()
        value_col = "cnt"

    # 3) view mode
    if view_mode == "Top risers forecast":
        # 최근월 vs 전월 급상승 토큰 뽑기 (cnt 기준이 해석 쉬움)
        risers = top_risers(monthly, n=min(10, top_n))
        if risers.empty:
            st.info("급상승 토큰을 계산할 수 없어요.")
            return

        pick_tokens = risers["token"].tolist()
        st.markdown("### 🚀 Top Risers (recent MoM)")

        tab_chart, tab_table = st.tabs(["그래프", "표"])

        with tab_table:
            risers_show = risers.copy()
            risers_show = risers_show.rename(columns={
                "token": "키워드",
                "cnt_last": "이번달",
                "cnt_prev": "전월",
                "mom_growth": "MoM"
            })
            if "MoM" in risers_show.columns:
                risers_show["MoM"] = pd.to_numeric(risers_show["MoM"], errors="coerce").round(3)

            render_table_html(risers_show, scroll_y=False, tip_cols=["키워드"])

        with tab_chart:
            focus = monthly2[monthly2["token"].isin(pick_tokens)].copy()
            fc_all = forecast_tokens(focus, value_col=value_col, periods=periods)
            if fc_all.empty:
                st.info("예측 결과를 만들 수 없어요 (월별 데이터 길이 부족 가능).")
                return
            plot_line(fc_all, "month", value_col, color="token", title=f"Forecast ({value_mode}) - Top Risers")

        
    else:
        # 토큰 1개 선택
        tokens = sorted(monthly2["token"].unique().tolist())
        pick = st.selectbox("Pick a token", tokens, index=0)

        sub = monthly2[monthly2["token"] == pick].sort_values("month")
        y = sub.set_index("month")[value_col]
        fc = forecast_series(y, periods=periods)
        if fc.empty:
            st.info("예측할 시계열이 부족해요.")
            return

        st.markdown(f"### 📉 Forecast: {pick}")
        plot_line(fc, "month", "value", color="type", title=f"{pick} forecast ({value_mode})")

# =========================================================
# Page: 국가별 트렌드(A/B)
# =========================================================
def render_country_trend(bundle_a, bundle_b):
    st.subheader("국가별 트렌드 (A/B 비교)")

    def kpis(bundle):
        r = bundle["reviews"]
        p = bundle["products"]
        return {
            "reviews": 0 if r is None else len(r),
            "avg_rating": np.nan if r is None or r.empty or "rating" not in r.columns else float(r["rating"].mean()),
            "products": 0 if p is None or p.empty or "product_id" not in p.columns else int(p["product_id"].nunique()),
        }


    left, right = st.columns(2)

    with left:
        st.markdown(f"### 🇦 {country_a}")
        k = kpis(bundle_a)

        a1, a2, a3 = st.columns(3)
        a1.metric("Reviews", f"{k['reviews']:,}")
        a2.metric("Avg Rating", "-" if np.isnan(k["avg_rating"]) else f"{k['avg_rating']:.2f}")
        a3.metric("Products", f"{k['products']:,}")

        # ---- 그래프: Monthly Reviews vs YouTube 댓글수 (탭) ----
        freq = pick_time_freq(start_date, end_date)

        tab_rev, tab_yt, tab_ing, tab_ben = st.tabs(
            ["Monthly Reviews", "YouTube(영상수, 댓글수)", "Top Ingredients Trend", "Top Benefits Trend"]
        )

        with tab_rev:
            r = bundle_a["reviews"]
            ts = time_count(r, "review_date", "reviews", freq=freq)
            ts = clip_ts_to_last_observed(ts, r, "review_date", freq)
            if ts.empty:
                st.info("리뷰 시계열 데이터가 없어요.")
            else:
                plot_line(ts, "time", "reviews", title=f"Reviews Trend ({freq}) - {country_a}")

        with tab_yt:
            # ✅ A쪽 탭은 country_a / bundle_a 를 봐야 함
            if norm_country(country_a) == "global":
                st.info('“글로벌”은 유튜브 댓글 수를 볼 수 없습니다.')
            else:
                yc = bundle_a["yt_comments"]
                yv = bundle_a["yt_videos"]

                ts_c = time_count(yc, "published_at", "댓글수", freq=freq)
                ts_v = time_count(yv, "uploaded_date", "영상수", freq=freq)

                ts_c2 = clip_ts_to_last_observed(ts_c, yc, "published_at", freq)
                ts_v2 = clip_ts_to_last_observed(ts_v, yv, "uploaded_date", freq)

                ts = ts_c2.merge(ts_v2, on="time", how="outer").sort_values("time")
                ts["댓글수"] = ts["댓글수"].fillna(0)
                ts["영상수"] = ts["영상수"].fillna(0)

                if ts.empty:
                    st.info("유튜브 시계열 데이터가 없어요.")
                else:
                    plot_line_dual_axis(
                        ts, x="time", y_left="댓글수", y_right="영상수",
                        title=f"YouTube Trend ({freq}) - {country_a}"
                    )

        with tab_ing:
            r = bundle_a["reviews"]
            ing = bundle_a["ingredients"]
            ts_tok = token_timeseries_from_reviews_freq(
                reviews=r,
                token_df=ing,
                token_col="key_ingredients",
                freq=freq,
                date_col="review_date",
                join_key="product_id",
                top_n=8,
            )
            ts_tok = clip_ts_to_last_observed(ts_tok, r, "review_date", freq)
            if ts_tok.empty:
                st.info("Top Ingredients 트렌드를 만들 데이터가 없어요.")
            else:
                plot_line(ts_tok, "time", "cnt", color="token", title=f"Top Ingredients Trend ({freq}) - {country_a}")

        with tab_ben:
            r = bundle_a["reviews"]
            ing = bundle_a["ingredients"]
            ts_tok = token_timeseries_from_reviews_freq(
                reviews=r,
                token_df=ing,
                token_col="key_benefits",
                freq=freq,
                date_col="review_date",
                join_key="product_id",
                top_n=8,
            )
            ts_tok = clip_ts_to_last_observed(ts_tok, r, "review_date", freq)
            if ts_tok.empty:
                st.info("Top Benefits 트렌드를 만들 데이터가 없어요.")
            else:
                plot_line(ts_tok, "time", "cnt", color="token", title=f"Top Benefits Trend ({freq}) - {country_a}")

    with right:
        if not st.session_state.compare_mode or bundle_b is None:
            st.info("비교 모드를 켜면 국가 B가 여기에 표시돼요.")
        else:
            st.markdown(f"### 🇧 {country_b}")
            k = kpis(bundle_b)

            b1, b2, b3 = st.columns(3)
            b1.metric("Reviews", f"{k['reviews']:,}")
            b2.metric("Avg Rating", "-" if np.isnan(k["avg_rating"]) else f"{k['avg_rating']:.2f}")
            b3.metric("Products", f"{k['products']:,}")

            # ---- 그래프: Reviews / YouTube / Ingredients / Benefits ----
            freq = pick_time_freq(start_date, end_date)

            tab_rev, tab_yt, tab_ing, tab_ben = st.tabs(
                ["Monthly Reviews", "YouTube(영상수, 댓글수)", "Top Ingredients Trend", "Top Benefits Trend"]
            )


            with tab_rev:
                r = bundle_b["reviews"]
                ts = time_count(r, "review_date", "reviews", freq=freq)
                ts = clip_ts_to_last_observed(ts, r, "review_date", freq)
                if ts.empty:
                    st.info("리뷰 시계열 데이터가 없어요.")
                else:
                    plot_line(ts, "time", "reviews", title=f"Reviews Trend ({freq}) - {country_b}")

            with tab_yt:
                if norm_country(country_b) == "global":
                    st.info('“글로벌”은 유튜브 댓글 수를 볼 수 없습니다.')
                else:
                    yc = bundle_b["yt_comments"]
                    yv = bundle_b["yt_videos"]

                    ts_c = time_count(yc, "published_at", "댓글수", freq=freq)
                    ts_v = time_count(yv, "uploaded_date", "영상수", freq=freq)

                    ts_c2 = clip_ts_to_last_observed(ts_c, yc, "published_at", freq)
                    ts_v2 = clip_ts_to_last_observed(ts_v, yv, "uploaded_date", freq)

                    ts = ts_c2.merge(ts_v2, on="time", how="outer").sort_values("time")
                    ts["댓글수"] = ts["댓글수"].fillna(0)
                    ts["영상수"] = ts["영상수"].fillna(0)

                    if ts.empty:
                        st.info("유튜브 시계열 데이터가 없어요.")
                    else:
                        plot_line_dual_axis(
                            ts, x="time", y_left="댓글수", y_right="영상수",
                            title=f"YouTube Trend ({freq}) - {country_b}"
                        )

            with tab_ing:
                r = bundle_b["reviews"]
                ing = bundle_b["ingredients"]
                ts_tok = token_timeseries_from_reviews_freq(
                    reviews=r,
                    token_df=ing,
                    token_col="key_ingredients",
                    freq=freq,
                    date_col="review_date",
                    join_key="product_id",
                    top_n=8,
                )
                ts_tok = clip_ts_to_last_observed(ts_tok, r, "review_date", freq)
                if ts_tok.empty:
                    st.info("Top Ingredients 트렌드를 만들 데이터가 없어요.")
                else:
                    plot_line(ts_tok, "time", "cnt", color="token",
                            title=f"Top Ingredients Trend ({freq}) - {country_b}")

            with tab_ben:
                r = bundle_b["reviews"]
                ing = bundle_b["ingredients"]
                ts_tok = token_timeseries_from_reviews_freq(
                    reviews=r,
                    token_df=ing,
                    token_col="key_benefits",
                    freq=freq,
                    date_col="review_date",
                    join_key="product_id",
                    top_n=8,
                )
                ts_tok = clip_ts_to_last_observed(ts_tok, r, "review_date", freq) 
                if ts_tok.empty:
                    st.info("Top Benefits 트렌드를 만들 데이터가 없어요.")
                else:
                    plot_line(ts_tok, "time", "cnt", color="token",
                            title=f"Top Benefits Trend ({freq}) - {country_b}")

    st.divider()

    # A vs B: Top ingredient/benefit 비교표 (현재 필터 기준)
    st.markdown("### A vs B: Top Ingredients / Benefits (현재 필터 기준)")
    if st.session_state.compare_mode and bundle_b is not None:
        st.markdown("### A/B 격차 (Δ) – A에서만 강한 성분")

        def ingredient_gap(a, b, top_n=10):
            A = explode_tokens(a["ingredients"]["key_ingredients"]).value_counts()
            B = explode_tokens(b["ingredients"]["key_ingredients"]).value_counts()

            gap = (A - B).dropna().sort_values(ascending=False).head(top_n)

            # ✅ 컬럼명 강제 고정
            out = gap.reset_index()
            out.columns = ["ingredient", "delta_mentions"]
            return out


        gap_df = ingredient_gap(bundle_a, bundle_b)

        # 컬럼명이 ingredient/delta_mentions로 나오니까 그대로 사용
        if gap_df.empty:
            st.info("A/B 격차를 계산할 데이터가 없어요.")
        else:
            plot_barh(
                gap_df,
                x="delta_mentions",
                y="ingredient",
                title=f"A/B 격차 (Δ) – A에서만 강한 성분: {country_a} vs {country_b}"
            )

            # (선택) 표는 접어두기: 디테일 확인용
            with st.expander("표로 보기"):
                render_table_html(gap_df, scroll_y=False)

    def top_table(bundle, col, topn=15):
        df = bundle["ingredients"]
        if df is None or df.empty or col not in df.columns:
            return pd.DataFrame()
        t = explode_tokens(df[col]).value_counts().head(topn).reset_index()
        t.columns = [col, "mentions"]
        return t

    A_ing = top_table(bundle_a, "key_ingredients", 15)
    A_ben = top_table(bundle_a, "key_benefits", 15)

    if st.session_state.compare_mode and bundle_b is not None:
        B_ing = top_table(bundle_b, "key_ingredients", 15)
        B_ben = top_table(bundle_b, "key_benefits", 15)

        c1, c2 = st.columns(2)

        with c1:
            st.markdown(f"### 🇦 {country_a}")
            t1, t2 = st.tabs(["key_ingredients", "key_benefits"])
            with t1:
                render_table_html(A_ing, scroll_y=False)   # ✅ HTML 스타일 적용
            with t2:
                render_table_html(A_ben, scroll_y=False)

        with c2:
            st.markdown(f"### 🇧 {country_b}")
            t1, t2 = st.tabs(["key_ingredients", "key_benefits"])
            with t1:
                render_table_html(B_ing, scroll_y=False)
            with t2:
                render_table_html(B_ben, scroll_y=False)

    else:
        st.markdown(f"### 🇦 {country_a}")
        t1, t2 = st.tabs(["key_ingredients", "key_benefits"])
        with t1:
            render_table_html(A_ing, scroll_y=False)
        with t2:
            render_table_html(A_ben, scroll_y=False)

    st.divider()
    st.markdown("### TOP10 제품 (현재 필터 기준)")

    # A/B 각각 TOP10 제품: 표 밑(2번째 그림 아래)에 배치
    left_p, right_p = st.columns(2)

    with left_p:
        st.markdown(f"#### 🇦 {country_a} TOP10 제품")
        topA = top10_products_table_with_tokens(
            bundle_a["reviews"],
            bundle_a["products"],
            bundle_a["ingredients"],
            top_n=10,
            top_k_tokens=3,
        )
        if topA.empty:
            st.info("TOP10 제품을 만들 데이터가 없어요.")
        else:
            render_table_html(topA, scroll_y=True, max_height=520)  # ✅ 같은 스타일 + 세로스크롤은 필요시만 자동



    with right_p:
        if st.session_state.compare_mode and bundle_b is not None:
            st.markdown(f"#### 🇧 {country_b} TOP10 제품")
            topB = top10_products_table_with_tokens(
                bundle_b["reviews"],
                bundle_b["products"],
                bundle_b["ingredients"],
                top_n=10,
                top_k_tokens=3,
            )
            if topB.empty:
                st.info("TOP10 제품을 만들 데이터가 없어요.")
            else:
                render_table_html(topB, scroll_y=True, max_height=520)
        else:
            st.info("비교 모드를 켜면 국가 B TOP10 제품도 표시돼요.")


# =========================================================
# Page: 자사 대응 현황
# =========================================================
def render_company_action():
    st.subheader("자사 대응 현황 (Brand Coverage & Gap)")

    # =========================
    # 0) Local helpers
    # =========================

    def _explode_col(df: pd.DataFrame, col: str) -> pd.Series:
        # 전역 explode_tokens 사용
        return explode_tokens(df[col]) if (df is not None and not df.empty and col in df.columns) else pd.Series([], dtype=str)

    def _pick_brand_col(dfp: pd.DataFrame) -> str | None:
        if dfp is None or dfp.empty:
            return None
        if "brand_final" in dfp.columns:
            return "brand_final"
        if "brand" in dfp.columns:
            return "brand"
        return None


    # =========================
    # 1) Load scoped data
    # =========================
    dfr = bundle_a.get("reviews", pd.DataFrame())
    dfp = bundle_a.get("products", pd.DataFrame())
    dfi = bundle_a.get("ingredients", pd.DataFrame())
    dff = bundle_a.get("features", pd.DataFrame())

    if dfp is None or dfp.empty:
        st.info("products 데이터가 없어서 자사 대응 현황을 만들 수 없어요.")
        return
    if "product_id" not in dfp.columns:
        st.info("products에 product_id가 없어서 분석을 못해요.")
        return

    brand_col = _pick_brand_col(dfp)
    if brand_col is None:
        st.info("products에 brand/brand_final 컬럼이 없어요.")
        return

    dfp2 = dfp.copy()
    dfp2["_brand_norm"] = dfp2[brand_col].map(_norm_brand)
    dfp2["product_id"] = dfp2["product_id"].astype(str)

    # =========================
    # 2) Brand universe (아모레 브랜드 후보)
    # =========================
    AMORE_BRANDS = {
        "sulwhasoo", "laneige", "innisfree", "ap", "hera", "prmr", "iope",
        "mamonde", "aestura", "espoir", "etude", "ryo", "mise en scene",
        "laboh", "ayunche", "amos", "longtake", "illiyoon", "happybath",
        "skin u", "median", "gentist", "vitalbeauty", "osulloc",
        "makeon", "odyssey", "b.ready", "holitual", "tata harper", "cosrx"
    }

    amore_in_data = sorted([b for b in dfp2["_brand_norm"].dropna().unique().tolist() if b in AMORE_BRANDS])
    if not amore_in_data:
        st.warning("현재 스코프에서 AMORE_BRANDS에 해당하는 브랜드가 products에 없어요. (브랜드 정규화/표기 확인 필요)")
        # fallback: 스코프 내 전체 브랜드라도 선택 가능하게
        amore_in_data = sorted(dfp2["_brand_norm"].dropna().unique().tolist())
        

    # =========================
    # 3) Filters UI (공통)
    # =========================
    st.markdown("### 필터")

    # ✅ 기존: f1, f2 = st.columns([2.2, 1.6])
    # ✅ 변경: 상태 옆에 q 슬라이더를 두기 위해 3컬럼으로
    f1, f2, f3 = st.columns([2.2, 1.1, 1.3])

    with f1:
        sel_brands = st.multiselect(
            "아모레 브랜드 선택",
            options=amore_in_data,
            default=amore_in_data[:1] if amore_in_data else [],
        )

    with f2:
        st.markdown("상태")
        status_filter = st.selectbox(
            "상태",
            ["전체", "보유(Covered)", "보충필요(Gap)"],
            index=0,
            label_visibility="collapsed",
        )

    with f3:
        st.markdown("High Trend 기준 (시장 언급량 상위 %)")
        q = st.slider(
            "High Trend 기준 (시장 언급량 상위 %)",
            min_value=0.60,
            max_value=0.95,
            value=0.75,   # ✅ 현재 화면이 0.75로 보이니 기본값 맞춤
            step=0.05,
            label_visibility="collapsed",
        )

    if not sel_brands:
        st.info("브랜드를 1개 이상 선택해줘.")
        return


    # KPI
    all_products_in_scope = len(dfp2)
    amore_products_in_scope = len(dfp2[dfp2["_brand_norm"].isin(sel_brands)])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Country", str(country_a))
    k2.metric("Selected Brands", f"{len(sel_brands)}")
    k3.metric("Brand Products (in scope)", f"{amore_products_in_scope:,}")
    k4.metric("All Products (in scope)", f"{all_products_in_scope:,}")



    # =========================
    # 4) Main tabs (성분 트렌드 / 제형 트렌드)
    # =========================
    tab_ing, tab_ben, tab_form = st.tabs(["성분 트렌드", "효과 트렌드", "제형 트렌드"])

    # -------------------------
    # A) 성분 트렌드 탭
    # -------------------------
    with tab_ing:
        _render_token_trend_tab(
            title="성분",
            token_col="key_ingredients",
            type_label="ingredient",
            dfi=dfi,
            dfp2=dfp2,
            brand_col=brand_col,
            sel_brands=sel_brands,
            q=q,
            status_filter=status_filter,
        )

    with tab_ben:
        _render_token_trend_tab(
            title="효과",
            token_col="key_benefits",
            type_label="benefit",
            dfi=dfi,
            dfp2=dfp2,
            brand_col=brand_col,
            sel_brands=sel_brands,
            q=q,
            status_filter=status_filter,
        )

    # -------------------------
    # B) 제형 트렌드 탭
    # -------------------------
    with tab_form:
        st.markdown("### Trend Coverage ")
        if dff is None or dff.empty or "product_id" not in dff.columns or "formulation" not in dff.columns:
            st.info("features 데이터에 formulation이 없어서 제형 트렌드를 만들 수 없어요. (features.formulation 확인)")
            return

        cov_df, trend_cut, _ = _build_cov_df(
            dfp=dfp2,
            token_df=dff,
            brand_col=brand_col,
            sel_brands=sel_brands,
            token_col="formulation",
            type_label="formulation",
            q=q,
            top_n_market=120,
        )

        if cov_df.empty:
            st.info("시장 제형 토큰(언급량)을 만들 수 없어요. (features.formulation 확인)")
            return

        if status_filter == "보유(Covered)":
            cov_df = cov_df[cov_df["covered"] == True].copy()
        elif status_filter == "보충필요(Gap)":
            cov_df = cov_df[cov_df["covered"] == False].copy()

        if cov_df.empty:
            st.info("현재 필터 조건에서 표시할 항목이 없어요.")
            return

        st.caption(
            f"High Trend 기준 = 시장 언급량 상위 {int(q*100)}% (cut ≈ {trend_cut:.0f}). "
            f"Covered = 선택 브랜드 제품에서 해당 제형 토큰이 존재(문자열 매칭)."
        )

        pick_brand = st.selectbox("브랜드 선택", options=sel_brands, index=0, key="matrix_brand_form")
        one = cov_df[cov_df["brand"] == pick_brand].copy()

        c11 = len(one[(one["trend_level"] == "High Trend") & (one["coverage_level"] == "Gap")])
        c12 = len(one[(one["trend_level"] == "High Trend") & (one["coverage_level"] == "Covered")])
        c21 = len(one[(one["trend_level"] == "Low Trend") & (one["coverage_level"] == "Gap")])
        c22 = len(one[(one["trend_level"] == "Low Trend") & (one["coverage_level"] == "Covered")])

        a1, a2 = st.columns(2)
        with a1:
            st.markdown("#### High Trend × Gap (우선 보충)")
            st.metric("Count", f"{c11:,}")
            t = _quadrant_table(one, "High Trend", "Gap", n=10)
            if t.empty:
                st.info("없음")
            else:
                render_table_html(t, scroll_y=False)

        with a2:
            st.markdown("#### High Trend × Covered (강점/확대)")
            st.metric("Count", f"{c12:,}")
            t = _quadrant_table(one, "High Trend", "Covered", n=10)
            if t.empty:
                st.info("없음")
            else:
                render_table_html(t, scroll_y=False)

        b1, b2 = st.columns(2)
        with b1:
            st.markdown("#### Low Trend × Gap (우선순위 낮음)")
            st.metric("Count", f"{c21:,}")
            t = _quadrant_table(one, "Low Trend", "Gap", n=10)
            if t.empty:
                st.info("없음")
            else:
                render_table_html(t, scroll_y=False)

        with b2:
            st.markdown("#### Low Trend × Covered (니치/유지)")
            st.metric("Count", f"{c22:,}")
            t = _quadrant_table(one, "Low Trend", "Covered", n=10)
            if t.empty:
                st.info("없음")
            else:
                render_table_html(t, scroll_y=False)
    st.divider()

    # =========================
    # 5) NEW: 브랜드별 Top10 제품 (기존 Top5 표 제거하고 교체)
    # =========================
    st.markdown("### 브랜드별 Top10 제품 (현재 필터 기준)")

    if dfr is None or dfr.empty or "product_id" not in dfr.columns or "review_date" not in dfr.columns:
        st.info("reviews 데이터가 없어서 브랜드별 Top10 제품을 만들 수 없어요. (reviews.review_date/product_id 확인)")
        return

    pick_brand_prod = st.selectbox("Top10 제품을 볼 브랜드", options=sel_brands, index=0, key="top10_brand_pick")

    # 브랜드로 products 좁히기
    p_sub = dfp2[dfp2["_brand_norm"] == pick_brand_prod].copy()
    if p_sub.empty:
        st.info("선택한 브랜드의 제품이 스코프에 없어요.")
        return

    # 리뷰도 해당 제품들만
    prod_ids = set(p_sub["product_id"].dropna().astype(str).tolist())
    r_sub = dfr.copy()
    r_sub["product_id"] = r_sub["product_id"].astype(str)
    r_sub = r_sub[r_sub["product_id"].isin(prod_ids)].copy()

    top10 = top10_products_table_with_tokens(
        r_sub,
        p_sub,
        dfi if (dfi is not None and not dfi.empty) else pd.DataFrame(),
        top_n=10,
        top_k_tokens=3,
    )

    if top10.empty:
        st.info("Top10 제품을 만들 데이터가 없어요. (리뷰/제품 매칭 또는 기간 내 리뷰 존재 여부 확인)")
        return

    render_table_html(top10, scroll_y=False)  # ✅ 다른 표들과 동일한 카드 스타일

# =========================================================
# Router
# =========================================================
PAGE = st.session_state.page

# ✅ 알림 센터로 '막 들어온 순간'이면 자동 팝업 예약
if PAGE == "알림 센터" and st.session_state.last_page != "알림 센터":
    st.session_state.high_modal_pending = True

# (전역 알림 갱신이 필요하면 여기서 1번만)
refresh_alerts_global()

# -------------------------------
# Layout containers (순서 고정)
# -------------------------------
header_area = st.container()
filter_area = st.container()
body_area = st.container()

# -------------------------------
# 1) 헤더(타이틀/캡션) = 무조건 필터보다 먼저
# -------------------------------
with header_area:
    if PAGE == "글로벌 트렌드":
        st.title("글로벌 트렌드")
        st.caption("전체 데이터셋을 활용한 k-beauty 글로벌 트렌드 예측")

    elif PAGE == "국가별 트렌드":
        st.title("국가별 트렌드")
        st.caption("국가 A/B 간 성분·제품·리뷰 지표 비교 분석")

    elif PAGE == "자사 대응 현황":
        st.title("자사 대응 현황")
        st.caption("트렌드 대비 자사 브랜드 커버리지/갭 분석")

    elif PAGE == "알림 센터":
        st.title("알림 센터")
        st.caption("급상승 트렌드 및 리스크 알림")

    elif PAGE == "챗봇":
        st.title("챗봇")
        st.caption("현황 트렌드 분석 및 전략 제안 chatbot")


# -------------------------------
# 2) 필터바 영역
# -------------------------------
with filter_area:
    if PAGE == "글로벌 트렌드":
        country_a = None
        st.session_state.platform = "전체"
        render_filterbar_global_oy()

    elif PAGE == "국가별 트렌드":
        render_filterbar_country_compare()

    elif PAGE == "자사 대응 현황":
        render_filterbar_global()

    # 알림 센터/챗봇은 필터바 없음(있으면 여기로 옮기면 됨)


# -------------------------------
# 3) 본문 영역
# -------------------------------
with body_area:
    if PAGE == "글로벌 트렌드":
        bundle_a = get_filtered_bundle(country=None)
        bundle_b = None
        render_global_trend()

    elif PAGE == "국가별 트렌드":
        bundle_a = get_filtered_bundle(country_a)
        bundle_b = get_filtered_bundle(country_b) if st.session_state.compare_mode and country_b else None
        render_country_trend(bundle_a, bundle_b)

    elif PAGE == "자사 대응 현황":
        scope_country = None if (country_a in [None, "전체"]) else country_a
        bundle_a = get_filtered_bundle(scope_country, ignore_platform=True)
        bundle_b = None
        render_company_action()

    elif PAGE == "알림 센터":
        render_alert_center()

    elif PAGE == "챗봇":
        page_chatbot()

# ✅ 마지막에 page 기록
st.session_state.last_page = PAGE


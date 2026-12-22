import os
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="台灣 PM2.5 大數據分析與預測", layout="wide")

# ── 讀取資料與兩個模型 ──
@st.cache_data
def load_data():
    df = pd.read_csv("pm25_summary.csv")
    if "pm25" not in df.columns and "mean" in df.columns:
        df["pm25"] = df["mean"]
    if "datacreationdate" not in df.columns and {"年份", "月份"}.issubset(df.columns):
        df["datacreationdate"] = pd.to_datetime(
            df["年份"].astype(str) + "-" + df["月份"].astype(str).str.zfill(2) + "-01",
            errors="coerce",
        )
    df.columns = df.columns.str.lower().str.strip()
    df["pm25"] = pd.to_numeric(df["pm25"], errors="coerce")
    df["datacreationdate"] = pd.to_datetime(df["datacreationdate"], errors="coerce")
    # 統一英文縣市名稱為中文，避免中英文重複計算
    county_to_zh = {
        "Keelung City": "基隆市", "Taipei City": "臺北市", "New Taipei City": "新北市",
        "Taoyuan City": "桃園市", "Taoyuan County": "桃園市", "Hsinchu City": "新竹市",
        "Hsinchu County": "新竹縣", "Miaoli County": "苗栗縣", "Taichung City": "臺中市",
        "Changhua County": "彰化縣", "Nantou County": "南投縣", "Yunlin County": "雲林縣",
        "Chiayi City": "嘉義市", "Chiayi County": "嘉義縣", "Tainan City": "臺南市",
        "Kaohsiung City": "高雄市", "Pingtung County": "屏東縣", "Yilan County": "宜蘭縣",
        "Hualien County": "花蓮縣", "Taitung County": "臺東縣", "Penghu County": "澎湖縣",
        "Kinmen County": "金門縣", "Lienchiang County": "連江縣"
    }
    df["county"] = df["county"].str.strip().replace(county_to_zh)
    # 若還有其他雜訊（非中文），只保留含有中文字的縣市
    df = df[df["county"].str.contains(r"[\u4e00-\u9fff]", na=False)]
    df["年份"] = df["datacreationdate"].dt.year
    df["月份"] = df["datacreationdate"].dt.month
    def get_season(m):
        if m in [3, 4, 5]: return "春季"
        elif m in [6, 7, 8]: return "夏季"
        elif m in [9, 10, 11]: return "秋季"
        else: return "冬季"
    df["季節"] = df["月份"].apply(get_season)
    return df

@st.cache_resource
def load_models():
    cluster_pkg = joblib.load("pm25_model.pkl")
    predict_path = "pm25_predict_model.pkl"
    predict_url = "https://github.com/fking-hell/taiwan-pm25-ai-forecast/releases/download/v1.0/pm25_predict_model.pkl"
    try:
        if not os.path.exists(predict_path):
            import urllib.request
            with st.spinner("首次載入預測模型中（約 82 MB，請稍候）..."):
                urllib.request.urlretrieve(predict_url, predict_path)
        predict_pkg = joblib.load(predict_path)
    except Exception as e:
        st.warning(f"預測模型載入失敗：{e}")
        predict_pkg = None
    return cluster_pkg, predict_pkg

df = load_data()
cluster_pkg, predict_pkg = load_models()

# 空氣品質等級判斷函式
def get_air_quality(val):
    if val <= 15.0:
        return "🟢 良好", "空氣清新，非常適合戶外活動與開窗通風。"
    elif val <= 35.0:
        return "🟡 普通", "一般民眾可正常活動，敏感族群建議留意身體狀況。"
    else:
        return "🔴 警戒", "濃度偏高！建議減少劇烈戶外運動，外出戴口罩並開啟空氣清淨機。"

# ── 網頁標題 ──
st.title("台灣 PM2.5 大數據分析與 AI 預測平台")
st.caption("結合歷年環保署／環境部監測資料、K-Means 測站分群與隨機森林預測模型")

# ── 區塊一：大數據總覽 ──
st.header("1. 大數據總覽", anchor=False)
st.markdown("資料來源：[環境部環境資料開放平臺（細懸浮微粒資料 PM2.5）](https://data.moenv.gov.tw/dataset/detail/aqx_p_02)")
c1, c2, c3 = st.columns(3)
c1.metric("總分析筆數", f"{len(df):,} 筆")
c2.metric("涵蓋年份", f"{df['年份'].min()} ~ {df['年份'].max()}")
c3.metric("全台平均 PM2.5", f"{df['pm25'].mean():.1f} μg/m³")

tab1, tab2, tab3 = st.tabs(["歷年趨勢", "四季變化", "各縣市排行"])

with tab1:
    months_per_year = df.groupby("年份")["月份"].nunique()
    full_years = months_per_year[months_per_year == 12].index
    yearly = df[df["年份"].isin(full_years)].groupby("年份")["pm25"].mean().reset_index()
    fig1 = px.line(yearly, x="年份", y="pm25", markers=True, title="歷年 PM2.5 平均趨勢")
    fig1.add_hline(y=15, line_dash="dash

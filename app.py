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
    fig1.add_hline(y=15, line_dash="dash", line_color="green", annotation_text="台灣年均標準 (15)")
    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    season_order = ["春季", "夏季", "秋季", "冬季"]
    seasonal = df.groupby("季節")["pm25"].mean().reindex(season_order).reset_index()
    fig2 = px.bar(seasonal, x="季節", y="pm25", color="季節", title="四季 PM2.5 平均比較")
    fig2.add_hline(y=15, line_dash="dash", line_color="green", annotation_text="標準線 (15)")
    st.plotly_chart(fig2, use_container_width=True)
    st.info("💡 **白話結論**：台灣通常秋冬 PM2.5 較高（受東北季風與擴散條件影響），夏季相對乾淨。")

with tab3:
    county_avg = df.groupby("county")["pm25"].mean().sort_values(ascending=False).reset_index()
    fig3 = px.bar(county_avg, x="county", y="pm25", title="各縣市平均 PM2.5 排行")
    fig3.add_hline(y=15, line_dash="dash", line_color="green", annotation_text="標準線 (15)")
    st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ── 區塊二：AI 數值預測（你指定要加的功能） ──
st.header("2. 未來／特定月份 PM2.5 數值預測")
st.write("選擇你想查詢的**縣市、測站、年份與月份**，AI 會幫你預測平均濃度並給予生活建議：")

if predict_pkg is None:
    st.info("目前雲端版尚未附上大型預測模型檔（pm25_predict_model.pkl），先顯示大數據總覽與既有分析。")
else:
    county_map = predict_pkg["county_map"]
    site_map = predict_pkg["site_map"]
    inv_county = {v: k for k, v in county_map.items()}
    inv_site = {v: k for k, v in site_map.items()}

    # 只保留中文縣市名稱（過濾掉 Changhua County 這種英文舊資料）
    zh_counties = sorted([c for c in county_map.values() if any("\u4e00" <= ch <= "\u9fff" for ch in str(c))])

    col_a, col_c, col_d = st.columns(3)
    sel_county = col_a.selectbox("選擇縣市", zh_counties)
    sel_year = col_c.selectbox("選擇年份", [2025, 2026, 2027, 2028, 2029, 2030], index=2)
    sel_month = col_d.selectbox("選擇月份", list(range(1, 13)), index=0)

    if st.button("🔮 開始預測", type="primary"):
        # 找出該縣市底下的所有測站，逐一預測後取縣市平均
        sites_in_county = [
            s for s in df[df["county"] == sel_county]["site"].unique()
            if s in inv_site
        ]
        X_input = pd.DataFrame([{
            "county_code": inv_county[sel_county],
            "site_code": inv_site[s],
            "年份": sel_year,
            "月份": sel_month
        } for s in sites_in_county])
        pred_val = predict_pkg["model"].predict(X_input).mean()
        level, advice = get_air_quality(pred_val)
        mae = predict_pkg["mae"]

        r1, r2 = st.columns(2)
        r1.metric(f"{sel_year} 年 {sel_month} 月預測平均 PM2.5", f"{pred_val:.1f} μg/m³", f"誤差範圍 ±{mae:.1f}")
        r2.subheader(f"空氣品質等級：{level}")
        st.success(f"**建議**：{advice}")

st.divider()
# ── 區塊三：空氣體質自測機（原本的 K-Means 分群模型） ──
st.header("3. 空氣體質自測機（K-Means 分群）")
st.write("拉動四季數值滑桿，判斷這組數據屬於哪一種污染型態：")

s1, s2, s3, s4 = st.columns(4)
v_spring = s1.slider("春季 PM2.5", 0.0, 60.0, 18.0)
v_summer = s2.slider("夏季 PM2.5", 0.0, 60.0, 10.0)
v_autumn = s3.slider("秋季 PM2.5", 0.0, 60.0, 20.0)
v_winter = s4.slider("冬季 PM2.5", 0.0, 60.0, 26.0)

if st.button("🩺 檢測空氣體質"):
    scaler = cluster_pkg["scaler"]
    k_model = cluster_pkg["model"]
    features = cluster_pkg["features"]
    user_df = pd.DataFrame([[v_spring, v_summer, v_autumn, v_winter]], columns=features)
    cluster_id = int(k_model.predict(scaler.transform(user_df))[0])

    centers = scaler.inverse_transform(k_model.cluster_centers_)
    center_means = centers.mean(axis=1)
    rank = int(sorted(range(len(center_means)), key=lambda i: center_means[i]).index(cluster_id))

    labels = [
        ("🟢 清新低污染型", "全年空氣品質普遍良好，是相對乾淨的區域型態。"),
        ("🟡 季節變化普通型", "春夏空氣不錯，但進入秋冬時濃度會明顯上升。"),
        ("🔴 高污染警戒型", "長期 PM2.5 濃度偏高，秋冬尤其需要做好防護。")
    ]
    title, desc = labels[rank]
    st.subheader(f"檢測結果：{title}")
    st.write(desc)

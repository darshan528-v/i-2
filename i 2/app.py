from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Customer Atlas",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = [
    "annual_income",
    "total_spend",
    "purchase_frequency",
    "avg_order_value",
    "website_visits",
]
FEATURE_LABELS = {
    "annual_income": "Income",
    "total_spend": "Total spend",
    "purchase_frequency": "Orders / year",
    "avg_order_value": "Avg. order",
    "website_visits": "Site visits",
}


def generate_demo_data(rows: int = 720) -> pd.DataFrame:
    rng = np.random.default_rng(17)
    archetypes = rng.choice(4, size=rows, p=[0.25, 0.27, 0.23, 0.25])
    profiles = np.array(
        [
            [42_000, 420, 3.2, 132, 10],
            [68_000, 2_100, 10.5, 198, 34],
            [91_000, 5_700, 18.0, 316, 58],
            [36_000, 1_250, 14.5, 86, 42],
        ]
    )
    spreads = np.array([12_000, 520, 3.2, 34, 12])
    values = profiles[archetypes] + rng.normal(0, spreads, size=(rows, 5))
    values = np.maximum(values, [18_000, 30, 1, 25, 1])
    ages = np.clip(rng.normal(41, 11, rows), 18, 76).round().astype(int)
    tenure = np.clip(rng.normal(3.4, 2.1, rows), 0.2, 12).round(1)
    channels = rng.choice(["Web", "Mobile app", "Store"], rows, p=[0.48, 0.32, 0.20])
    categories = rng.choice(["Home", "Beauty", "Electronics", "Apparel"], rows)
    return pd.DataFrame(
        {
            "customer_id": [f"CUS-{index:04d}" for index in range(1, rows + 1)],
            "age": ages,
            "tenure_years": tenure,
            "channel": channels,
            "favorite_category": categories,
            "annual_income": values[:, 0].round().astype(int),
            "total_spend": values[:, 1].round(2),
            "purchase_frequency": values[:, 2].round(1),
            "avg_order_value": values[:, 3].round(2),
            "website_visits": values[:, 4].round(0).astype(int),
        }
    )


def prepare_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return generate_demo_data()
    data = pd.read_csv(uploaded_file)
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=FEATURES).reset_index(drop=True)
    if data.empty:
        raise ValueError("No usable rows remain after cleaning the required numeric columns.")
    return data


def segment_customers(data: pd.DataFrame, cluster_count: int) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[FEATURES])
    model = KMeans(n_clusters=cluster_count, n_init=20, random_state=17)
    labels = model.fit_predict(scaled)
    result = data.copy()
    result["segment"] = labels
    result["segment_name"] = result["segment"].map(lambda value: f"Segment {value + 1}")
    result["pca_x"], result["pca_y"] = PCA(n_components=2, random_state=17).fit_transform(scaled).T
    profile = result.groupby("segment_name")[FEATURES].mean().round(1)
    profile["customers"] = result["segment_name"].value_counts().sort_index()
    profile["share"] = (profile["customers"] / len(result) * 100).round(1)
    return result, profile, model.inertia_


def money(value: float) -> str:
    return f"${value:,.0f}"


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink: #182321; --muted: #65736f; --mint: #dff5e9; --teal: #087f70; --coral: #ed765d; --line: #dce8e2; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: 0; }
    [data-testid="stSidebar"] { background: #f4f8f5; border-right: 1px solid var(--line); }
    [data-testid="stMetric"] { background: #ffffff; border: 1px solid var(--line); padding: 16px 18px; border-radius: 8px; }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    .eyebrow { color: var(--teal); font-size: 0.76rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; margin-bottom: .55rem; }
    .hero { background: linear-gradient(118deg, #eff9f2 0%, #ffffff 58%, #fff2ed 100%); border: 1px solid var(--line); padding: 28px 32px; border-radius: 12px; margin-bottom: 22px; }
    .hero h1 { font-size: 2.35rem; margin: 0; }
    .hero p { color: var(--muted); margin: 8px 0 0; max-width: 680px; font-size: 1.02rem; }
    .section-title { margin: 28px 0 12px; font-size: 1.18rem; }
    .insight { border-left: 3px solid var(--coral); background: #fff8f4; padding: 12px 14px; color: #5d4a45; font-size: .92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## ◈ Customer Atlas")
st.sidebar.caption("Behavior-led segmentation studio")
st.sidebar.markdown("### Data source")
uploaded = st.sidebar.file_uploader("Upload a customer CSV", type=["csv"])
if uploaded is None:
    st.sidebar.info("Demo data is active. Upload your own CSV to explore real customers.")

st.sidebar.markdown("### Model controls")
cluster_count = st.sidebar.slider("Number of segments", min_value=2, max_value=8, value=4)
st.sidebar.caption("K-Means groups customers by standardized purchase behavior and reach.")

try:
    data = prepare_data(uploaded)
    segmented, profile, inertia = segment_customers(data, cluster_count)
except (ValueError, KeyError) as error:
    st.error(str(error))
    st.stop()

st.markdown(
    '<div class="hero"><div class="eyebrow">Customer intelligence / live model</div><h1>See the people behind the purchases.</h1><p>Turn customer behavior into distinct, actionable groups. Adjust the model, inspect each segment, and find the next audience worth investing in.</p></div>',
    unsafe_allow_html=True,
)

metrics = st.columns(4)
metrics[0].metric("Customers analyzed", f"{len(segmented):,}")
metrics[1].metric("Segments found", cluster_count)
metrics[2].metric("Avg. customer value", money(segmented.total_spend.mean()))
metrics[3].metric("Model cohesion", f"{inertia:,.0f}")

st.markdown('<div class="section-title">Segment landscape</div>', unsafe_allow_html=True)
chart_col, summary_col = st.columns([1.65, 1], gap="large")
with chart_col:
    scatter = px.scatter(
        segmented,
        x="pca_x",
        y="pca_y",
        color="segment_name",
        hover_name="customer_id" if "customer_id" in segmented else None,
        hover_data={"total_spend": ":$,.0f", "purchase_frequency": ":.1f", "pca_x": False, "pca_y": False},
        labels={"pca_x": "Behavior dimension 1", "pca_y": "Behavior dimension 2", "segment_name": "Segment"},
        color_discrete_sequence=["#087f70", "#ed765d", "#e6a845", "#5b79a6", "#8a5f9e", "#439b9a", "#bd6c4e", "#82906e"],
        template="simple_white",
    )
    scatter.update_traces(marker={"size": 7, "opacity": 0.72, "line": {"width": 0.4, "color": "white"}})
    scatter.update_layout(height=430, legend_title_text="", margin={"l": 0, "r": 0, "t": 10, "b": 0})
    st.plotly_chart(scatter, use_container_width=True)
with summary_col:
    st.markdown("#### Segment snapshot")
    snapshot = profile[["customers", "share", "total_spend", "purchase_frequency"]].copy()
    snapshot.columns = ["Customers", "Share", "Spend", "Orders / year"]
    snapshot["Share"] = snapshot["Share"].map(lambda value: f"{value:.1f}%")
    snapshot["Spend"] = snapshot["Spend"].map(money)
    snapshot["Orders / year"] = snapshot["Orders / year"].map(lambda value: f"{value:.1f}")
    st.dataframe(snapshot, use_container_width=True, height=260)
    st.markdown('<div class="insight"><strong>How to read this:</strong> Each dot is a customer. Distance represents difference across the five behavior signals, compressed into two dimensions for exploration.</div>', unsafe_allow_html=True)

st.markdown('<div class="section-title">What defines each group?</div>', unsafe_allow_html=True)
profile_display = profile.copy()
profile_display.insert(0, "Segment", profile_display.index)
profile_display = profile_display.rename(columns=FEATURE_LABELS | {"customers": "Customers", "share": "Share"})
profile_display["Share"] = profile_display["Share"].map(lambda value: f"{value:.1f}%")
profile_display = profile_display[["Segment", "Customers", "Share", "Income", "Total spend", "Orders / year", "Avg. order", "Site visits"]]
profile_display["Income"] = profile_display["Income"].map(money)
profile_display["Total spend"] = profile_display["Total spend"].map(money)
st.dataframe(profile_display, use_container_width=True, hide_index=True)

st.markdown('<div class="section-title">Explore a segment</div>', unsafe_allow_html=True)
selected_segment = st.selectbox("Choose a segment to inspect", profile.index.tolist(), label_visibility="collapsed")
segment_data = segmented[segmented.segment_name == selected_segment]
left, right = st.columns([1, 1.4], gap="large")
with left:
    st.markdown(f"#### {selected_segment}")
    st.write(f"**{len(segment_data):,} customers** · {len(segment_data) / len(segmented) * 100:.1f}% of the base")
    st.write(f"Average spend is **{money(segment_data.total_spend.mean())}**, with **{segment_data.purchase_frequency.mean():.1f} orders per year** and **{segment_data.website_visits.mean():.0f} annual site visits**.")
    st.download_button("Download this segment", segment_data.to_csv(index=False), file_name=f"{selected_segment.lower().replace(' ', '_')}.csv", mime="text/csv")
with right:
    radar_data = profile.loc[[selected_segment], FEATURES].T.reset_index()
    radar_data.columns = ["Metric", "Value"]
    radar_data["Metric"] = radar_data["Metric"].map(FEATURE_LABELS)
    radar = px.bar(radar_data, x="Value", y="Metric", orientation="h", color="Value", color_continuous_scale=["#dff5e9", "#087f70"], template="simple_white")
    radar.update_layout(height=230, coloraxis_showscale=False, margin={"l": 0, "r": 0, "t": 0, "b": 0}, yaxis_title="")
    st.plotly_chart(radar, use_container_width=True)

st.caption("Built for learning: clustering shows patterns to investigate, not immutable customer labels. Validate segments with domain context before activating campaigns.")

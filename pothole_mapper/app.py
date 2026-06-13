import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
import io, os, sys

sys.path.append(os.path.dirname(__file__))
from pipeline import engineer_features, auto_label, compute_road_health_score
from generate_map import create_map

st.set_page_config(
    page_title="PotholeAI — Road Health Mapper",
    page_icon="🛣️",
    layout="wide"
)

# ── CSS ──
st.markdown("""
<style>
    body { background: #0a0a0a; }
    .metric-card {
        background: #1a1a1a;
        border: 1px solid #2a2a2a;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .grade-badge {
        font-size: 48px;
        font-weight: 900;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ──
st.markdown("# 🛣️ PotholeAI — Road Health Mapper")
st.markdown("##### Upload your PhyPhox accelerometer CSV or use sample data")
st.divider()

# ── Sidebar ──
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    use_sample = st.toggle("Use sample data", value=True)
    window_size = st.slider("Feature window size", 10, 100, 50)
    show_only = st.multiselect(
        "Show on map",
        ['smooth', 'minor_bump', 'pothole', 'severe_pothole'],
        default=['pothole', 'severe_pothole']
    )
    st.divider()
    st.markdown("### 📱 How to collect real data")
    st.info("""
    1. Install **PhyPhox** app
    2. Open → Acceleration (without g)
    3. Start recording, go for a ride
    4. Export → CSV
    5. Upload here!
    """)

# ── Load / Process Data ──
if use_sample:
    if not os.path.exists('data/raw_accelerometer.csv'):
        from simulate_data import generate_ride_data
        generate_ride_data()
    df_raw = pd.read_csv('data/raw_accelerometer.csv')
else:
    uploaded = st.file_uploader("Upload PhyPhox CSV", type=['csv'])
    if uploaded is None:
        st.warning("Upload a file or enable sample data.")
        st.stop()
    df_raw = pd.read_csv(uploaded)
    required = ['time', 'acc_x', 'acc_y', 'acc_z', 'latitude', 'longitude']
    missing = [c for c in required if c not in df_raw.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

with st.spinner("Processing accelerometer data..."):
    df = engineer_features(df_raw, window=window_size)
    df = auto_label(df)
    health_score, grade = compute_road_health_score(df)

# ── Metrics Row ──
grade_color = {'A':'#2ecc71','B':'#f1c40f','C':'#e67e22','D':'#e74c3c'}.get(grade, '#fff')
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("🏆 Health Score", f"{health_score}/100")
c2.metric("📊 Grade", grade)
c3.metric("🔴 Severe Potholes", len(df[df['label']=='severe_pothole']))
c4.metric("🟠 Potholes", len(df[df['label']=='pothole']))
c5.metric("📍 Total Readings", f"{len(df):,}")

st.divider()

# ── Two columns: Map + Charts ──
col_map, col_charts = st.columns([3, 2])

with col_map:
    st.markdown("### 🗺️ Road Heatmap")
    df_filtered = df[df['label'].isin(show_only)] if show_only else df
    m = create_map(df, health_score, grade, 'outputs/pothole_map.html')
    st_folium(m, width=700, height=500)

with col_charts:
    st.markdown("### 📊 Severity Distribution")
    label_counts = df['label'].value_counts().reset_index()
    label_counts.columns = ['label', 'count']
    color_map = {
        'smooth':'#2ecc71',
        'minor_bump':'#f1c40f',
        'pothole':'#e67e22',
        'severe_pothole':'#e74c3c'
    }
    fig_pie = px.pie(
        label_counts, values='count', names='label',
        color='label', color_discrete_map=color_map,
        hole=0.5
    )
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        legend_font_color='white',
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("### 📈 Z-Acceleration Over Time")
    sample = df.iloc[::10]
    fig_line = px.line(
        sample, x='time', y='acc_z',
        color_discrete_sequence=['#e74c3c']
    )
    fig_line.add_hline(y=2.5, line_dash='dash', line_color='#e67e22', annotation_text='Pothole threshold')
    fig_line.add_hline(y=5.0, line_dash='dash', line_color='#e74c3c', annotation_text='Severe threshold')
    fig_line.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_line, use_container_width=True)

st.divider()

# ── Raw Data Preview ──
with st.expander("📋 View Processed Data"):
    st.dataframe(df[['time','acc_z','acc_magnitude','jerk_z','label','latitude','longitude']].head(100))

# ── Download ──
csv_bytes = df.to_csv(index=False).encode()
st.download_button("⬇️ Download Processed Data", csv_bytes, "pothole_data.csv", "text/csv")

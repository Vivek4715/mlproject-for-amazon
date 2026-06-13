import pandas as pd
import folium
from folium.plugins import HeatMap, MarkerCluster
import json

COLOR_MAP = {
    'smooth':         '#2ecc71',
    'minor_bump':     '#f1c40f',
    'pothole':        '#e67e22',
    'severe_pothole': '#e74c3c'
}

ICON_MAP = {
    'smooth':         'check-circle',
    'minor_bump':     'exclamation-triangle',
    'pothole':        'times-circle',
    'severe_pothole': 'skull-crossbones'
}

def create_map(df, health_score, grade, output='outputs/pothole_map.html'):
    center_lat = df['latitude'].mean()
    center_lon = df['longitude'].mean()

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles='CartoDB dark_matter'
    )

    # ── Heatmap layer ──
    heat_data = []
    weight_map = {'smooth': 0.1, 'minor_bump': 0.4, 'pothole': 0.8, 'severe_pothole': 1.0}
    for _, row in df.iterrows():
        w = weight_map.get(row['label'], 0.1)
        heat_data.append([row['latitude'], row['longitude'], w])

    HeatMap(
        heat_data,
        radius=12,
        blur=8,
        gradient={0.2: '#2ecc71', 0.5: '#f1c40f', 0.75: '#e67e22', 1.0: '#e74c3c'},
        name='Heatmap'
    ).add_to(m)

    # ── Severe pothole markers ──
    cluster = MarkerCluster(name='Potholes').add_to(m)
    severe = df[df['label'].isin(['pothole', 'severe_pothole'])]
    for _, row in severe.iterrows():
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=6 if row['label'] == 'pothole' else 10,
            color=COLOR_MAP[row['label']],
            fill=True,
            fill_opacity=0.85,
            popup=folium.Popup(
                f"<b>{row['label'].replace('_',' ').title()}</b><br>"
                f"Severity: {row['severity_score']}/6<br>"
                f"Z-acc: {row['acc_z']:.2f} m/s²<br>"
                f"Lat: {row['latitude']:.5f}<br>"
                f"Lon: {row['longitude']:.5f}",
                max_width=200
            )
        ).add_to(cluster)

    # ── Legend + Score card ──
    grade_color = '#2ecc71' if grade == 'A' else '#f1c40f' if grade == 'B' else '#e67e22' if grade == 'C' else '#e74c3c'

    legend_html = f"""
    <div style="
        position: fixed; bottom: 30px; left: 30px; z-index: 9999;
        background: rgba(15,15,15,0.92);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 16px 20px;
        font-family: 'Segoe UI', sans-serif;
        color: #fff;
        min-width: 220px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.5);
    ">
        <div style="font-size:16px; font-weight:700; margin-bottom:12px; letter-spacing:1px;">
            🛣️ ROAD HEALTH SCORE
        </div>
        <div style="font-size:36px; font-weight:900; color:{grade_color}; margin-bottom:4px;">
            {health_score}<span style="font-size:18px;">/100</span>
            <span style="font-size:28px; margin-left:8px;">Grade: {grade}</span>
        </div>
        <hr style="border-color:#333; margin:10px 0;">
        <div style="font-size:13px; margin-bottom:6px; font-weight:600;">LEGEND</div>
        <div>🟢 Smooth road</div>
        <div>🟡 Minor bump</div>
        <div>🟠 Pothole</div>
        <div>🔴 Severe pothole</div>
        <hr style="border-color:#333; margin:10px 0;">
        <div style="font-size:11px; color:#888;">
            Total readings: {len(df):,}<br>
            Potholes detected: {len(df[df['label']=='pothole']):,}<br>
            Severe potholes: {len(df[df['label']=='severe_pothole']):,}
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl().add_to(m)

    import os
    os.makedirs('outputs', exist_ok=True)
    m.save(output)
    print(f"✅ Map saved: {output}")
    return m

if __name__ == "__main__":
    df = pd.read_csv('data/processed_data.csv')
    create_map(df, health_score=72.4, grade='B')

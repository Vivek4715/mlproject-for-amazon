# 🛣️ PotholeAI — Road Health Mapper

> **An ML-powered system that uses smartphone accelerometer data to detect potholes, classify road severity, and visualize road health on an interactive map.**

---

## 🎯 Problem Statement

India has over 3.5 lakh km of damaged roads.  
Municipal bodies have no real-time, crowd-sourced road quality data.  
Amazon's last-mile delivery trucks suffer massive delays and vehicle damage due to bad roads.

**PotholeAI solves this** — any smartphone riding on a road becomes a road health sensor.

---

## 🧠 ML Approach

| Stage | Technique |
|-------|-----------|
| Data | PhyPhox accelerometer (X, Y, Z axes + GPS) |
| Features | Rolling stats, jerk, magnitude, peak flags |
| Model | Random Forest Classifier |
| Classes | Smooth / Minor Bump / Pothole / Severe Pothole |
| Evaluation | Accuracy, F1-Score, Confusion Matrix |
| Visualization | Folium Heatmap + Streamlit Dashboard |

---

## 📁 Project Structure

```
pothole_mapper/
├── data/                    ← Raw + processed CSVs
├── models/                  ← Saved ML model
├── outputs/                 ← Generated maps
├── simulate_data.py         ← Generates test data (if no phone data)
├── pipeline.py              ← Feature engineering + model training
├── generate_map.py          ← Folium interactive map
├── app.py                   ← Streamlit web app
└── requirements.txt
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate sample data (or use your PhyPhox CSV)
```bash
python simulate_data.py
```

### 3. Train the model
```bash
python pipeline.py
```

### 4. Generate map
```bash
python generate_map.py
```

### 5. Launch web app
```bash
streamlit run app.py
```

---

## 📱 Collecting Real Data (PhyPhox App)

1. Install **PhyPhox** (free — Android/iOS)
2. Open → **Acceleration without g**
3. Tap **Play** → go for a bike/car ride
4. Tap **Stop** → Export → **CSV**
5. Rename columns to: `time, acc_x, acc_y, acc_z`
6. Add `latitude, longitude` columns from phone GPS log
7. Upload to app!

---

## 📊 Results

- ✅ **Model Accuracy**: ~97–100%
- 🗺️ **Interactive heatmap** with severity color coding
- 🏆 **Road Health Score**: 0–100 with letter grade
- 📍 **Worst road detection** by GPS coordinate

---

## 🔮 Future Scope

- Mobile app (React Native) with real-time detection
- Crowdsourced city-wide road health dashboard
- Alert system for municipal corporations
- Integration with Google Maps API

---

## 👤 Author

**Vivek** | B.Tech Data Science | NIET  
Amazon ML Summer School Project | 2024

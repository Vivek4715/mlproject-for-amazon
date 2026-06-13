import numpy as np
import pandas as pd

np.random.seed(42)

def generate_ride_data(duration_seconds=600, sample_rate=50):
    n = duration_seconds * sample_rate
    t = np.linspace(0, duration_seconds, n)

    # Base smooth road vibration
    z = np.random.normal(0, 0.05, n)

    # GPS coordinates (Delhi route simulation)
    lat = np.linspace(28.6139, 28.6350, n) + np.random.normal(0, 0.0001, n)
    lon = np.linspace(77.2090, 77.2300, n) + np.random.normal(0, 0.0001, n)

    # Inject road events
    events = []

    # Smooth road segments (no event)
    for _ in range(40):
        idx = np.random.randint(0, n)
        z[idx:idx+10] += np.random.normal(0, 0.02, 10)
        events.extend([(t[i], 'smooth') for i in range(idx, min(idx+10, n))])

    # Minor bumps
    for _ in range(25):
        idx = np.random.randint(0, n)
        bump = np.array([0, 0.3, 0.8, 1.2, 0.8, 0.3, 0])
        end = min(idx + len(bump), n)
        z[idx:end] += bump[:end-idx]
        events.extend([(t[i], 'minor_bump') for i in range(idx, end)])

    # Potholes
    for _ in range(15):
        idx = np.random.randint(0, n)
        pothole = np.array([0, 0.5, 1.5, 2.8, 3.5, 2.8, 1.5, 0.5, 0])
        end = min(idx + len(pothole), n)
        z[idx:end] += pothole[:end-idx]
        events.extend([(t[i], 'pothole') for i in range(idx, end)])

    # Severe potholes
    for _ in range(5):
        idx = np.random.randint(0, n)
        severe = np.array([0, 1.0, 3.0, 5.5, 7.0, 5.5, 3.0, 1.0, 0])
        end = min(idx + len(severe), n)
        z[idx:end] += severe[:end-idx]
        events.extend([(t[i], 'severe_pothole') for i in range(idx, end)])

    x = np.random.normal(0, 0.1, n)
    y = np.random.normal(9.8, 0.05, n)

    df = pd.DataFrame({
        'time': t,
        'acc_x': x,
        'acc_y': y,
        'acc_z': z,
        'latitude': lat,
        'longitude': lon
    })

    df.to_csv('data/raw_accelerometer.csv', index=False)
    print(f"✅ Simulated data saved: {len(df)} rows")
    print(f"   Duration: {duration_seconds}s | Sample rate: {sample_rate}Hz")
    return df

if __name__ == "__main__":
    generate_ride_data()

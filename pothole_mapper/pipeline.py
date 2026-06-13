import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import os

# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────
def load_data(path='data/raw_accelerometer.csv'):
    df = pd.read_csv(path)
    print(f"✅ Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head())
    return df

# ─────────────────────────────────────────────
# STEP 2: FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df, window=50):
    df = df.copy()

    # Magnitude of acceleration
    df['acc_magnitude'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)

    # Jerk = rate of change of acceleration
    df['jerk_z'] = df['acc_z'].diff().fillna(0)
    df['jerk_mag'] = df['acc_magnitude'].diff().fillna(0)

    # Rolling window features (captures patterns over time)
    df['roll_mean_z']   = df['acc_z'].rolling(window).mean().fillna(0)
    df['roll_std_z']    = df['acc_z'].rolling(window).std().fillna(0)
    df['roll_max_z']    = df['acc_z'].rolling(window).max().fillna(0)
    df['roll_min_z']    = df['acc_z'].rolling(window).min().fillna(0)
    df['roll_mean_mag'] = df['acc_magnitude'].rolling(window).mean().fillna(0)
    df['roll_std_mag']  = df['acc_magnitude'].rolling(window).std().fillna(0)
    df['roll_max_jerk'] = df['jerk_z'].abs().rolling(window).max().fillna(0)

    # Peak detection flag
    df['is_peak'] = (df['acc_z'] > df['acc_z'].mean() + 2 * df['acc_z'].std()).astype(int)

    print(f"✅ Features engineered: {df.shape[1]} total columns")
    return df

# ─────────────────────────────────────────────
# STEP 3: AUTO-LABEL DATA (rule-based)
# ─────────────────────────────────────────────
def auto_label(df):
    df = df.copy()
    z = df['acc_z'].abs()
    conditions = [
        z >= 5.0,
        (z >= 2.5) & (z < 5.0),
        (z >= 0.8) & (z < 2.5),
        z < 0.8
    ]
    labels = ['severe_pothole', 'pothole', 'minor_bump', 'smooth']
    df['label'] = np.select(conditions, labels, default='smooth')

    print("\n📊 Label Distribution:")
    print(df['label'].value_counts())
    return df

# ─────────────────────────────────────────────
# STEP 4: TRAIN MODEL
# ─────────────────────────────────────────────
def train_model(df):
    features = [
        'acc_x', 'acc_y', 'acc_z', 'acc_magnitude',
        'jerk_z', 'jerk_mag',
        'roll_mean_z', 'roll_std_z', 'roll_max_z', 'roll_min_z',
        'roll_mean_mag', 'roll_std_mag', 'roll_max_jerk',
        'is_peak'
    ]

    le = LabelEncoder()
    df['label_enc'] = le.fit_transform(df['label'])

    X = df[features]
    y = df['label_enc']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    acc = (y_pred == y_test).mean()
    print(f"✅ Accuracy: {acc:.2%}")

    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/pothole_model.pkl')
    joblib.dump(le, 'models/label_encoder.pkl')
    joblib.dump(features, 'models/feature_names.pkl')
    print("\n✅ Model saved to models/")

    return model, le, features, X_test, y_test, y_pred

# ─────────────────────────────────────────────
# STEP 5: ROAD HEALTH SCORE
# ─────────────────────────────────────────────
def compute_road_health_score(df):
    severity_map = {
        'smooth': 0,
        'minor_bump': 1,
        'pothole': 3,
        'severe_pothole': 6
    }
    df['severity_score'] = df['label'].map(severity_map)
    total_score = df['severity_score'].sum()
    max_possible = len(df) * 6
    health_pct = 100 - (total_score / max_possible * 100)
    grade = 'A' if health_pct >= 85 else 'B' if health_pct >= 70 else 'C' if health_pct >= 50 else 'D'

    print(f"\n🏆 Road Health Score: {health_pct:.1f}/100  [Grade: {grade}]")
    return round(health_pct, 1), grade

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    df = engineer_features(df)
    df = auto_label(df)
    model, le, features, X_test, y_test, y_pred = train_model(df)
    score, grade = compute_road_health_score(df)
    df.to_csv('data/processed_data.csv', index=False)
    print("\n✅ Processed data saved to data/processed_data.csv")

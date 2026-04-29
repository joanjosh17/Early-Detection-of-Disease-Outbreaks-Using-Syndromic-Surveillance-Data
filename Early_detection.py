# =========================================
# 1. IMPORT LIBRARIES
# =========================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

np.random.seed(42)

# =========================================
# 2. GENERATE SYNTHETIC SYNDROMIC DATA
# =========================================

days = 365 * 2  # 2 years of daily data
regions = 5

date_range = pd.date_range(start="2023-01-01", periods=days)

data_list = []

for region in range(regions):
    base_fever = np.random.normal(50, 10, days)
    base_cough = np.random.normal(60, 12, days)
    base_fatigue = np.random.normal(40, 8, days)

    # Introduce seasonal trend
    seasonal = 10 * np.sin(np.linspace(0, 3*np.pi, days))

    # Introduce outbreak spikes
    outbreak_days = np.random.choice(range(days), size=10, replace=False)

    fever = base_fever + seasonal
    cough = base_cough + seasonal
    fatigue = base_fatigue + seasonal

    outbreak_flag = np.zeros(days)

    for d in outbreak_days:
        spike = np.random.randint(30, 80)
        fever[d:d+3] += spike
        cough[d:d+3] += spike
        fatigue[d:d+3] += spike
        outbreak_flag[d:d+3] = 1

    df_region = pd.DataFrame({
        "date": date_range,
        "region": region,
        "fever_cases": fever.clip(0),
        "cough_cases": cough.clip(0),
        "fatigue_cases": fatigue.clip(0),
        "outbreak": outbreak_flag
    })

    data_list.append(df_region)

data = pd.concat(data_list).reset_index(drop=True)

# =========================================
# 3. FEATURE ENGINEERING
# =========================================

data["total_cases"] = (
    data["fever_cases"] +
    data["cough_cases"] +
    data["fatigue_cases"]
)

# Rolling averages (trend detection)
data["rolling_mean_7"] = data.groupby("region")["total_cases"].transform(lambda x: x.rolling(7).mean())
data["rolling_std_7"] = data.groupby("region")["total_cases"].transform(lambda x: x.rolling(7).std())

data.fillna(method="bfill", inplace=True)

# =========================================
# 4. EXPLORATORY DATA ANALYSIS
# =========================================

plt.figure(figsize=(12, 5))
sns.lineplot(data=data[data["region"] == 0], x="date", y="total_cases")
plt.title("Total Cases Over Time (Region 0)")
plt.show()

# =========================================
# 5. ANOMALY DETECTION (UNSUPERVISED)
# =========================================

features = ["fever_cases", "cough_cases", "fatigue_cases", "rolling_mean_7", "rolling_std_7"]

iso_model = IsolationForest(contamination=0.05)
data["anomaly"] = iso_model.fit_predict(data[features])

# Convert anomaly labels (-1 = anomaly)
data["anomaly"] = data["anomaly"].map({1: 0, -1: 1})

# =========================================
# 6. CLASSIFICATION MODEL (SUPERVISED)
# =========================================

X = data[features]
y = data["outbreak"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = RandomForestClassifier(n_estimators=100)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

# =========================================
# 7. EVALUATION
# =========================================

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================================
# 8. VISUALIZE ANOMALIES
# =========================================

plt.figure(figsize=(12, 5))
subset = data[data["region"] == 0]

plt.plot(subset["date"], subset["total_cases"], label="Total Cases")
plt.scatter(
    subset["date"][subset["anomaly"] == 1],
    subset["total_cases"][subset["anomaly"] == 1],
    color="red",
    label="Anomalies"
)

plt.legend()
plt.title("Anomaly Detection (Region 0)")
plt.show()

# =========================================
# 9. SAVE DATASET
# =========================================

data.to_csv("synthetic_syndromic_surveillance_data.csv", index=False)
print("\nDataset saved successfully.")
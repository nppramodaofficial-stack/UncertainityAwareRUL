# ==============================
# 0. SETUP (IMPORTANT FIXES)
# ==============================
import torch
import functools
import torch.serialization

torch.serialization.add_safe_globals([getattr])
torch.serialization.add_safe_globals([functools.partial])

import matplotlib
matplotlib.use('Agg')

# ==============================
# 1. IMPORTS
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.dataset.common import ListDataset

import warnings
warnings.filterwarnings("ignore")

# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None)

cols = ['engine_id', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
df.columns = cols

df = df.loc[:, df.nunique() > 2]

# ==============================
# 3. CREATE RUL
# ==============================
max_cycle = df.groupby('engine_id')['cycle'].transform('max')
df['RUL'] = (max_cycle - df['cycle']).clip(upper=125)

# ==============================
# 4. SENSOR SELECTION
# ==============================
sensors = ['s2', 's3', 's4', 's7', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']

# ==============================
# 5. NORMALIZATION
# ==============================
scaler = StandardScaler()
df[sensors] = scaler.fit_transform(df[sensors])

# ==============================
# 6. DEEPAR DATA PREP
# ==============================
prediction_length = 30
train_data = []

for _, group in df.groupby("engine_id"):
    for sensor in sensors:
        series = group[sensor].values.astype(float)

        if len(series) > prediction_length:
            train_data.append({
                "start": pd.Timestamp("2000-01-01"),
                "target": series[:-prediction_length]
            })

train_ds = ListDataset(train_data, freq="1D")

# ==============================
# 7. TRAIN DEEPAR
# ==============================
estimator = DeepAREstimator(
    prediction_length=prediction_length,
    freq="1D",
    batch_size=32,
    trainer_kwargs={"max_epochs": 10}
)

predictor = estimator.train(training_data=train_ds)

# ==============================
# 8. FEATURE EXTRACTION (FIXED - SLIDING WINDOW)
# ==============================
feature_rows = []

for engine_id, group in df.groupby("engine_id"):

    for t in range(30, len(group)-5, 5):

        row = {}
        sub = group.iloc[:t]

        for sensor in sensors:
            series = sub[sensor].values.astype(float)
            x = np.arange(len(series))

            slope = np.polyfit(x, series, 1)[0]
            variance = np.var(series)
            last_val = series[-1]

            window = series[-20:] if len(series) >= 20 else series
            wx = np.arange(len(window))
            window_slope = np.polyfit(wx, window, 1)[0]

            velocity = np.mean(np.gradient(series))
            acceleration = np.mean(np.gradient(np.gradient(series)))

            row[f"{sensor}_slope"] = slope
            row[f"{sensor}_var"] = variance
            row[f"{sensor}_last"] = last_val
            row[f"{sensor}_win_slope"] = window_slope
            row[f"{sensor}_vel"] = velocity
            row[f"{sensor}_acc"] = acceleration

        row["engine_id"] = engine_id
        row["RUL"] = group["RUL"].values[t]

        feature_rows.append(row)

feature_df = pd.DataFrame(feature_rows)

# ==============================
# 9. DEEPAR UNCERTAINTY FEATURES
# ==============================
uncertainty_dict = {}

for engine_id, group in df.groupby("engine_id"):
    row_uncertainty = []

    for sensor in sensors:
        series = group[sensor].values.astype(float)

        if len(series) > prediction_length:
            test_ds = ListDataset([{
                "start": pd.Timestamp("2000-01-01"),
                "target": series
            }], freq="1D")

            forecast = list(predictor.predict(test_ds))[0]

            uncertainty = np.mean(
                forecast.quantile(0.9) - forecast.quantile(0.1)
            )
        else:
            uncertainty = 0

        row_uncertainty.append(uncertainty)

    uncertainty_dict[engine_id] = row_uncertainty

# attach uncertainty to all rows
uncertainty_features = []
for _, row in feature_df.iterrows():
    uncertainty_features.append(uncertainty_dict[row["engine_id"]])

uncertainty_df = pd.DataFrame(
    uncertainty_features,
    columns=[f"{s}_uncertainty" for s in sensors]
)

feature_df = pd.concat([feature_df.reset_index(drop=True), uncertainty_df], axis=1)

# ==============================
# 10. TRAIN-TEST SPLIT (FIXED)
# ==============================
engine_ids = feature_df["engine_id"].unique()

train_ids = engine_ids[:80]
test_ids = engine_ids[80:]

train_df = feature_df[feature_df["engine_id"].isin(train_ids)]
test_df = feature_df[feature_df["engine_id"].isin(test_ids)]

X_train = train_df.drop(["RUL", "engine_id"], axis=1)
y_train = train_df["RUL"]

X_test = test_df.drop(["RUL", "engine_id"], axis=1)
y_test = test_df["RUL"]

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

# ==============================
# 11. XGBOOST TRAINING
# ==============================
model = XGBRegressor(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.2,
    reg_lambda=2,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
print(" Final Hybrid MAE:", mae)

# ==============================
# 12. VISUALIZATION
# ==============================
print("\n Generating plot...")

plt.figure(figsize=(12, 6))

plt.plot(y_test.values[:100], label="Actual RUL", color='green')
plt.plot(y_pred[:100], label="Predicted RUL", color='red', linestyle='--')

plt.title("RUL Prediction (Hybrid Model)")
plt.xlabel("Samples")
plt.ylabel("RUL")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("RUL_Final.png", dpi=300)

print("✅ Plot saved as RUL_Final.png")
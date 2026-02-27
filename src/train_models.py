import pandas as pd
import numpy as np
import os
import joblib
import json

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    accuracy_score,
    confusion_matrix,
    silhouette_score
)

os.makedirs("models", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("dataset/synthetic_crop_data.csv")

# ----------------------------
# Encode categorical columns
# ----------------------------
label_encoders = {}
categorical_cols = ["Soil_Type", "Pesticide_Usage", "Season"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

suitability_encoder = LabelEncoder()
df["Suitability"] = suitability_encoder.fit_transform(df["Suitability"])
label_encoders["Suitability"] = suitability_encoder

joblib.dump(label_encoders, "models/label_encoders.pkl")

metrics_data = {}

# ======================================================
# 1️⃣ Linear Regression – Yield Prediction
# ======================================================

print("\n===== Linear Regression =====")

X_reg = df.drop(["Crop_Yield_ton_per_hectare", "Crop_Health", "Suitability"], axis=1)
y_reg = df["Crop_Yield_ton_per_hectare"]

X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

scaler_reg = StandardScaler()
X_train_scaled = scaler_reg.fit_transform(X_train)
X_test_scaled = scaler_reg.transform(X_test)

lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)

y_pred = lin_model.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("R2 Score:", round(r2, 4))
print("MSE:", round(mse, 4))

joblib.dump(lin_model, "models/linear_reg_model.pkl")
joblib.dump(scaler_reg, "models/scaler_reg.pkl")

metrics_data["linear_regression"] = {
    "r2_score": round(r2, 4),
    "mse": round(mse, 4)
}

# ======================================================
# 2️⃣ Logistic Regression – Crop Health
# ======================================================

print("\n===== Logistic Regression =====")

X_log = df.drop(["Crop_Health", "Crop_Yield_ton_per_hectare", "Suitability"], axis=1)
y_log = df["Crop_Health"]

X_train, X_test, y_train, y_test = train_test_split(X_log, y_log, test_size=0.2, random_state=42)

poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

scaler_log = StandardScaler()
X_train_scaled = scaler_log.fit_transform(X_train_poly)
X_test_scaled = scaler_log.transform(X_test_poly)

log_model = LogisticRegression(max_iter=3000)
log_model.fit(X_train_scaled, y_train)

y_pred = log_model.predict(X_test_scaled)
acc_log = accuracy_score(y_test, y_pred)

print("Accuracy:", round(acc_log, 4))

joblib.dump(log_model, "models/logistic_model.pkl")
joblib.dump(scaler_log, "models/scaler_log.pkl")
joblib.dump(poly, "models/poly_transform.pkl")

metrics_data["logistic_regression"] = {
    "accuracy": round(acc_log, 4)
}

# ======================================================
# 3️⃣ KNN – Suitability
# ======================================================

print("\n===== KNN Classification =====")

X_knn = df.drop(["Suitability"], axis=1)
y_knn = df["Suitability"]

X_train, X_test, y_train, y_test = train_test_split(X_knn, y_knn, test_size=0.2, random_state=42)

scaler_knn = StandardScaler()
X_train_scaled = scaler_knn.fit_transform(X_train)
X_test_scaled = scaler_knn.transform(X_test)

param_grid = {
    "n_neighbors": [3,5,7,9,11,13],
    "weights": ["uniform", "distance"]
}

grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid.fit(X_train_scaled, y_train)

best_knn = grid.best_estimator_
y_pred = best_knn.predict(X_test_scaled)
acc_knn = accuracy_score(y_test, y_pred)

print("Best Params:", grid.best_params_)
print("Accuracy:", round(acc_knn, 4))

joblib.dump(best_knn, "models/knn_model.pkl")
joblib.dump(scaler_knn, "models/scaler_knn.pkl")

metrics_data["knn"] = {
    "accuracy": round(acc_knn, 4),
    "best_params": grid.best_params_
}

# ======================================================
# 4️⃣ KMeans – Clustering
# ======================================================

print("\n===== KMeans Clustering =====")

cluster_features = df[["Rainfall_mm", "Fertilizer_kg", "Crop_Yield_ton_per_hectare"]]

scaler_cluster = StandardScaler()
cluster_scaled = scaler_cluster.fit_transform(cluster_features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=30)
kmeans.fit(cluster_scaled)

labels = kmeans.labels_
sil_score = silhouette_score(cluster_scaled, labels)

print("Silhouette Score:", round(sil_score, 4))

joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler_cluster, "models/scaler_cluster.pkl")

metrics_data["kmeans"] = {
    "silhouette_score": round(sil_score, 4)
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics_data, f, indent=4)

print("\n✅ High-Accuracy Required Models Trained Successfully!")
print("Metrics saved to models/metrics.json")
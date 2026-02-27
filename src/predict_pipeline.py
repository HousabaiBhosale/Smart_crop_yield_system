import joblib
import numpy as np
import pandas as pd
import os

class CropPredictor:

    def __init__(self):
        # Explicit feature definition to ensure order consistency
        self.feature_columns = [
            "Soil_Type", "Rainfall_mm", "Temperature_C", "Humidity_percent",
            "Fertilizer_kg", "Pesticide_Usage", "Irrigation_Hours",
            "Previous_Yield", "Season"
        ]
        
        # Cluster-specific features
        self.cluster_features = ["Rainfall_mm", "Fertilizer_kg", "Crop_Yield_ton_per_hectare"]

        # Load models
        try:
            self.lin_model = joblib.load("models/linear_reg_model.pkl")
            self.log_model = joblib.load("models/logistic_model.pkl")
            self.knn_model = joblib.load("models/knn_model.pkl")
            self.kmeans_model = joblib.load("models/kmeans_model.pkl")

            self.scaler_reg = joblib.load("models/scaler_reg.pkl")
            self.scaler_log = joblib.load("models/scaler_log.pkl")
            self.scaler_knn = joblib.load("models/scaler_knn.pkl")
            self.scaler_cluster = joblib.load("models/scaler_cluster.pkl")

            self.label_encoders = joblib.load("models/label_encoders.pkl")
            self.poly = joblib.load("models/poly_transform.pkl")
        except Exception as e:
            raise RuntimeError(f"Error loading models: {str(e)}")

    def validate_input(self, data_dict):
        """Validate core fields and provide defaults for metadata."""
        core_keys = ["soil", "rainfall", "temperature", "humidity", 
                     "fertilizer", "pesticide", "irrigation", "previous_yield", "season"]
        metadata_keys = ["field_area", "crop_type", "experience", "soil_ph", "organic_matter"]
        
        missing_core = [k for k in core_keys if k not in data_dict]
        if missing_core:
            raise ValueError(f"Missing core input data: {', '.join(missing_core)}")
            
        # Set defaults for optional metadata if missing
        defaults = {
            "field_area": 1.0,
            "crop_type": "Unknown",
            "experience": 0,
            "soil_ph": 7.0,
            "organic_matter": 2.0
        }
        for k in metadata_keys:
            if k not in data_dict:
                data_dict[k] = defaults[k]

    def prepare_features(self, data_dict):
        """Encode and order features for scaling and prediction."""
        soil = self.label_encoders["Soil_Type"].transform([data_dict["soil"]])[0]
        pesticide = self.label_encoders["Pesticide_Usage"].transform([data_dict["pesticide"]])[0]
        season = self.label_encoders["Season"].transform([data_dict["season"]])[0]

        # Order must strictly follow training:
        # [Soil_Type, Rainfall_mm, Temperature_C, Humidity_percent, Fertilizer_kg, 
        # Pesticide_Usage, Irrigation_Hours, Previous_Yield, Season]
        return np.array([[
            soil,
            float(data_dict["rainfall"]),
            float(data_dict["temperature"]),
            float(data_dict["humidity"]),
            float(data_dict["fertilizer"]),
            pesticide,
            float(data_dict["irrigation"]),
            float(data_dict["previous_yield"]),
            season
        ]])

    def predict(self, data_dict):
        self.validate_input(data_dict)
        features = self.prepare_features(data_dict)
        
        # 1. Linear Regression (Yield)
        yield_scaled = self.scaler_reg.transform(features)
        yield_pred = self.lin_model.predict(yield_scaled)[0]
        yield_pred_final = round(max(0, yield_pred), 2)

        # 2. Logistic Regression (Health)
        health_features_poly = self.poly.transform(features)
        health_scaled = self.scaler_log.transform(health_features_poly)
        health_pred = self.log_model.predict(health_scaled)[0]
        health_label = "Healthy" if health_pred == 1 else "Unhealthy"
        health_prob = self.log_model.predict_proba(health_scaled)[0][1]

        # 3. KNN (Suitability)
        # Order for KNN includes prediction: [Features..., Crop_Health, Crop_Yield]
        knn_input = np.hstack([features, [[health_pred, yield_pred]]])
        suit_scaled = self.scaler_knn.transform(knn_input)
        suit_pred = self.knn_model.predict(suit_scaled)[0]
        suit_label = self.label_encoders["Suitability"].inverse_transform([suit_pred])[0]
        
        suit_probs = self.knn_model.predict_proba(suit_scaled)[0]
        suit_classes = self.label_encoders["Suitability"].classes_
        suit_probs_dict = {cls: round(float(prob), 4) for cls, prob in zip(suit_classes, suit_probs)}

        # 4. KMeans (Productivity Clustering)
        # Order: [Rainfall, Fertilizer, Yield]
        cluster_input = np.array([[float(data_dict["rainfall"]), 
                                   float(data_dict["fertilizer"]), 
                                   yield_pred]])
        cluster_scaled = self.scaler_cluster.transform(cluster_input)
        cluster = self.kmeans_model.predict(cluster_scaled)[0]
        cluster_labels = ["Low Productivity", "Moderate Productivity", "High Productivity"]
        cluster_label = cluster_labels[cluster]

        return {
            "yield": yield_pred_final,
            "health": health_label,
            "health_prob": round(float(health_prob), 4),
            "suitability": suit_label,
            "suitability_probs": suit_probs_dict,
            "cluster": cluster_label,
            "raw_input": data_dict
        }

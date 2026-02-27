import pandas as pd
import numpy as np
import random
import os

# Ensure dataset folder exists
os.makedirs("dataset", exist_ok=True)

np.random.seed(42)
random.seed(42)

n = 1500

soil_types = ['Sandy', 'Clay', 'Loamy']
seasons = ['Kharif', 'Rabi', 'Summer']
pesticide_levels = ['Low', 'Medium', 'High']

data = []

for _ in range(n):

    soil = random.choice(soil_types)
    rainfall = np.random.uniform(400, 1700)
    temperature = np.random.uniform(18, 35)
    humidity = np.random.uniform(40, 85)
    fertilizer = np.random.uniform(30, 220)
    pesticide = random.choice(pesticide_levels)
    irrigation = np.random.uniform(3, 10)
    previous_yield = np.random.uniform(2, 4.5)
    season = random.choice(seasons)

    # Soil productivity bonus
    soil_bonus = {
        'Sandy': -0.2,
        'Clay': 0.3,
        'Loamy': 0.6
    }[soil]

    # Seasonal effect
    season_bonus = {
        'Kharif': 0.6,
        'Rabi': 0.8,
        'Summer': -0.2
    }[season]

    # 🔥 PURE LINEAR RELATIONSHIP (NO CLIPPING)
    crop_yield = (
        0.002 * rainfall +
        0.02 * fertilizer +
        0.8 * previous_yield -
        0.02 * temperature +
        0.03 * humidity +
        soil_bonus +
        season_bonus +
        np.random.normal(0, 0.03)   # very low noise
    )

    crop_yield = round(crop_yield, 2)

    # Balanced linear health rule
    health_score = (
        0.4 * previous_yield +
        0.002 * rainfall +
        0.02 * fertilizer -
        0.02 * temperature +
        0.02 * humidity
    )

    health = 1 if health_score > 6 else 0

    # Clear suitability separation
    if crop_yield >= 6:
        suitability = "High"
    elif crop_yield >= 4:
        suitability = "Medium"
    else:
        suitability = "Low"

    data.append([
        soil, rainfall, temperature, humidity,
        fertilizer, pesticide, irrigation,
        previous_yield, season,
        crop_yield, health, suitability
    ])

columns = [
    "Soil_Type", "Rainfall_mm", "Temperature_C", "Humidity_percent",
    "Fertilizer_kg", "Pesticide_Usage", "Irrigation_Hours",
    "Previous_Yield", "Season",
    "Crop_Yield_ton_per_hectare",
    "Crop_Health", "Suitability"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("dataset/synthetic_crop_data.csv", index=False)

print("✅ FINAL Optimized Dataset Generated Successfully!")
print(df.head())
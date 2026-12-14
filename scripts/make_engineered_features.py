"""Derive the 26 engineered features (Supplementary Table S1) from the cleaned Kaggle data."""
import numpy as np, pandas as pd
from config import DATA

def engineered(t):
    rel = ["fertilizer_kg_per_ha", "pesticide_litre_per_ha", "water_use_m3_per_ha", "annual_rainfall_mm",
           "avg_temperature_c", "operational_cost_usd_per_ha"]
    tr = t[t.year <= 2040]                                   # crop means and SDs from 2020-2040
    cm, cs = tr.groupby("crop")[rel].mean(), tr.groupby("crop")[rel].std()
    z = {c: (t[c] - t.crop.map(cm[c])) / t.crop.map(cs[c]) for c in rel}
    f = pd.DataFrame(index=t.index)
    f["aridity_index"] = t.annual_rainfall_mm / (t.avg_temperature_c + 10)
    f["heat_stress_deg"] = (t.avg_temperature_c - 30).clip(lower=0)
    f["water_to_rain_ratio"] = t.water_use_m3_per_ha / t.annual_rainfall_mm
    f["fert_pest_ratio"] = t.fertilizer_kg_per_ha / t.pesticide_litre_per_ha
    f["tech_index"] = (t.ai_adoption_score / 100 + t.mechanization_index / 100 + t.satellite_monitoring_score / 100
                       + t.iot_sensor_density_per_ha / 28 + t.drone_usage_hours_per_month / 21) / 5
    f["ai_x_climate"] = t.ai_adoption_score * t.climate_stress_index / 100
    f["ai_x_disease"] = t.ai_adoption_score * t.disease_risk_score / 100
    f["bio_risk"] = (t.disease_risk_score + t.pest_risk_score) / 2
    f["composite_stress"] = (t.climate_stress_index + t.disease_risk_score + t.pest_risk_score) / 3
    f["stress_buffer"] = t.ai_adoption_score - t.climate_stress_index
    f["log_farm_size"] = np.log(t.farm_size_hectares)
    f["moisture_per_rain"] = t.soil_moisture_percent / (t.annual_rainfall_mm / 100)
    for c in rel: f["z_" + c] = z[c]
    sc = lambda s: (s - s.min()) / (s.max() - s.min())
    f["iks_low_input"] = -(z["fertilizer_kg_per_ha"] + z["pesticide_litre_per_ha"]) / 2
    f["iks_water_frugal"] = -z["water_use_m3_per_ha"]
    f["iks_rainfed_flag"] = (t.irrigation_type == "Rainfed").astype(int)
    f["iks_traditional_flag"] = (t.farm_type == "Traditional").astype(int)
    f["iks_low_mechanisation"] = 1 - t.mechanization_index / 100
    f["iks_moisture_conservation"] = t.soil_moisture_percent * (1 - np.clip(t.water_use_m3_per_ha / t.water_use_m3_per_ha.max(), 0, 1))
    f["iks_practice_score"] = pd.concat([sc(f.iks_low_input), sc(f.iks_water_frugal), f.iks_rainfed_flag,
                                         f.iks_traditional_flag, f.iks_low_mechanisation], axis=1).mean(axis=1)
    f["iks_hybrid_index"] = f.iks_practice_score * f.tech_index
    return f

if __name__ == "__main__":
    t = pd.read_csv(DATA + "/modern_agriculture_ai_crop_production_cleaned.csv")
    out = pd.concat([t[["record_id"]], engineered(t)], axis=1)
    out.to_csv(DATA + "/engineered_features_dataset.csv", index=False)
    print("wrote", out.shape, "to", DATA + "/engineered_features_dataset.csv")

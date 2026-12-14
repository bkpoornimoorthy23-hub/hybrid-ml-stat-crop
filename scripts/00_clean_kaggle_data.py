"""Clean the Kaggle download (modern_agriculture_ai_crop_production_2020_2050.csv, 75,000 x 36) into
modern_agriculture_ai_crop_production_cleaned.csv (75,000 x 43): recode missing AI system, run integrity checks,
and add seven 0/1 flag columns. No rows are removed."""
import numpy as np, pandas as pd
from config import DATA

def clean(df):
    # 1. Missing values: only ai_system_used is blank, and blanks track low AI adoption -> "No AI system"
    df = df.copy()
    df["ai_system_used"] = df.ai_system_used.fillna("No AI system")
    # 2. Logically odd but possible combinations are flagged, not deleted
    df["flag_manual_stack_with_ai"] = ((df.technology_stack == "Manual") & (df.ai_system_used != "No AI system")).astype(int)
    df["flag_traditional_full_ai"] = ((df.farm_type == "Traditional") & (df.technology_stack == "Full AI + IoT + Drone")).astype(int)
    df["flag_controlled_env_rainfed"] = (df.farm_type.isin(["Greenhouse", "Vertical Farm"]) & (df.irrigation_type == "Rainfed")).astype(int)
    df["flag_hydroponic_traditional"] = ((df.irrigation_type == "Hydroponic") & (df.farm_type == "Traditional")).astype(int)
    df["flag_noai_high_adoption"] = ((df.ai_system_used == "No AI system") & (df.ai_adoption_score >= 70)).astype(int)
    df["flag_ai_low_adoption"] = ((df.ai_system_used != "No AI system") & (df.ai_adoption_score <= 10)).astype(int)
    z = df.groupby("crop").yield_ton_per_ha.transform(lambda s: (s - s.mean()) / s.std())
    df["flag_yield_outlier_z4"] = (z.abs() > 4).astype(int)
    return df

def checks(df):
    n = len(df)
    out = {"rows": n, "full_duplicates": int(df.duplicated().sum()), "duplicate_record_id": int(df.record_id.duplicated().sum()),
           "duplicates_excluding_id": int(df.drop(columns="record_id").duplicated().sum()),
           "year_outside_2020_2050": int((~df.year.between(2020, 2050)).sum())}
    for c in ["ai_adoption_score", "mechanization_index", "satellite_monitoring_score", "climate_stress_index",
              "disease_risk_score", "pest_risk_score", "sustainability_score", "soil_moisture_percent"]:
        out[c + "_outside_0_100"] = int((~df[c].between(0, 100)).sum())
    prod = df.yield_ton_per_ha * df.farm_size_hectares
    out["production_vs_yield_x_size_rows_off_1pct"] = int((((prod - df.production_tons).abs() / df.production_tons) > 0.01).sum())
    rev = df.production_tons * df.market_price_usd_per_ton
    out["revenue_vs_production_x_price_rows_off_1pct"] = int((((rev - df.revenue_usd).abs() / df.revenue_usd) > 0.01).sum())
    out["countries_in_more_than_one_region"] = int((df.groupby("country").region.nunique() > 1).sum())
    return out

if __name__ == "__main__":
    raw = pd.read_csv(DATA + "/modern_agriculture_ai_crop_production_2020_2050.csv")
    print("missing cells before:", int(raw.isna().sum().sum()))
    print(checks(raw))
    df = clean(raw)
    fl = [c for c in df.columns if c.startswith("flag_")]
    print("flag counts:", df[fl].sum().to_dict(), "| missing cells after:", int(df.isna().sum().sum()), "| shape:", df.shape)
    df.to_csv(DATA + "/modern_agriculture_ai_crop_production_cleaned.csv", index=False)

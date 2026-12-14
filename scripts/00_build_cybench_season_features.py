"""Build cybench_season_features.csv (one row per crop x region x harvest year) from CY-Bench v1.10.

Input: cybench-data.zip from https://doi.org/10.5281/zenodo.17279151 (6.2 GB), unzipped so that
WORK/.cache/cybench/cybench-data/{maize,wheat}/<country>/<variable>_<crop>_<country>.csv exist.
Each predictor is aggregated over the region's growing season (start to end of season in CY-Bench's
crop calendar). A season that crosses New Year counts towards the year it ends in (the harvest year).
Seasons with less than 90% weather coverage are dropped, and Mexico's white and yellow maize
are merged into one yield weighted by harvested area."""
import os, glob, numpy as np, pandas as pd
from config import WORK

BASE = f"{WORK}/.cache/cybench/cybench-data"; PARTS = f"{WORK}/.cache/cybench/parts"; OUT = f"{WORK}/.cache/cybench"
os.makedirs(PARTS, exist_ok=True)

def season_year(df, cal):
    """Assign each dated row to its season (harvest) year using the region's sos/eos (day of year)."""
    d = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    doy = d.dt.dayofyear.to_numpy(); yr = d.dt.year.to_numpy()
    m = df[["adm_id"]].merge(cal, on="adm_id", how="left")
    sos, eos = m["sos"].to_numpy(), m["eos"].to_numpy()
    same = sos <= eos
    sy = np.where(same, np.where((doy >= sos) & (doy <= eos), yr, -1),
                  np.where(doy >= sos, yr + 1, np.where(doy <= eos, yr, -1)))
    sy = np.where(np.isnan(sos), -1, sy)
    out = df.drop(columns=["date", "crop_name"], errors="ignore"); out["year"] = sy
    return out[out.year > 0]

def p90(x): return np.nanpercentile(x, 90) if x.notna().any() else np.nan

def small(path, cal, var, aggs):
    df = pd.read_csv(path, usecols=["adm_id", "date", var], dtype={"adm_id": str})
    s = season_year(df[df.adm_id.isin(cal.adm_id)], cal)
    g = s.groupby(["adm_id", "year"])[var].agg(aggs)
    g.columns = [f"{var}_{a if isinstance(a, str) else 'p90'}" for a in aggs]
    return g

def chunked(path, cal, cols):
    """Season sums and counts accumulated chunk by chunk (meteo and soil-moisture files are up to 3 GB)."""
    acc = []; hdr = pd.read_csv(path, nrows=0).columns; cols = [c for c in cols if c in hdr]
    for ch in pd.read_csv(path, usecols=["adm_id", "date"] + cols, dtype={"adm_id": str, **{c: "float32" for c in cols}}, chunksize=4_000_000):
        ch = ch[ch.adm_id.isin(cal.adm_id)]
        if ch.empty: continue
        s = season_year(ch, cal)
        if "tmax" in cols: s["hot30"] = (s["tmax"] > 30).astype("float32").where(s["tmax"].notna())
        v = [c for c in s.columns if c not in ("adm_id", "year")]
        acc.append(s.groupby(["adm_id", "year"]).agg(**{f"{c}__sum": (c, "sum") for c in v}, **{f"{c}__n": (c, "count") for c in v}, n_days=("year", "size")))
    return pd.concat(acc).groupby(level=[0, 1]).sum(), cols

# ---- 1. one file per crop and country
skipped = []
for crop in ["maize", "wheat"]:
    for c in sorted(os.listdir(f"{BASE}/{crop}")):
        out = f"{PARTS}/{crop}_{c}.csv"
        if os.path.exists(out): continue
        f = lambda v: f"{BASE}/{crop}/{c}/{v}_{crop}_{c}.csv"
        y = pd.read_csv(f("yield"), dtype={"adm_id": str}).rename(columns={"harvest_year": "year"})[["adm_id", "year", "yield"]].dropna(subset=["yield"])
        cal = pd.read_csv(f("crop_calendar"), dtype={"adm_id": str})[["adm_id", "sos", "eos"]].dropna()
        cal = cal[cal.adm_id.isin(y.adm_id)]
        if cal.empty: skipped.append((crop, c)); continue
        nd = small(f("ndvi"), cal, "ndvi", ["mean", "max", p90])
        fp = small(f("fpar"), cal, "fpar", ["mean", "max"])
        mg, mcols = chunked(f("meteo"), cal, ["tavg", "tmax", "prec", "rad", "cwb", "et0"])
        met = pd.DataFrame(index=mg.index)
        for v in [x for x in ["tavg", "tmax", "rad", "cwb", "et0"] if x in mcols]: met[f"{v}_mean"] = mg[f"{v}__sum"] / mg[f"{v}__n"]
        met["tmax_days_gt30"] = mg["hot30__sum"]; met["prec_total"] = mg["prec__sum"].where(mg["prec__n"] > 0)
        if "cwb" in mcols: met["cwb_total"] = mg["cwb__sum"].where(mg["cwb__n"] > 0)
        if "et0" in mcols: met["et0_total"] = mg["et0__sum"].where(mg["et0__n"] > 0)
        met["n_meteo_days"] = mg["n_days"]
        sg, scols = chunked(f("soil_moisture"), cal, ["ssm", "rsm"])
        sm = pd.DataFrame({f"{v}_mean": sg[f"{v}__sum"] / sg[f"{v}__n"] for v in scols}, index=sg.index)
        soil = pd.read_csv(f("soil"), dtype={"adm_id": str}).drop(columns=["crop_name"], errors="ignore")
        df = y.merge(nd.join([fp, met, sm], how="outer").reset_index(), on=["adm_id", "year"], how="left").merge(soil, on="adm_id", how="left").merge(cal, on="adm_id", how="left")
        df.insert(0, "country", c); df.insert(0, "crop", crop)
        df.to_csv(out, index=False); print(crop, c, len(df), flush=True)
print("skipped (no crop calendar):", skipped)

# ---- 2. combine, keep years with satellite or weather data, drop incomplete seasons
raw = pd.concat([pd.read_csv(f, dtype={"adm_id": str}) for f in sorted(glob.glob(f"{PARTS}/*.csv"))], ignore_index=True)
df = raw[raw[["ndvi_mean", "tavg_mean"]].notna().any(axis=1)].copy()
df["season_days"] = np.round(np.where(df.sos <= df.eos, df.eos - df.sos, 365 - df.sos + df.eos)).astype(int)
df = df[df.n_meteo_days >= 0.9 * df.season_days]

# ---- 3. Mexico: merge white and yellow maize into one area-weighted yield per region-year
y = pd.read_csv(f"{BASE}/maize/MX/yield_maize_MX.csv", dtype={"adm_id": str})
yw = y.assign(w=lambda t: t.harvest_area * t["yield"]).groupby(["adm_id", "harvest_year"]).agg(w=("w", "sum"), a=("harvest_area", "sum"))
yw = (yw.w / yw.a).rename("yield").reset_index().rename(columns={"harvest_year": "year"})
mk = (df.crop == "maize") & (df.country == "MX")
mx = df[mk].drop_duplicates(["adm_id", "year"]).drop(columns="yield").merge(yw, on=["adm_id", "year"])
cols = ["crop", "country", "adm_id", "year", "yield", "ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max",
        "tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_mean", "cwb_total", "et0_mean", "et0_total",
        "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "sos", "eos", "season_days", "n_meteo_days"]
out = pd.concat([df[~mk], mx], ignore_index=True)[cols].sort_values(["crop", "country", "adm_id", "year"]).reset_index(drop=True)
for c in out.select_dtypes("float").columns: out[c] = out[c].round(4)
assert out.duplicated(["crop", "adm_id", "year"]).sum() == 0
out.to_csv(f"{OUT}/cybench_season_features.csv", index=False)
out.groupby(["crop", "country"]).agg(rows=("year", "size"), regions=("adm_id", "nunique"), first_year=("year", "min"), last_year=("year", "max")).reset_index().to_csv(f"{OUT}/cybench_row_counts.csv", index=False)
print(len(out), "rows;", out.groupby("crop").size().to_dict())

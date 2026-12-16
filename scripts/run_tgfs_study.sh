#!/usr/bin/env bash
# Calibration study and TG-FS (second manuscript). Run from the repository root after the CY-Bench feature table
# (scripts/00_build_cybench_season_features.py) and, for the farm-record cells, the cleaned Kaggle file exist.
# Every script appends per-replicate rows and skips replicates already saved, so an interrupted run can be resumed.
# Results go to outputs/tgfs_study/. These runs take many hours on a laptop; NJOBS sets XGBoost threads.
set -e

# Table 1, Figure 2: fold-level tests (2,700 replicates)
python scripts/11_sim_test_calibration.py K_null 400
for b in 0.01 0.02 0.03; do python scripts/11_sim_test_calibration.py K_power 250 $b; done
python scripts/11_sim_test_calibration.py C_null_r 250
python scripts/11_sim_test_calibration.py C_null_b 400
for b in 0.10 0.13 0.16; do python scripts/11_sim_test_calibration.py C_power_b 250 $b; done
python scripts/11_sim_test_calibration.py C_label 150

# Table 2: region-level paired test
python scripts/12_sim_region_test.py null 200
for b in 0.10 0.13; do python scripts/12_sim_region_test.py power 100 $b; done
python scripts/12_sim_region_test.py label 100

# Table 3, Figure 3: TG-FS in simulation (40 replicates, run as two halves)
OUT=tgfs_sim_a.csv python scripts/13_sim_tgfs.py 0:20
OUT=tgfs_sim_b.csv python scripts/13_sim_tgfs.py 20:40

# Table 4, Figure 4: TG-FS on real data
for d in maize wheat fao; do python scripts/14_real_tgfs.py $d; done

# Summary tables and Figures 1-4
python scripts/15_tgfs_summaries_and_figures.py

# ---- Revision: ablations, stability selection, synthetic data, repeated real data, calibration sensitivity
# Ablations and stability selection on the same 40 semi-synthetic replicates (Table 4, Figure 3)
OUT=tgfs_sim_abl.csv python scripts/13_sim_tgfs.py 0:40 tgfs_fold,tgfs_nomax,tgfs_eqw,stabsel
# Synthetic grouped data with known truth and a global null (Table 5, Figure 4)
python scripts/16_sim_synthetic.py signal 0:40
python scripts/16_sim_synthetic.py null 0:40
# Ten repeated samples of the real data (Table 6, Figure 5); repeat 0 is the single run of scripts/14
for d in fao maize wheat; do python scripts/17_real_tgfs_repeated.py $d 0:10; done
# Calibration sensitivity (Table 2, Supplementary Tables S3-S4)
for v in reg100 reg1000 k10 rf wheat; do
  python scripts/18_sim_calibration_sensitivity.py $v null 200
  python scripts/18_sim_calibration_sensitivity.py $v power 150
done
# Size-adjusted power and variance check (Supplementary Tables S2-S3), summaries and Figures 3-5
python scripts/19_size_adjusted_power_and_variance.py
python scripts/20_revision_summaries.py
python scripts/21_revision_figures.py

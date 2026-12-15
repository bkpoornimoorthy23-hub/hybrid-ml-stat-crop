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

"""Run every step in order in one shared Python namespace, as in the original interactive session.
Outputs (CSV tables and PNG figures) are written to the outputs/ folder."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "outputs"); os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
STEPS = ["00_clean_kaggle_data.py", "make_engineered_features.py", "01_clean_and_screen.py", "02_study1_yield_models.py", "03_study2_disease_risk.py",
         "04_study1_tests_and_study3.py", "05_engineered_feature_ablation.py", "06_full_models_and_reruns.py",
         "07_fao_validation.py", "08_cybench_validation.py", "09_corrected_resampled_tests.py", "10_figure1_framework.py"]
only = sys.argv[1:] or STEPS
ns = {}
for s in STEPS:
    if s not in only: continue
    print(f"\n===== {s}", flush=True)
    ns = runpy.run_path(os.path.join(HERE, s), init_globals=ns, run_name="__main__" if s in ("00_clean_kaggle_data.py", "make_engineered_features.py") else s)

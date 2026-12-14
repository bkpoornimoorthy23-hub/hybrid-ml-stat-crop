"""Paths shared by all scripts. Override with the DATA_DIR and WORK_DIR environment variables."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("DATA_DIR", os.path.join(ROOT, "..", "data")))
WORK = os.path.abspath(os.environ.get("WORK_DIR", os.path.join(ROOT, "..", "work")))
os.makedirs(os.path.join(WORK, ".cache"), exist_ok=True)

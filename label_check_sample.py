"""Draw the label-check sample: 50 phishing and 50 legitimate emails from the 5,464 used in
the experiments (after duplicate removal), seed 0. Prints row numbers; the emails were read
in a private spreadsheet and the verdicts are in results/label_check.csv.
Usage: python label_check_sample.py --data DIR"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import phishing_comparison as pc
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
df, _ = pc.load(a.data); df, _ = pc.dedup(df, pc.RULES["near_dup_cutoff"])
rng = np.random.default_rng(0)
ph = sorted(rng.choice(np.where(df["label"] == 1)[0], 50, replace=False))
lg = sorted(rng.choice(np.where(df["label"] == 0)[0], 50, replace=False))
print("phishing rows:", [int(i) for i in ph]); print("legitimate rows:", [int(i) for i in lg])

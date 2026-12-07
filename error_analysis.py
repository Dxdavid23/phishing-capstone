"""Error analysis (proposal week 8): collect every misclassified test email across the ten
splits, then draw the reading samples.

  - rule false positives: 50 distinct emails, sampled with seed 0
  - rule misses:          50 distinct emails, sampled with seed 0
  - logistic regression misses: every distinct email (all of them)

Writes results/error_cases.csv (one row per sampled email, with the indicators that fired
and how many splits got it wrong) and results/error_counts.json.
Usage: python error_analysis.py --data DIR --out DIR
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import phishing_comparison as pc

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="results")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

df, _ = pc.load(a.data)
df, _ = pc.dedup(df, pc.RULES["near_dup_cutoff"])
R = pc.rule_features(df)
y = df["label"].values

wrong = {k: {} for k in ["rule_fp", "rule_fn", "lr_fp", "lr_fn"]}
for s in pc.SEEDS:
    _, _, (te, p_lr, p_rule) = pc.run_split(df, R, s)
    for i, pl, pr in zip(te, p_lr, p_rule):
        if pr == 1 and y[i] == 0: wrong["rule_fp"][i] = wrong["rule_fp"].get(i, 0) + 1
        if pr == 0 and y[i] == 1: wrong["rule_fn"][i] = wrong["rule_fn"].get(i, 0) + 1
        if pl == 1 and y[i] == 0: wrong["lr_fp"][i] = wrong["lr_fp"].get(i, 0) + 1
        if pl == 0 and y[i] == 1: wrong["lr_fn"][i] = wrong["lr_fn"].get(i, 0) + 1

counts = {k: {"distinct_emails": len(v), "split_errors": int(sum(v.values()))} for k, v in wrong.items()}
print(json.dumps(counts, indent=2))

rng = np.random.default_rng(0)
def sample(d, n):
    ids = sorted(d)
    return ids if len(ids) <= n else sorted(rng.choice(ids, size=n, replace=False).tolist())

picks = [("rule_fp", sample(wrong["rule_fp"], 50)), ("rule_fn", sample(wrong["rule_fn"], 50)),
         ("lr_fn", sample(wrong["lr_fn"], 10**6)), ("lr_fp", sample(wrong["lr_fp"], 10**6))]
rows = []
for kind, ids in picks:
    for i in ids:
        r = df.iloc[i]
        rows.append({"kind": kind, "row": int(i), "source": r["source"], "label": int(r["label"]),
                     "splits_wrong": wrong[kind][i], "date": r.get("date", ""),
                     **{c: int(R.iloc[i][c]) for c in R.columns},
                     "subject": r["subject"], "body": r["body"]})
pd.DataFrame(rows).to_csv(out / "error_cases.csv", index=False)
counts["sampled"] = {k: len(v) for k, v in picks}
counts["versions"] = pc.versions()
pc.save(out, "error_counts.json", counts)

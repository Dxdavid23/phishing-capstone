"""Procedure step 8, round 2: rerun the ten splits with the artifact_round2.json tokens removed.
Usage: python artifact_check2.py --data DIR --out DIR"""
import argparse, json, re, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np
import phishing_comparison as pc

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="results")
a = ap.parse_args()
A = json.loads((Path(__file__).parent / "artifact_round2.json").read_text())
words = A["corpus_names"] + A["dates"] + A["header_and_link_remnants"] + A["mailing_list_markers"]
pats = [re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.I),
        re.compile(A["year_regex"]), re.compile(A["underscore_lines"])]

def clean(t):
    for p in pats:
        t = p.sub(" ", t)
    return t

df, info = pc.load(a.data)
df, _ = pc.dedup(df, pc.RULES["near_dup_cutoff"])
R = pc.rule_features(df)          # rules see the original text; only the classifier input changes
df2 = df.copy()
df2["text"] = df2["text"].map(clean)
res = [pc.run_split(df2, R, s)[0] for s in pc.SEEDS]
tab = pc.summarize(res, "a2")
print(tab.to_string(index=False))
r, (lr, vec), _ = pc.run_split(df2, R, 0)
names = np.array(vec.get_feature_names_out()); o = np.argsort(lr.coef_[0])
top_p, top_l = list(names[o[::-1][:30]]), list(names[o[:30]])
print("Top phishing-side tokens after round 2:", top_p)
print("Top legitimate-side tokens after round 2:", top_l)
d0 = res[0]["discordant"]
out = {"removed": A, "summary": tab.to_dict("records"), "splits": res,
       "mcnemar_seed0": pc.mcnemar_test(d0["only_logreg_right"], d0["only_rules_right"]),
       "top_phishing": top_p, "top_legit": top_l, "versions": pc.versions()}
pc.save(Path(a.out), "artifact_round2_log.json", out)

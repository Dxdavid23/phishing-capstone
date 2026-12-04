"""Compare a rule-based detector with TF-IDF logistic regression on phishing email.

Stages (run in this order):
  inspect   columns, counts, duplicates, file hashes, near-duplicate distribution
  rules     how many emails each rule indicator can fire on (feasibility check)
  dedup     remove exact then near-duplicates, write the cleaned file
  pilot     1,000 emails at the natural class ratio, one split, both detectors
  run       ten stratified splits, both detectors, majority baseline, McNemar on seed 0
  features  top-weighted classifier tokens, then a rerun without artifact tokens

Usage: python phishing_comparison.py STAGE --data DIR [--out DIR] [--raw]
"""
import argparse, hashlib, json, platform, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "rules.json").read_text())
SEEDS = list(range(10))
C_GRID = [0.01, 0.1, 1, 10, 100]

# ---------- loading ----------

def find(data_dir, names):
    for n in names:
        p = Path(data_dir) / n
        if p.exists():
            return p
    sys.exit(f"Can't find any of {names} in {data_dir}")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load(data_dir):
    naz_p = find(data_dir, ["Nazario.csv"])
    spa_p = find(data_dir, ["SpamAssasin.csv", "SpamAssassin.csv"])
    naz = pd.read_csv(naz_p)
    spa = pd.read_csv(spa_p)
    naz["source"] = "nazario"
    spa["source"] = "spamassassin"
    info = {
        "files": {naz_p.name: sha256(naz_p), spa_p.name: sha256(spa_p)},
        "nazario_rows": len(naz), "nazario_labels": naz["label"].value_counts().to_dict(),
        "spamassassin_rows": len(spa), "spamassassin_labels": spa["label"].value_counts().to_dict(),
        "columns_nazario": list(naz.columns), "columns_spamassassin": list(spa.columns),
    }
    df = pd.concat([naz, spa[spa["label"] == 0]], ignore_index=True)
    for c in ["subject", "body"]:
        df[c] = df[c].fillna("").astype(str)
    df["text"] = (df["subject"] + " " + df["body"]).str.strip()
    df["label"] = df["label"].astype(int)
    return df, info

def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()

# ---------- near duplicates ----------

def nn_similarity(texts):
    """Cosine similarity of each email to its nearest other email (TF-IDF vectors are L2-normalised)."""
    X = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0)
    return S

def dedup(df, cutoff):
    log = {}
    before = df["label"].value_counts().to_dict()
    key = df["text"].map(norm)
    exact = key.duplicated(keep="first")
    log["exact_definition"] = "same subject + body after lowercasing and collapsing whitespace"
    log["exact_removed"] = df.loc[exact, "label"].value_counts().to_dict()
    df = df[~exact].reset_index(drop=True)

    S = nn_similarity(df["text"].tolist())
    keep = np.ones(len(df), dtype=bool)
    cross_class = 0
    labels = df["label"].values
    for i in range(len(df)):          # greedy: drop i if it matches an earlier kept email
        if not keep[i]:
            continue
        hits = np.where((S[i] >= cutoff) & (np.arange(len(df)) > i) & keep)[0]
        cross_class += int((labels[hits] != labels[i]).sum())
        keep[hits] = False
    log["near_cutoff"] = cutoff
    log["near_removed"] = df.loc[~keep, "label"].value_counts().to_dict()
    log["near_pairs_with_different_labels"] = cross_class
    df = df[keep].reset_index(drop=True)
    log["before"] = before
    log["after"] = df["label"].value_counts().to_dict()
    return df, log

# ---------- rule detector ----------

ANCHOR = re.compile(r"<a\s[^>]*href\s*=\s*[\"']?([^\"'\s>]+)[^>]*>(.*?)</a>", re.I | re.S)
URL = re.compile(r"https?://[^\s<>\"']+", re.I)
DOMAIN_IN_TEXT = re.compile(r"(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,})", re.I)
IP_HOST = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

def host(u):
    try:
        h = urlparse(u if "://" in u else "http://" + u).hostname or ""
    except ValueError:
        return ""
    return h.lower().removeprefix("www.")

def base(h):
    parts = h.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else h

def link_mismatch(body):
    for href, text in ANCHOR.findall(body):
        m = DOMAIN_IN_TEXT.search(re.sub(r"<[^>]+>", "", text))
        if m and host(href) and base(host(href)) != base(m.group(1).lower().removeprefix("www.")):
            return 1
    return 0

def has_anchor(body):
    return int(bool(ANCHOR.search(body)))

def ip_or_short(body):
    for u in URL.findall(body):
        h = host(u)
        if IP_HOST.match(h) or h in RULES["url_shorteners"]:
            return 1
    return 0

def phrase_hit(text, phrases):
    t = norm(text)
    return int(any(p in t for p in phrases))

SENS = [p.lower() for p in RULES["sensitive_info"]]
URG = [p.lower() for p in RULES["urgency"]]
THR = [p.lower() for p in RULES["threat"]]
GREET = re.compile(RULES["generic_greeting_regex"], re.I)
GW = RULES["generic_greeting_window_chars"]

def generic_greeting(body):
    return int(bool(GREET.search(body.strip()[:GW])))

def rule_features(df):
    """Indicators that can run on these files. link_mismatch and reply_to are skipped (see rules.json)."""
    return pd.DataFrame({
        "ip_or_short_url": df["body"].map(ip_or_short),
        "sensitive_info": df["text"].map(lambda t: phrase_hit(t, SENS)),
        "urgency": df["text"].map(lambda t: phrase_hit(t, URG)),
        "threat": df["text"].map(lambda t: phrase_hit(t, THR)),
        "generic_greeting": df["body"].map(generic_greeting),
    })

# ---------- metrics ----------

def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), precision=prec, recall=rec, f1=f1, fpr=fpr)

def prec_at(rec, fpr, pi=0.05):
    d = rec * pi + fpr * (1 - pi)
    return rec * pi / d if d else float("nan")

# ---------- one split ----------

def strip_tokens(texts, tokens):
    if not tokens:
        return texts
    pat = re.compile(r"\b(" + "|".join(map(re.escape, tokens)) + r")\b", re.I)
    return [pat.sub(" ", t) for t in texts]

def run_split(df, R, seed, artifact_tokens=None):
    idx = np.arange(len(df))
    y = df["label"].values
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    fit, val = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed)
    texts = strip_tokens(df["text"].tolist(), artifact_tokens)
    T = np.array(texts, dtype=object)

    # logistic regression: pick C on the validation slice, refit on the full training portion
    best = None
    for C in C_GRID:
        vec = TfidfVectorizer(sublinear_tf=True, min_df=2)
        Xf = vec.fit_transform(T[fit])
        m = LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(Xf, y[fit])
        f1 = metrics(y[val], m.predict(vec.transform(T[val])))["f1"]
        if best is None or f1 > best[0]:
            best = (f1, C)
    C = best[1]
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2)
    Xtr = vec.fit_transform(T[tr])
    lr = LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(Xtr, y[tr])
    p_lr = lr.predict(vec.transform(T[te]))

    # rules: pick threshold on the validation slice
    score = R.values.sum(axis=1)
    k = R.shape[1]
    bt = max(range(1, k + 1), key=lambda t: metrics(y[val], (score[val] >= t).astype(int))["f1"])
    p_rule = (score[te] >= bt).astype(int)

    p_maj = np.zeros(len(te), dtype=int)
    out = {
        "seed": seed, "n_train": len(tr), "n_test": len(te), "C": C, "rule_threshold": bt,
        "logreg": metrics(y[te], p_lr), "rules": metrics(y[te], p_rule), "majority": metrics(y[te], p_maj),
        "discordant": {"only_logreg_right": int(((p_lr == y[te]) & (p_rule != y[te])).sum()),
                       "only_rules_right": int(((p_rule == y[te]) & (p_lr != y[te])).sum())},
    }
    return out, (lr, vec), (te, p_lr, p_rule)

def mcnemar_test(b, c):
    from statsmodels.stats.contingency_tables import mcnemar
    exact = (b + c) < 25
    r = mcnemar([[0, b], [c, 0]], exact=exact, correction=not exact)
    return {"b_only_logreg_right": b, "c_only_rules_right": c, "exact": exact,
            "statistic": float(r.statistic), "p_value": float(r.pvalue)}

# ---------- run log ----------

def versions():
    import sklearn, statsmodels
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "scikit-learn": sklearn.__version__, "statsmodels": statsmodels.__version__,
            "platform": platform.platform(), "git_commit": commit or "not a git repo",
            "rules_json_sha256": sha256(HERE / "rules.json"),
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

def save(out_dir, name, obj):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(obj, indent=2, default=float))
    print(f"wrote {out_dir / name}")

def summarize(results, key):
    rows = []
    for m in ["majority", "rules", "logreg"]:
        vals = pd.DataFrame([r[m] for r in results])
        row = {"method": m}
        for k in ["precision", "recall", "f1", "fpr"]:
            row[k + "_mean"] = vals[k].mean()
            row[k + "_sd"] = vals[k].std(ddof=1) if len(vals) > 1 else 0.0
        row["prec_at_5pct"] = prec_at(row["recall_mean"], row["fpr_mean"])
        rows.append(row)
    return pd.DataFrame(rows)

# ---------- stages ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["inspect", "rules", "dedup", "pilot", "run", "features"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--raw", action="store_true", help="use data before duplicate removal (reference run)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, info = load(a.data)
    info["versions"] = versions()

    if a.stage == "inspect":
        info["combined"] = df["label"].value_counts().to_dict()
        info["combined_total"] = len(df)
        info["empty_text"] = int((df["text"] == "").sum())
        info["urls_column_values"] = df["urls"].value_counts().head(5).to_dict() if "urls" in df else "no urls column"
        key = df["text"].map(norm)
        dup = key.duplicated(keep="first")
        info["exact_dups_subject_body"] = df.loc[dup, "label"].value_counts().to_dict()
        dupb = df["body"].map(norm).duplicated(keep="first")
        info["exact_dups_body_only"] = df.loc[dupb, "label"].value_counts().to_dict()
        S = nn_similarity(df.loc[~dup, "text"].tolist())
        nn = S.max(axis=1)
        info["near_dup_distribution"] = {str(t): int((nn >= t).sum()) for t in [0.99, 0.95, 0.9, 0.85, 0.8, 0.7]}
        print(json.dumps(info, indent=2, default=str))
        save(out, "inspect_log.json", info)

    elif a.stage == "rules":
        R = rule_features(df)
        rep = {"link_mismatch": "skipped, no anchor tags in the files", "emails_with_anchor_tag": df.groupby("label")["body"].apply(lambda s: int(s.map(has_anchor).sum())).to_dict(),
               "emails_with_any_url_in_body": df.groupby("label")["body"].apply(lambda s: int(s.str.contains(URL).sum())).to_dict()}
        for c in R.columns:
            rep[c] = R.groupby(df["label"])[c].sum().astype(int).to_dict()
        rep["reply_to"] = "no Reply-To column; indicator skipped"
        rep["n_per_class"] = df["label"].value_counts().to_dict()
        print(json.dumps(rep, indent=2))
        save(out, "rule_feasibility.json", rep)

    elif a.stage == "dedup":
        clean, log = dedup(df, RULES["near_dup_cutoff"])
        clean.drop(columns=["text"]).to_csv(out / "clean.csv", index=False)
        log["versions"] = info["versions"]
        print(json.dumps(log, indent=2, default=str))
        save(out, "dedup_log.json", log)

    else:
        if not a.raw:
            df, dlog = dedup(df, RULES["near_dup_cutoff"])
            info["dedup"] = dlog
        R = rule_features(df)

        if a.stage == "pilot":
            n = min(1000, len(df))
            samp = np.arange(len(df)) if n == len(df) else train_test_split(np.arange(len(df)), test_size=n, stratify=df["label"], random_state=0)[1]
            sdf, sR = df.iloc[samp].reset_index(drop=True), R.iloc[samp].reset_index(drop=True)
            res, _, _ = run_split(sdf, sR, seed=0)
            info["pilot"] = {"n": int(n), "class_counts": sdf["label"].value_counts().to_dict(), "result": res}
            print(json.dumps(info["pilot"], indent=2, default=float))
            save(out, "pilot_log.json", info)

        elif a.stage == "run":
            results = []
            for s in SEEDS:
                r, _, _ = run_split(df, R, s)
                results.append(r)
                print(f"seed {s}: LR F1 {r['logreg']['f1']:.3f} FPR {r['logreg']['fpr']:.4f} | "
                      f"rules F1 {r['rules']['f1']:.3f} FPR {r['rules']['fpr']:.4f}")
            info["splits"] = results
            d0 = results[0]["discordant"]
            info["mcnemar_seed0"] = mcnemar_test(d0["only_logreg_right"], d0["only_rules_right"])
            tab = summarize(results, "run")
            print(tab.to_string(index=False))
            print("McNemar seed 0:", info["mcnemar_seed0"])
            tag = "raw" if a.raw else "clean"
            tab.to_csv(out / f"summary_{tag}.csv", index=False)
            save(out, f"run_log_{tag}.json", info)

        elif a.stage == "features":
            r, (lr, vec), _ = run_split(df, R, 0)
            names = np.array(vec.get_feature_names_out())
            order = np.argsort(lr.coef_[0])
            info["top_phishing_tokens"] = list(zip(names[order[::-1][:40]], lr.coef_[0][order[::-1][:40]].round(3)))
            info["top_legit_tokens"] = list(zip(names[order[:40]], lr.coef_[0][order[:40]].round(3)))
            print("Top phishing-side tokens:", [t for t, _ in info["top_phishing_tokens"]])
            print("Top legitimate-side tokens:", [t for t, _ in info["top_legit_tokens"]])
            before, after = [], []
            for s in SEEDS:
                before.append(run_split(df, R, s)[0])
                after.append(run_split(df, R, s, artifact_tokens=RULES["artifact_tokens"])[0])
            info["artifact_tokens_removed"] = RULES["artifact_tokens"]
            b, aft = summarize(before, "b"), summarize(after, "a")
            info["before"], info["after"] = b.to_dict("records"), aft.to_dict("records")
            print("Before:\n", b.to_string(index=False), "\nAfter removing", RULES["artifact_tokens"], ":\n", aft.to_string(index=False))
            save(out, "features_log.json", info)

if __name__ == "__main__":
    main()

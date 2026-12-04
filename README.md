# Phishing detection: rule-based vs logistic regression

Capstone project, David Camaj, System Security (Instructor Z. Chen), 2026.

Compares a rule list (NIST Phish Scale cues) with TF-IDF logistic regression on the
Nazario and SpamAssassin files from the Zenodo curated phishing datasets
(https://zenodo.org/records/8339691). The data files are not included; download
Nazario.csv and SpamAssasin.csv from Zenodo into one folder.

    python3 phishing_comparison.py inspect  --data DATA_DIR
    python3 phishing_comparison.py rules    --data DATA_DIR
    python3 phishing_comparison.py dedup    --data DATA_DIR
    python3 phishing_comparison.py pilot    --data DATA_DIR
    python3 phishing_comparison.py run      --data DATA_DIR
    python3 phishing_comparison.py run      --data DATA_DIR --raw
    python3 phishing_comparison.py features --data DATA_DIR
    python3 artifact_check2.py              --data DATA_DIR

Needs pandas, numpy, scikit-learn and statsmodels. Logs go to results/.
rules.json was frozen in commit c57e2bd before any run on the real data.

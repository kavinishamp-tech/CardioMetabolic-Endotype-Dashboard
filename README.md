# AI-Powered Cardiovascular Risk Stratification & Personalized Preventive Care

End-to-end pipeline implementing all 10 stages of the system diagram, built on the
Kaggle "Cardiovascular Disease" dataset (70,000 patients: demographics, clinical
measurements, and lifestyle factors).

## Project structure

```
cardio_risk_project/
├── data_pipeline/
│   ├── 01_preprocess.py        # Stage 1-3: load, clean, engineer features, clinical categorization
│   ├── 02_clustering.py        # Stage 4-5: K-Means patient stratification + risk mapping
│   ├── 03_models.py            # Stage 6-7: train & evaluate Logistic Regression / Random Forest / XGBoost
│   ├── 04_shap.py              # Stage 8: SHAP explainability (global + per-patient)
│   ├── 05_recommendations.py   # Stage 9: rule-based personalized recommendation engine
│   └── 06_dashboard_data.py    # Compiles all results into JSON for the dashboard
├── outputs/
│   ├── processed_data.csv           # Full cleaned dataset with clusters, risk category, predicted risk
│   ├── cluster_profile.csv          # Per-cluster averages and risk mapping
│   ├── model_results.json           # Accuracy/Precision/Recall/F1/ROC-AUC/CV/confusion matrix per model
│   ├── shap_global_importance.json  # Global SHAP feature importance
│   └── dashboard_summary.json       # Aggregated stats powering the dashboard charts
├── dashboard.html              # Stage 10: interactive dashboard (open directly in a browser)
├── requirements.txt
└── README.md
```

## How to run it yourself

1. Download the raw dataset from Kaggle ("Cardiovascular Disease dataset", `cardio_train.csv`,
   often renamed here as `cardio_base.csv`) — semicolon-delimited, columns:
   `id;age;gender;height;weight;ap_hi;ap_lo;cholesterol;gluc;smoke;alco;active;cardio`
   (age is in **days**, not years).

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Place the raw CSV at a path of your choice and update the path at the top of
   `data_pipeline/01_preprocess.py` (`pd.read_csv('cardio_base.csv', sep=';')`).

4. Run the stages in order:
   ```bash
   cd data_pipeline
   python 01_preprocess.py
   python 02_clustering.py
   python 03_models.py
   python 04_shap.py
   python 05_recommendations.py
   python 06_dashboard_data.py
   ```
   Each script reads/writes `processed_data.csv` and intermediate JSON files in the
   same folder — run them in order the first time.

5. Open `dashboard.html` in any browser. It's fully self-contained (data is
   embedded), no server needed.

## What each stage actually does

**1–2. Data collection & preprocessing** — loads the raw 70,000-row dataset,
removes 24 exact duplicates, converts age from days to years, and drops ~10.7%
of rows with physiologically implausible readings (e.g. systolic < diastolic BP,
height/weight outside plausible human range) using IQR + domain-sanity bounds.
Result: 62,478 clean patients. Engineers BMI and age-group features.

**3. Clinical interpretation** — maps raw numbers to clinical categories:
BMI → Underweight/Normal/Overweight/Obese; BP → Normal/Elevated/Hypertension
Stage 1/2 (per AHA thresholds); cholesterol & glucose → Normal/Borderline-Prediabetes/High-Diabetes
(using the dataset's own 1/2/3 ordinal encoding).

**4–5. Patient stratification & cluster interpretation** — K-Means (k=3) on
scaled BMI, blood pressure, cholesterol, glucose, smoking, alcohol, activity,
and age. Clusters are ranked by their actual cardiovascular disease rate and
mapped to Low / Moderate / High risk — this mapping is **validated**, not
assumed: rates increase monotonically (33.9% → 46.7% → 76.8%) across the three
tiers, confirming the clusters are clinically meaningful and not arbitrary.

**6–7. Prediction models** — Logistic Regression, Random Forest, and XGBoost,
trained on a 80/20 stratified split, evaluated with accuracy, precision,
recall, F1, ROC-AUC, 5-fold cross-validated ROC-AUC, and confusion matrices.
XGBoost wins (ROC-AUC ≈ 0.79 test, 0.795 CV), consistent with published
benchmarks on this dataset.

**8. Explainable AI (SHAP)** — TreeExplainer on the winning model. Systolic
blood pressure dominates global importance, followed by age and cholesterol —
matching known cardiovascular risk-factor literature. Per-patient SHAP values
are also computed so each patient's explanation reflects their **own** feature
values and directional impact, not a generic assumption.

**9. Recommendation engine** — rule-based, driven by each patient's clinical
categories (not just their risk tier), so two "High Risk" patients with
different drivers (e.g. hypertension vs. obesity) get different recommendations.

**10. Dashboard** — population-level charts (risk distribution, age-risk trend,
BMI/BP distributions, model comparison, global SHAP importance) plus a
searchable/filterable patient browser showing individual risk %, top SHAP
factors, and recommendations.

## Notes / limitations to be transparent about

- The recommendation engine is **rule-based**, not learned — it encodes
  standard clinical guidelines (AHA/ADA thresholds), not a trained model.
  Treat it as a decision-support draft, not clinical advice.
- ~10.7% of rows were dropped as outliers; this is a modeling choice, not a
  data error — document it if you report on prevalence figures.
- The `heart_processed.csv` file you provided (918-row Heart Failure dataset)
  was **not** used here, since it lacks the lifestyle features (smoking,
  alcohol, activity) that steps 3–5 of your diagram depend on. It could be
  used as an external validation set for the prediction model in future work,
  after aligning the shared clinical features between the two datasets.

"""
Stage 8: Explainable AI (SHAP)
"""
import pandas as pd
import numpy as np
import pickle
import json
import shap

with open('/home/claude/pipeline/best_model.pkl', 'rb') as f:
    bundle = pickle.load(f)
model = bundle['model']
feature_cols = bundle['feature_cols']
best_model_name = bundle['best_model_name']

X_test = pd.read_csv('/home/claude/pipeline/X_test.csv')
df = pd.read_csv('/home/claude/pipeline/processed_data.csv')

# Use a sample for SHAP computation (faster, standard practice for large datasets)
sample = X_test.sample(n=min(2000, len(X_test)), random_state=42)

if best_model_name == 'XGBoost':
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
else:
    explainer = shap.TreeExplainer(model) if best_model_name == 'Random Forest' else shap.LinearExplainer(model, sample)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

# Global feature importance (mean |SHAP value|)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
global_importance = sorted(
    zip(feature_cols, mean_abs_shap.tolist()),
    key=lambda x: -x[1]
)
print("Global SHAP feature importance:")
for feat, val in global_importance:
    print(f"  {feat}: {val:.4f}")

# Direction of impact: correlate feature value with shap value for sign
directions = {}
for i, feat in enumerate(feature_cols):
    corr = np.corrcoef(sample[feat].values, shap_values[:, i])[0, 1]
    directions[feat] = 'increases_risk' if corr > 0 else 'decreases_risk'

global_importance_data = [
    {'feature': feat, 'mean_abs_shap': round(val, 4), 'direction': directions[feat]}
    for feat, val in global_importance
]

with open('/home/claude/pipeline/shap_global_importance.json', 'w') as f:
    json.dump(global_importance_data, f, indent=2)

# Per-patient SHAP explanations for a sample of patients (for the dashboard / recommendation engine)
n_dashboard_patients = 300
dash_sample_idx = sample.index[:n_dashboard_patients]
dash_sample = sample.loc[dash_sample_idx]
dash_shap_idx_pos = [sample.index.get_loc(i) for i in dash_sample_idx]
dash_shap_values = shap_values[dash_shap_idx_pos]

patient_explanations = {}
for pos, idx in enumerate(dash_sample_idx):
    row_shap = dash_shap_values[pos]
    top_factors = sorted(
        zip(feature_cols, row_shap.tolist()),
        key=lambda x: -abs(x[1])
    )[:5]
    patient_explanations[str(idx)] = [
        {'feature': f, 'shap_value': round(v, 4)} for f, v in top_factors
    ]

with open('/home/claude/pipeline/shap_patient_explanations.json', 'w') as f:
    json.dump(patient_explanations, f, indent=2)

print(f"\nSaved SHAP global importance and {len(patient_explanations)} per-patient explanations")
print("Dashboard patient index sample saved to shap_patient_explanations.json")

# Save which df rows these correspond to, for stage 9/10
dash_indices = list(dash_sample_idx)
with open('/home/claude/pipeline/dashboard_indices.json', 'w') as f:
    json.dump(dash_indices, f)

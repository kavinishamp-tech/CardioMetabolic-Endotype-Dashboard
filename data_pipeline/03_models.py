"""
Stage 6-7: Heart Disease Prediction (Supervised Learning) -> Model Evaluation
"""
import pandas as pd
import numpy as np
import json
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, roc_curve)

df = pd.read_csv('/home/claude/pipeline/processed_data.csv')

feature_cols = ['age_years', 'gender', 'BMI', 'ap_hi', 'ap_lo',
                'cholesterol', 'gluc', 'smoke', 'alco', 'active']
X = df[feature_cols].copy()
y = df['cardio'].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                              random_state=42, eval_metric='logloss', n_jobs=-1)
}

results = {}
roc_data = {}
for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = {'fpr': fpr[::20].tolist(), 'tpr': tpr[::20].tolist()}  # thin for storage

    results[name] = {
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'f1_score': round(f1_score(y_test, y_pred), 4),
        'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
        'cv_roc_auc_mean': round(cv_scores.mean(), 4),
        'cv_roc_auc_std': round(cv_scores.std(), 4),
        'confusion_matrix': cm.tolist()
    }
    print(f"\n{name}:")
    for k, v in results[name].items():
        if k != 'confusion_matrix':
            print(f"  {k}: {v}")
    print(f"  confusion_matrix: {cm.tolist()}")

# Pick best model by ROC-AUC
best_model_name = max(results, key=lambda k: results[k]['roc_auc'])
print(f"\nBest model: {best_model_name}")
best_model = models[best_model_name]

# Generate predicted probabilities for the FULL dataset using the best model (for downstream stages)
if best_model_name == 'Logistic Regression':
    X_all_scaled = scaler.transform(X)
    df['predicted_risk'] = best_model.predict_proba(X_all_scaled)[:, 1]
else:
    df['predicted_risk'] = best_model.predict_proba(X)[:, 1]

df['predicted_risk_pct'] = (df['predicted_risk'] * 100).round(1)

# Save everything needed downstream
df.to_csv('/home/claude/pipeline/processed_data.csv', index=False)
with open('/home/claude/pipeline/model_results.json', 'w') as f:
    json.dump({'results': results, 'best_model': best_model_name, 'roc_data': roc_data}, f, indent=2)

with open('/home/claude/pipeline/best_model.pkl', 'wb') as f:
    pickle.dump({'model': best_model, 'scaler': scaler, 'feature_cols': feature_cols,
                 'best_model_name': best_model_name}, f)

# Also save train/test split indices for SHAP stage
X_test.to_csv('/home/claude/pipeline/X_test.csv', index=False)
y_test.to_csv('/home/claude/pipeline/y_test.csv', index=False)

print("\nSaved model_results.json, best_model.pkl, and updated processed_data.csv")

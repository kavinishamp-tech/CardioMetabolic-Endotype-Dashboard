import pandas as pd
import json

df = pd.read_csv('/home/claude/pipeline/processed_data.csv')

with open('/home/claude/pipeline/model_results.json') as f:
    model_results = json.load(f)
with open('/home/claude/pipeline/shap_global_importance.json') as f:
    shap_global = json.load(f)
with open('/home/claude/pipeline/dashboard_patients.json') as f:
    dashboard_patients = json.load(f)

cluster_profile = pd.read_csv('/home/claude/pipeline/cluster_profile.csv')

# Overall risk distribution
risk_dist = df['risk_category'].value_counts().to_dict()

# Age group vs cardio rate (trend)
age_trend = df.groupby('age_group')['cardio'].mean().round(3).to_dict()
age_trend_order = ['<40', '40-49', '50-59', '60+']
age_trend = {k: age_trend.get(k, 0) for k in age_trend_order if k in age_trend}

# BMI category distribution
bmi_dist = df['obesity_category'].value_counts().to_dict()

# BP category distribution
bp_dist = df['bp_category'].value_counts().to_dict()

# Predicted risk histogram bins
bins = [0, 20, 40, 60, 80, 100]
labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
df['risk_bin'] = pd.cut(df['predicted_risk_pct'], bins=bins, labels=labels, include_lowest=True)
risk_hist = df['risk_bin'].value_counts().reindex(labels).to_dict()

summary = {
    'dataset_stats': {
        'total_patients': int(len(df)),
        'cardio_prevalence': round(df['cardio'].mean(), 3),
        'avg_age': round(df['age_years'].mean(), 1),
        'male_pct': round((df['gender_label'] == 'Male').mean() * 100, 1),
        'female_pct': round((df['gender_label'] == 'Female').mean() * 100, 1),
    },
    'model_results': model_results['results'],
    'best_model': model_results['best_model'],
    'shap_global_importance': shap_global,
    'cluster_profile': cluster_profile.to_dict(orient='records'),
    'risk_distribution': risk_dist,
    'age_trend': age_trend,
    'bmi_distribution': bmi_dist,
    'bp_distribution': bp_dist,
    'risk_histogram': risk_hist,
}

with open('/home/claude/pipeline/dashboard_summary.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)

print(json.dumps(summary, indent=2, default=str))
print(f"\n\nDashboard patients count: {len(dashboard_patients)}")

"""
Stage 9: Personalized Recommendation Engine
"""
import pandas as pd
import json

df = pd.read_csv('/home/claude/pipeline/processed_data.csv')

with open('/home/claude/pipeline/shap_patient_explanations.json') as f:
    patient_shap = json.load(f)
with open('/home/claude/pipeline/dashboard_indices.json') as f:
    dash_indices = json.load(f)

feature_display = {
    'ap_hi': 'Systolic blood pressure',
    'ap_lo': 'Diastolic blood pressure',
    'age_years': 'Age',
    'cholesterol': 'Cholesterol level',
    'BMI': 'BMI',
    'gluc': 'Glucose level',
    'smoke': 'Smoking status',
    'alco': 'Alcohol consumption',
    'active': 'Physical activity level',
    'gender': 'Gender'
}

def generate_recommendations(patient):
    recs = []

    # BP-based
    if patient['bp_category'] in ['Hypertension Stage 1', 'Hypertension Stage 2']:
        recs.append('Monitor blood pressure regularly and consult a physician about antihypertensive management')
        recs.append('Reduce sodium intake to under 2,300 mg/day (1,500 mg if Stage 2)')
    elif patient['bp_category'] == 'Elevated':
        recs.append('Adopt low-sodium, low-fat diet (DASH diet) to prevent progression to hypertension')

    # Obesity/BMI-based
    if patient['obesity_category'] == 'Obese':
        recs.append('Begin a structured weight reduction plan targeting 5-10% body weight loss')
    elif patient['obesity_category'] == 'Overweight':
        recs.append('Adopt a calorie-controlled diet and increase activity to reach a healthy BMI')

    # Cholesterol/glucose
    if patient['cholesterol_category'] in ['Borderline', 'High']:
        recs.append('Reduce saturated fat intake; consider lipid panel follow-up with physician')
    if patient['glucose_category'] in ['Prediabetes', 'Diabetes']:
        recs.append('Monitor blood glucose regularly; consult physician about glycemic control')

    # Lifestyle
    if patient['smoke'] == 1:
        recs.append('Enroll in a smoking cessation program - single largest modifiable risk factor')
    if patient['alco'] == 1:
        recs.append('Reduce alcohol consumption to recommended limits')
    if patient['active'] == 0:
        recs.append('Increase physical activity to at least 150 minutes/week of moderate exercise')

    # Risk-tier level general guidance
    if patient['risk_category'] == 'High Risk':
        recs.append('Schedule cardiology consultation for comprehensive risk assessment')
    elif patient['risk_category'] == 'Moderate Risk':
        recs.append('Schedule a preventive care check-up within the next 3-6 months')
    else:
        recs.append('Continue routine annual preventive check-ups')

    # De-duplicate, cap at 6 most relevant
    seen = set()
    unique_recs = []
    for r in recs:
        if r not in seen:
            unique_recs.append(r)
            seen.add(r)
    return unique_recs[:6]

dashboard_patients = []
for idx in dash_indices:
    row = df.loc[idx]
    top_factors = patient_shap[str(idx)]
    recommendations = generate_recommendations(row)

    patient_record = {
        'id': int(row['id']),
        'age': round(row['age_years'], 1),
        'gender': row['gender_label'],
        'bmi': row['BMI'],
        'obesity_category': row['obesity_category'],
        'bp_systolic': int(row['ap_hi']),
        'bp_diastolic': int(row['ap_lo']),
        'bp_category': row['bp_category'],
        'cholesterol_category': row['cholesterol_category'],
        'glucose_category': row['glucose_category'],
        'smoking': row['smoking_category'],
        'alcohol': row['alcohol_category'],
        'activity': row['activity_category'],
        'cluster': int(row['cluster']),
        'risk_category': row['risk_category'],
        'predicted_risk_pct': row['predicted_risk_pct'],
        'actual_cardio': int(row['cardio']),
    }

    value_map = {
        'ap_hi': f"{patient_record['bp_systolic']} mmHg",
        'ap_lo': f"{patient_record['bp_diastolic']} mmHg",
        'age_years': f"{patient_record['age']} yrs",
        'cholesterol': patient_record['cholesterol_category'],
        'BMI': f"{patient_record['bmi']} ({patient_record['obesity_category']})",
        'gluc': patient_record['glucose_category'],
        'smoke': patient_record['smoking'],
        'alco': patient_record['alcohol'],
        'active': patient_record['activity'],
        'gender': patient_record['gender']
    }

    patient_record['top_shap_factors'] = [
        {
            'feature': feature_display.get(f['feature'], f['feature']),
            'value': value_map.get(f['feature'], ''),
            'impact': f['shap_value'],
            'direction': 'increases risk' if f['shap_value'] > 0 else 'decreases risk'
        }
        for f in top_factors
    ]
    patient_record['recommendations'] = recommendations

    dashboard_patients.append(patient_record)

with open('/home/claude/pipeline/dashboard_patients.json', 'w') as f:
    json.dump(dashboard_patients, f, indent=2)

print(f"Generated recommendations for {len(dashboard_patients)} patients")
print("\nExample patient record:")
print(json.dumps(dashboard_patients[0], indent=2))

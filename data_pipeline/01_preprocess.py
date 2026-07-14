"""
Stage 1-3: Data Collection -> Preprocessing -> Clinical Interpretation
"""
import pandas as pd
import numpy as np

# ---------- 1. DATA COLLECTION ----------
df = pd.read_csv('/mnt/user-data/uploads/cardio_base.csv', sep=';')
print("Raw shape:", df.shape)

# ---------- 2. DATA PREPROCESSING ----------

# 2a. Missing value handling
missing = df.isnull().sum().sum()
print("Missing values:", missing)  # 0, but handle generically anyway
df = df.fillna(df.median(numeric_only=True))

# 2b. Duplicate removal
before = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != 'id'])
print(f"Duplicates removed: {before - len(df)}")

# 2c. Convert age from days -> years (real preprocessing, not in raw file)
df['age_years'] = (df['age'] / 365.25).round(1)

# 2d. Outlier detection (IQR) on key physiological measures
def iqr_bounds(series, k=1.5):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

outlier_cols = ['height', 'weight', 'ap_hi', 'ap_lo']
before = len(df)
mask = pd.Series(True, index=df.index)
for col in outlier_cols:
    lo, hi = iqr_bounds(df[col])
    # Use domain-sane bounds too (blood pressure can't be negative/absurd)
    col_mask = df[col].between(lo, hi)
    mask &= col_mask

# Additional domain sanity filters (common cleaning step for this well-known dataset)
mask &= df['ap_hi'].between(70, 240)
mask &= df['ap_lo'].between(40, 160)
mask &= (df['ap_hi'] > df['ap_lo'])  # systolic must exceed diastolic
mask &= df['height'].between(120, 220)
mask &= df['weight'].between(30, 200)

df_clean = df[mask].copy()
print(f"Outliers removed: {before - len(df_clean)} ({(before-len(df_clean))/before*100:.1f}%)")
print("Clean shape:", df_clean.shape)

# 2e. Feature engineering
df_clean['BMI'] = (df_clean['weight'] / ((df_clean['height'] / 100) ** 2)).round(1)

def age_group(age):
    if age < 40: return '<40'
    elif age < 50: return '40-49'
    elif age < 60: return '50-59'
    else: return '60+'
df_clean['age_group'] = df_clean['age_years'].apply(age_group)

def obesity_category(bmi):
    if bmi < 18.5: return 'Underweight'
    elif bmi < 25: return 'Normal'
    elif bmi < 30: return 'Overweight'
    else: return 'Obese'
df_clean['obesity_category'] = df_clean['BMI'].apply(obesity_category)

# 2f. Encoding categorical variables
# gender: 1=women, 2=men in this dataset (Kaggle cardio_train convention)
df_clean['gender_label'] = df_clean['gender'].map({1: 'Female', 2: 'Male'})

# ---------- 3. CLINICAL INTERPRETATION ----------

def bp_category(row):
    sys, dia = row['ap_hi'], row['ap_lo']
    if sys < 120 and dia < 80:
        return 'Normal'
    elif sys < 130 and dia < 80:
        return 'Elevated'
    elif sys < 140 or dia < 90:
        return 'Hypertension Stage 1'
    else:
        return 'Hypertension Stage 2'
df_clean['bp_category'] = df_clean.apply(bp_category, axis=1)

# cholesterol: 1=normal, 2=above normal, 3=well above normal (dataset convention)
df_clean['cholesterol_category'] = df_clean['cholesterol'].map({1: 'Normal', 2: 'Borderline', 3: 'High'})

# glucose: 1=normal, 2=above normal, 3=well above normal
df_clean['glucose_category'] = df_clean['gluc'].map({1: 'Normal', 2: 'Prediabetes', 3: 'Diabetes'})

df_clean['smoking_category'] = df_clean['smoke'].map({0: 'Non-smoker', 1: 'Smoker'})
df_clean['alcohol_category'] = df_clean['alco'].map({0: 'Non-drinker', 1: 'Moderate/High'})
df_clean['activity_category'] = df_clean['active'].map({0: 'Low', 1: 'High'})

print("\nClinical category distributions:")
for col in ['obesity_category', 'bp_category', 'cholesterol_category', 'glucose_category']:
    print(f"\n{col}:")
    print(df_clean[col].value_counts())

df_clean.to_csv('/home/claude/pipeline/processed_data.csv', index=False)
print("\nSaved processed_data.csv:", df_clean.shape)

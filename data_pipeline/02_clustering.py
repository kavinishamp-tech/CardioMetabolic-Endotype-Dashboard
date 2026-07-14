"""
Stage 4-5: Patient Stratification (K-Means) -> Cluster Interpretation
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv('/home/claude/pipeline/processed_data.csv')

# ---------- 4. PATIENT STRATIFICATION ----------
cluster_features = ['BMI', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc',
                     'smoke', 'alco', 'active', 'age_years']

X_cluster = df[cluster_features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# Pick k=3 to match diagram (Low/Moderate/High), but validate with silhouette
for k in [2, 3, 4]:
    km_test = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    score = silhouette_score(X_scaled, km_test.labels_)
    print(f"k={k}: silhouette={score:.3f}")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

print("\nCluster sizes:")
print(df['cluster'].value_counts())

# ---------- 5. CLUSTER INTERPRETATION ----------
# Rank clusters by actual cardiovascular disease rate + risk-factor severity
cluster_profile = df.groupby('cluster').agg(
    cardio_rate=('cardio', 'mean'),
    avg_bmi=('BMI', 'mean'),
    avg_sys_bp=('ap_hi', 'mean'),
    avg_dia_bp=('ap_lo', 'mean'),
    avg_chol=('cholesterol', 'mean'),
    avg_gluc=('gluc', 'mean'),
    avg_age=('age_years', 'mean'),
    smoke_rate=('smoke', 'mean'),
    size=('cardio', 'size')
).round(2)
print("\nCluster profiles:")
print(cluster_profile)

# Rank clusters by cardio_rate ascending -> map to Low/Moderate/High
ranked = cluster_profile.sort_values('cardio_rate').index.tolist()
risk_map = {ranked[0]: 'Low Risk', ranked[1]: 'Moderate Risk', ranked[2]: 'High Risk'}
df['risk_category'] = df['cluster'].map(risk_map)

print("\nCluster -> Risk mapping:", risk_map)
print("\nRisk category distribution:")
print(df['risk_category'].value_counts())
print("\nCardio rate by risk category (sanity check - should increase monotonically):")
print(df.groupby('risk_category')['cardio'].mean().sort_values())

cluster_profile['risk_category'] = cluster_profile.index.map(risk_map)
cluster_profile.to_csv('/home/claude/pipeline/cluster_profile.csv')
df.to_csv('/home/claude/pipeline/processed_data.csv', index=False)
print("\nSaved with cluster + risk_category columns")

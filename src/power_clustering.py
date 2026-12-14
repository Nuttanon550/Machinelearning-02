import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("กำลังโหลดข้อมูล...")
df = pd.read_csv(
    'household_power_consumption.txt', 
    sep=';', 
    low_memory=False, 
    na_values=['?']
)

print("กำลังทำความสะอาดและแปลงข้อมูล...")
df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
df.set_index('Datetime', inplace=True)
df.drop(['Date', 'Time'], axis=1, inplace=True)

df = df.astype(float)
df.dropna(inplace=True)

df_hourly = df.resample('h').mean().dropna()

features = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
X = df_hourly[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("กำลังคำนวณ Elbow Method...")
inertia = []
K_range = range(2, 8)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_range, inertia, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.grid(True)
plt.savefig('elbow_method.png', dpi=300, bbox_inches='tight')
plt.close()

print("กำลังฝึกสอนโมเดล K-Means (K=3)...")
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df_hourly['Cluster'] = kmeans.fit_predict(X_scaled)

score = silhouette_score(X_scaled, df_hourly['Cluster'], sample_size=5000, random_state=42)
print(f"\n--- ผลการประเมินโมเดล ---")
print(f"Silhouette Score: {score:.4f}")

cluster_summary = df_hourly.groupby('Cluster')[features].mean()
print("\n--- ค่าเฉลี่ยการใช้ไฟฟ้าในแต่ละกลุ่ม (Cluster) ---")
print(cluster_summary)

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df_hourly.sample(3000, random_state=42),
    x='Global_active_power', 
    y='Sub_metering_3', 
    hue='Cluster', 
    palette='viridis',
    alpha=0.7
)
plt.title('User Power Consumption Behavior Clusters (K-Means)')
plt.xlabel('Global Active Power (kW)')
plt.ylabel('Sub Metering 3 - Water Heater & AC (Wh)')
plt.legend(title='Cluster')
plt.grid(True)
plt.savefig('cluster_result.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nเสร็จสิ้น! สร้างไฟล์รูปภาพ 'elbow_method.png' และ 'cluster_result.png' เรียบร้อยแล้ว")

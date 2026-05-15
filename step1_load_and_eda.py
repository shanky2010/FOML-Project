# ============================================================
#  STEP 1 & 2 — Load Dataset + Exploratory Data Analysis
#  FILE: step1_load_and_eda.py
#  RUN:  python step1_load_and_eda.py
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load the dataset ──────────────────────────────────────
cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
        'restecg', 'thalach', 'exang', 'oldpeak',
        'slope', 'ca', 'thal', 'target']

df = pd.read_csv('heart.csv', names=cols, na_values='?')

# Drop the ~6 rows that have missing values
df.dropna(inplace=True)

# Convert target: 0 = no disease, 1 = disease
df['target'] = (df['target'] > 0).astype(int)

print("=" * 50)
print("DATASET LOADED")
print("=" * 50)
print(f"Shape  : {df.shape}  (rows x columns)")
print(f"\nFirst 5 rows:")
print(df.head())

# ── 2. Basic statistics ───────────────────────────────────────
print("\n" + "=" * 50)
print("BASIC STATISTICS")
print("=" * 50)
print(df.describe())

# ── 3. Class balance ─────────────────────────────────────────
print("\n" + "=" * 50)
print("CLASS BALANCE")
print("=" * 50)
counts = df['target'].value_counts()
print(f"No Disease (0): {counts[0]}  ({counts[0]/len(df)*100:.1f}%)")
print(f"Disease    (1): {counts[1]}  ({counts[1]/len(df)*100:.1f}%)")

# ── 4. Plot 1: Class distribution ────────────────────────────
plt.figure(figsize=(5, 4))
sns.countplot(x='target', data=df, hue='target',
              palette={0: '#2ecc71', 1: '#e74c3c'}, legend=False)
plt.title('Class Distribution')
plt.xticks([0, 1], ['No Disease', 'Disease'])
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('plot_class_distribution.png', dpi=150)
plt.close()
print("Saved: plot_class_distribution.png")

# ── 5. Plot 2: Correlation heatmap ───────────────────────────
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0,
            linewidths=0.5, square=True)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('plot_correlation_heatmap.png', dpi=150)
plt.close()
print("Saved: plot_correlation_heatmap.png")

# ── 6. Plot 3: Age vs Cholesterol coloured by target ─────────
plt.figure(figsize=(7, 5))
colors = df['target'].map({0: '#2ecc71', 1: '#e74c3c'})
plt.scatter(df['age'], df['chol'], c=colors, alpha=0.6, edgecolors='white', s=60)
plt.xlabel('Age')
plt.ylabel('Cholesterol (mg/dl)')
plt.title('Age vs Cholesterol  (green = healthy, red = disease)')
plt.tight_layout()
plt.savefig('plot_age_chol.png', dpi=150)
plt.close()
print("Saved: plot_age_chol.png")

# Save cleaned data for next steps
df.to_csv('heart_clean.csv', index=False)
print("\nCleaned dataset saved as: heart_clean.csv")
print("Run next file: python step2_preprocess_and_train.py")

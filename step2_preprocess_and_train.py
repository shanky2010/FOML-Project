# ============================================================
#  STEP 3 & 4 — Preprocessing + Train All 3 Models
#  FILE: step2_preprocess_and_train.py
#  RUN:  python step2_preprocess_and_train.py
# ============================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)

# ── Load cleaned data ─────────────────────────────────────────
df = pd.read_csv('heart_clean.csv')

X = df.drop('target', axis=1)
y = df['target']

feature_names = X.columns.tolist()

# ── STEP 3: Preprocessing ─────────────────────────────────────
print("=" * 50)
print("STEP 3: PREPROCESSING")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")
print("Scaling done (StandardScaler)")

# ── STEP 4a: KNN ──────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 4a: K-NEAREST NEIGHBOURS (KNN)")
print("=" * 50)

# Find the best k using cross-validation
k_scores = []
k_range = range(1, 21)
for k in k_range:
    knn_cv = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn_cv, X_train_sc, y_train, cv=5, scoring='accuracy')
    k_scores.append(scores.mean())

best_k = k_range[k_scores.index(max(k_scores))]
print(f"Best k (from CV): {best_k}")

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_sc, y_train)
print(f"KNN trained with k={best_k}")

# Plot k vs accuracy
plt.figure(figsize=(7, 4))
plt.plot(k_range, k_scores, marker='o', color='#3498db')
plt.axvline(x=best_k, color='red', linestyle='--', label=f'Best k={best_k}')
plt.xlabel('k (number of neighbours)')
plt.ylabel('CV Accuracy')
plt.title('KNN: Finding Best k')
plt.legend()
plt.tight_layout()
plt.savefig('plot_knn_k_tuning.png', dpi=150)
plt.close()
print("Saved: plot_knn_k_tuning.png")

# ── STEP 4b: Naive Bayes ──────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 4b: NAIVE BAYES")
print("=" * 50)

nb = GaussianNB()
nb.fit(X_train_sc, y_train)
print("Naive Bayes (GaussianNB) trained")

# ── STEP 4c: Decision Tree ────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 4c: DECISION TREE")
print("=" * 50)

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train_sc, y_train)
print("Decision Tree trained (max_depth=5)")

# Visualise the Decision Tree (great for viva!)
plt.figure(figsize=(20, 8))
plot_tree(dt, feature_names=feature_names,
          class_names=['No Disease', 'Disease'],
          filled=True, rounded=True, fontsize=8)
plt.title('Decision Tree Visualisation', fontsize=14)
plt.tight_layout()
plt.savefig('plot_decision_tree.png', dpi=120)
plt.close()
print("Saved: plot_decision_tree.png  (show this at your viva!)")

# ── Save models and scaler for the Streamlit app ─────────────
with open('models.pkl', 'wb') as f:
    pickle.dump({'knn': knn, 'nb': nb, 'dt': dt,
                 'scaler': scaler, 'features': feature_names}, f)
print("\nAll models + scaler saved to: models.pkl")
print("Run next file: python step3_evaluate.py")

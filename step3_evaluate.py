# ============================================================
#  STEP 5 & 6 — Evaluate & Compare All Models
#  FILE: step3_evaluate.py
#  RUN:  python step3_evaluate.py
# ============================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix,
                             roc_curve, auc, classification_report)

# ── Reload data and models ────────────────────────────────────
df = pd.read_csv('heart_clean.csv')
X  = df.drop('target', axis=1)
y  = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

with open('models.pkl', 'rb') as f:
    saved = pickle.load(f)

knn    = saved['knn']
nb     = saved['nb']
dt     = saved['dt']
scaler = saved['scaler']

X_test_sc = scaler.transform(X_test)

models = {'KNN': knn, 'Naive Bayes': nb, 'Decision Tree': dt}

# ── STEP 5: Metrics for each model ───────────────────────────
print("=" * 60)
print("STEP 5: EVALUATION RESULTS")
print("=" * 60)

results = {}
for name, model in models.items():
    pred = model.predict(X_test_sc)
    results[name] = {
        'Accuracy' : accuracy_score(y_test, pred),
        'Precision': precision_score(y_test, pred),
        'Recall'   : recall_score(y_test, pred),
        'F1 Score' : f1_score(y_test, pred),
    }
    print(f"\n--- {name} ---")
    print(classification_report(y_test, pred,
          target_names=['No Disease', 'Disease']))

# ── STEP 6: Comparison bar chart ─────────────────────────────
results_df = pd.DataFrame(results).T
print("\n" + "=" * 60)
print("STEP 6: COMPARISON TABLE")
print("=" * 60)
print(results_df.to_string(float_format='{:.2%}'.format))

# Plot 1: Bar chart comparing all metrics
results_df.plot(kind='bar', figsize=(9, 5), color=['#3498db','#e67e22','#2ecc71','#9b59b6'])
plt.title('Model Comparison — All Metrics')
plt.ylabel('Score')
plt.xticks(rotation=0)
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('plot_model_comparison.png', dpi=150)
plt.close()
print("\nSaved: plot_model_comparison.png")

# Plot 2: Confusion matrices (3 side by side)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, model) in zip(axes, models.items()):
    pred = model.predict(X_test_sc)
    cm   = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    acc = accuracy_score(y_test, pred)
    ax.set_title(f'{name}\nAccuracy: {acc:.2%}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('plot_confusion_matrices.png', dpi=150)
plt.close()
print("Saved: plot_confusion_matrices.png")

# Plot 3: ROC Curves (all 3 on one graph)
plt.figure(figsize=(7, 6))
colors = ['#3498db', '#e67e22', '#2ecc71']
for (name, model), color in zip(models.items(), colors):
    proba    = model.predict_proba(X_test_sc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc  = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2,
             label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves — All Models')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('plot_roc_curves.png', dpi=150)
plt.close()
print("Saved: plot_roc_curves.png")

# Find best model
best = results_df['Accuracy'].idxmax()
print(f"\nBest model by accuracy: {best} ({results_df.loc[best,'Accuracy']:.2%})")
print("\nRun next file:  streamlit run app.py")

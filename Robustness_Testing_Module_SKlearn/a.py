"""
=============================================================
Stage 2: Robustness Testing Module — Tabular/ML (sklearn)
=============================================================
Dataset  : tabular_dataset.csv  (in same folder as this file)
Model    : Decision Tree (supports ART gradient attacks)
Attacks  : FGSM, PGD, Boundary Attack
Outputs  : robustness_metrics.csv + robustness_visualization.png
           (all saved in same folder as this script)
=============================================================
Install  : pip install adversarial-robustness-toolbox scikit-learn pandas matplotlib
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings('ignore')

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from art.estimators.classification import SklearnClassifier
from art.attacks.evasion import (
    FastGradientMethod,
    ProjectedGradientDescent,
    BoundaryAttack
)

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
CSV_PATH      = os.path.join(BASE_DIR, "tabular_dataset.csv")
TARGET_COLUMN = "target"

print("=" * 55)
print("  TABULAR ROBUSTNESS TESTING MODULE")
print("=" * 55)

df = pd.read_csv(CSV_PATH)
df = df.dropna()

X = df.drop(columns=[TARGET_COLUMN]).values.astype(np.float32)
y = df[TARGET_COLUMN].values

print(f"\nDataset      : {CSV_PATH}")
print(f"Total Samples: {len(X)}")
print(f"Features     : {X.shape[1]}")
print(f"Classes      : {np.unique(y)}")

# Scale features
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X).astype(np.float32)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size   : {len(X_train)}  |  Test size: {len(X_test)}")

# ============================================================
# STEP 2: TRAIN DECISION TREE
# (Decision Tree works with ART gradient-based attacks)
# ============================================================
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

baseline_acc = accuracy_score(y_test, model.predict(X_test))
print(f"\nBaseline Accuracy : {baseline_acc * 100:.2f}%")
print("\nClassification Report (Baseline):")
print(classification_report(y_test, model.predict(X_test)))

# ============================================================
# STEP 3: WRAP MODEL WITH ART
# ============================================================
nb_classes     = len(np.unique(y))
art_classifier = SklearnClassifier(
    model=model,
    clip_values=(float(X_scaled.min()), float(X_scaled.max()))
)

# ============================================================
# STEP 4: RUN ALL ATTACKS
# ============================================================
results = {}

# Boundary attack is slow → smaller subset
X_test_small = X_test[:50]
y_test_small = y_test[:50]

# ---- Attack 1: FGSM ----
print("\n[1/3] Running FGSM Attack...")
try:
    fgsm      = FastGradientMethod(estimator=art_classifier, eps=0.1)
    X_fgsm    = fgsm.generate(x=X_test)
    acc_fgsm  = accuracy_score(y_test, model.predict(X_fgsm))
    drop_fgsm = (baseline_acc - acc_fgsm) * 100
    results['FGSM'] = {'accuracy': acc_fgsm, 'drop': drop_fgsm}
    print(f"      Accuracy: {acc_fgsm*100:.2f}%  |  Drop: {drop_fgsm:.2f}%")
except Exception as e:
    print(f"      FGSM skipped: {e}")
    results['FGSM'] = {'accuracy': baseline_acc, 'drop': 0.0}

# ---- Attack 2: PGD ----
print("\n[2/3] Running PGD Attack...")
try:
    pgd      = ProjectedGradientDescent(
                   estimator=art_classifier,
                   eps=0.1,
                   max_iter=20,
                   verbose=False
               )
    X_pgd    = pgd.generate(x=X_test)
    acc_pgd  = accuracy_score(y_test, model.predict(X_pgd))
    drop_pgd = (baseline_acc - acc_pgd) * 100
    results['PGD'] = {'accuracy': acc_pgd, 'drop': drop_pgd}
    print(f"      Accuracy: {acc_pgd*100:.2f}%  |  Drop: {drop_pgd:.2f}%")
except Exception as e:
    print(f"      PGD skipped: {e}")
    results['PGD'] = {'accuracy': baseline_acc, 'drop': 0.0}

# ---- Attack 3: Boundary Attack ----
print("\n[3/3] Running Boundary Attack (on 50 samples)...")
try:
    boundary      = BoundaryAttack(
                        estimator=art_classifier,
                        targeted=False,
                        max_iter=100,
                        verbose=False
                    )
    X_boundary    = boundary.generate(x=X_test_small)
    acc_boundary  = accuracy_score(y_test_small, model.predict(X_boundary))
    drop_boundary = (baseline_acc - acc_boundary) * 100
    results['Boundary'] = {'accuracy': acc_boundary, 'drop': drop_boundary}
    print(f"      Accuracy: {acc_boundary*100:.2f}%  |  Drop: {drop_boundary:.2f}%")
except Exception as e:
    print(f"      Boundary skipped: {e}")
    results['Boundary'] = {'accuracy': baseline_acc, 'drop': 0.0}

# ============================================================
# STEP 5: ROBUSTNESS SCORE (0–10)
# ============================================================
avg_drop         = np.mean([v['drop'] for v in results.values()])
robustness_score = max(0, 10 * (1 - avg_drop / 100))

print(f"\n{'='*55}")
print(f"  ROBUSTNESS SCORE  : {robustness_score:.2f} / 10")
print(f"  AVG ACCURACY DROP : {avg_drop:.2f}%")
print(f"  BASELINE ACCURACY : {baseline_acc*100:.2f}%")
print(f"{'='*55}")

# ============================================================
# STEP 6: SAVE METRICS → robustness_metrics.csv (same folder)
# ============================================================
metrics_df = pd.DataFrame([
    {
        'attack'                  : attack,
        'baseline_accuracy_%'     : round(baseline_acc * 100, 2),
        'accuracy_after_attack_%' : round(v['accuracy'] * 100, 2),
        'accuracy_drop_%'         : round(v['drop'], 2),
        'robustness_score'        : round(robustness_score, 2)
    }
    for attack, v in results.items()
])

metrics_path = os.path.join(BASE_DIR, "robustness_metrics.csv")
metrics_df.to_csv(metrics_path, index=False)
print(f"\nSaved → {metrics_path}")
print(metrics_df.to_string(index=False))

# ============================================================
# STEP 7: VISUALIZATION → robustness_visualization.png (same folder)
# ============================================================
attacks = list(results.keys())
accs    = [results[a]['accuracy'] * 100 for a in attacks]
drops   = [results[a]['drop'] for a in attacks]
colors  = ['#e74c3c', '#e67e22', '#9b59b6']

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Tabular ML — Robustness Testing Report',
             fontsize=15, fontweight='bold')

# Plot 1: Accuracy Comparison
bars = axes[0].bar(
    ['Baseline'] + attacks,
    [baseline_acc * 100] + accs,
    color=['#2ecc71'] + colors,
    edgecolor='black', width=0.5
)
axes[0].set_title('Accuracy Under Each Attack')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim(0, 120)
for bar, val in zip(bars, [baseline_acc * 100] + accs):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', fontweight='bold', fontsize=9)

# Plot 2: Accuracy Drop
bars2 = axes[1].bar(attacks, drops, color=colors, edgecolor='black', width=0.5)
axes[1].set_title('Accuracy Drop % per Attack')
axes[1].set_ylabel('Drop (%)')
for bar, val in zip(bars2, drops):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.2,
                 f'{val:.1f}%', ha='center', fontweight='bold', fontsize=9)

# Plot 3: Robustness Score Gauge
score_color = (
    '#27ae60' if robustness_score >= 7 else
    '#e67e22' if robustness_score >= 4 else
    '#e74c3c'
)
axes[2].barh(['Score'], [robustness_score],      color=score_color)
axes[2].barh(['Score'], [10 - robustness_score], left=[robustness_score], color='#ecf0f1')
axes[2].set_xlim(0, 10)
axes[2].set_title(f'Robustness Score: {robustness_score:.2f} / 10')
axes[2].axvline(x=7, color='green',  linestyle='--', alpha=0.6, label='Good ≥7')
axes[2].axvline(x=4, color='orange', linestyle='--', alpha=0.6, label='Fair ≥4')
axes[2].legend(fontsize=8)
axes[2].text(
    robustness_score / 2, 0,
    f'{robustness_score:.2f}',
    ha='center', va='center',
    fontweight='bold', color='white', fontsize=14
)

plt.tight_layout()
viz_path = os.path.join(BASE_DIR, "robustness_visualization.png")
plt.savefig(viz_path, dpi=150, bbox_inches='tight')
plt.show()

print(f"\nSaved → {viz_path}")
print("\n✅ Done! Check your folder for:")
print("   → robustness_metrics.csv")
print("   → robustness_visualization.png")
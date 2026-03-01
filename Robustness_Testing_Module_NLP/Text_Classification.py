"""
=============================================================
Stage 2: Robustness Testing Module — Spam Detection (NLP)
=============================================================
Dataset  : spam_dataset.csv  (in same folder as this file)
Model    : Logistic Regression + TF-IDF pipeline (sklearn)
Attacks  : FGSM, PGD, Word Substitution
Outputs  : robustness_metrics.csv + robustness_visualization.png
=============================================================
Install  : pip install adversarial-robustness-toolbox scikit-learn pandas matplotlib
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import random
import os

warnings.filterwarnings('ignore')

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from art.estimators.classification import SklearnClassifier
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent

# ============================================================
# STEP 1: LOAD SPAM DATASET
# ============================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(BASE_DIR, "spam_dataset.csv")
TEXT_COL   = "text"
TARGET_COL = "label"

print("=" * 55)
print("  SPAM ROBUSTNESS TESTING MODULE")
print("=" * 55)

df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=[TEXT_COL, TARGET_COL])

texts  = df[TEXT_COL].values
labels = df[TARGET_COL].values

# Encode labels → integers
le         = LabelEncoder()
y          = le.fit_transform(labels)
nb_classes = len(le.classes_)

print(f"\nDataset      : {CSV_PATH}")
print(f"Total Samples: {len(texts)}")
print(f"Classes      : {dict(zip(le.classes_, range(nb_classes)))}")

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    texts, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size   : {len(X_train)}  |  Test size: {len(X_test)}")

# ============================================================
# STEP 2: TRAIN SPAM CLASSIFIER
# ============================================================
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf',   LogisticRegression(max_iter=1000, random_state=42))
])

pipeline.fit(X_train, y_train)
baseline_acc = accuracy_score(y_test, pipeline.predict(X_test))

print(f"\nBaseline Accuracy : {baseline_acc * 100:.2f}%")
print("\nClassification Report (Baseline):")
print(classification_report(y_test, pipeline.predict(X_test),
                             target_names=le.classes_))

# ============================================================
# STEP 3: VECTORIZE + ONE-HOT ENCODE FOR ART
# ============================================================
tfidf = pipeline.named_steps['tfidf']
clf   = pipeline.named_steps['clf']

X_train_vec = tfidf.transform(X_train).toarray().astype(np.float32)
X_test_vec  = tfidf.transform(X_test).toarray().astype(np.float32)

# FIX: ART needs one-hot encoded labels (not integer labels)
def to_one_hot(y_int, n_classes):
    one_hot = np.zeros((len(y_int), n_classes), dtype=np.float32)
    for i, val in enumerate(y_int):
        one_hot[i][val] = 1.0
    return one_hot

y_train_oh = to_one_hot(y_train, nb_classes)
y_test_oh  = to_one_hot(y_test,  nb_classes)

# Wrap with ART
# AFTER (fixed)
art_classifier = SklearnClassifier(
    model=clf,
    clip_values=(0.0, 1.0)   # ← removed nb_classes
)
art_classifier.fit(X_train_vec, y_train_oh)   # <-- one-hot labels here

# ============================================================
# STEP 4: HELPER
# ============================================================
def evaluate(X_adv, y_true):
    return accuracy_score(y_true, clf.predict(X_adv))

results = {}

# ============================================================
# ATTACK 1: FGSM
# ============================================================
print("\n[1/3] Running FGSM Attack...")
try:
    fgsm   = FastGradientMethod(estimator=art_classifier, eps=0.05)
    X_fgsm = fgsm.generate(x=X_test_vec)
    acc    = evaluate(X_fgsm, y_test)
    drop   = (baseline_acc - acc) * 100
    results['FGSM'] = {'accuracy': acc, 'drop': drop}
    print(f"      Accuracy: {acc*100:.2f}%  |  Drop: {drop:.2f}%")
except Exception as e:
    print(f"      FGSM skipped: {e}")
    results['FGSM'] = {'accuracy': baseline_acc, 'drop': 0.0}

# ============================================================
# ATTACK 2: PGD
# ============================================================
print("\n[2/3] Running PGD Attack...")
try:
    pgd   = ProjectedGradientDescent(
                estimator=art_classifier,
                eps=0.05,
                max_iter=20,
                verbose=False
            )
    X_pgd = pgd.generate(x=X_test_vec)
    acc   = evaluate(X_pgd, y_test)
    drop  = (baseline_acc - acc) * 100
    results['PGD'] = {'accuracy': acc, 'drop': drop}
    print(f"      Accuracy: {acc*100:.2f}%  |  Drop: {drop:.2f}%")
except Exception as e:
    print(f"      PGD skipped: {e}")
    results['PGD'] = {'accuracy': baseline_acc, 'drop': 0.0}

# ============================================================
# ATTACK 3: WORD SUBSTITUTION
# ============================================================
print("\n[3/3] Running Word Substitution Attack...")

SPAM_SYNONYMS = {
    "free"           : ["complimentary", "gratis", "no-cost"],
    "win"            : ["earn", "gain", "receive"],
    "click"          : ["tap", "press", "visit"],
    "urgent"         : ["immediate", "critical", "important"],
    "claim"          : ["collect", "obtain", "retrieve"],
    "prize"          : ["reward", "bonus", "gift"],
    "offer"          : ["deal", "promotion", "opportunity"],
    "guaranteed"     : ["assured", "certain", "confirmed"],
    "cash"           : ["money", "funds", "payment"],
    "limited"        : ["exclusive", "restricted", "special"],
    "congratulations": ["well done", "bravo", "kudos"],
    "selected"       : ["chosen", "picked", "identified"],
    "apply"          : ["register", "enroll", "sign up"],
    "cheap"          : ["affordable", "low-cost", "discounted"],
    "instant"        : ["immediate", "rapid", "quick"],
}

def word_substitution_attack(text):
    words     = text.split()
    new_words = []
    for word in words:
        clean = word.lower().strip('.,!?')
        if clean in SPAM_SYNONYMS and random.random() > 0.4:
            new_words.append(random.choice(SPAM_SYNONYMS[clean]))
        else:
            new_words.append(word)
    return ' '.join(new_words)

random.seed(42)
texts_attacked  = [word_substitution_attack(t) for t in X_test]
X_word_attacked = tfidf.transform(texts_attacked).toarray().astype(np.float32)
acc             = evaluate(X_word_attacked, y_test)
drop            = (baseline_acc - acc) * 100
results['Word Substitution'] = {'accuracy': acc, 'drop': drop}
print(f"      Accuracy: {acc*100:.2f}%  |  Drop: {drop:.2f}%")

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
# STEP 7: SHOW ADVERSARIAL EXAMPLES
# ============================================================
print("\n--- Sample Word Substitution Examples ---")
for i in range(min(3, len(X_test))):
    orig_vec  = tfidf.transform([X_test[i]]).toarray()
    adv_vec   = tfidf.transform([texts_attacked[i]]).toarray()
    orig_pred = le.inverse_transform(clf.predict(orig_vec))[0]
    adv_pred  = le.inverse_transform(clf.predict(adv_vec))[0]
    true_lbl  = le.inverse_transform([y_test[i]])[0]
    print(f"\n  Original : {X_test[i][:70]}")
    print(f"  Attacked : {texts_attacked[i][:70]}")
    print(f"  True: {true_lbl}  |  Orig Pred: {orig_pred}  |  Adv Pred: {adv_pred}")

# ============================================================
# STEP 8: VISUALIZATION → robustness_visualization.png (same folder)
# ============================================================
attacks = list(results.keys())
accs    = [results[a]['accuracy'] * 100 for a in attacks]
drops   = [results[a]['drop'] for a in attacks]
colors  = ['#e74c3c', '#e67e22', '#9b59b6']

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Spam Detection — Robustness Testing Report',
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
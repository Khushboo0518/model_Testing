"""
Flask Dashboard for AI Robustness Testing Module
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import warnings
import json
import io
import base64

warnings.filterwarnings('ignore')

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from art.estimators.classification import SklearnClassifier
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent, BoundaryAttack

app = Flask(__name__)

# ── In-memory result store ──────────────────────────────────────────────────
last_results = {}


def run_robustness_test(df, target_column, eps=0.1, boundary_samples=50):
    """Core robustness testing logic (from your original script)."""
    df = df.dropna()
    X = df.drop(columns=[target_column]).values.astype(np.float32)
    y = df[target_column].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    baseline_acc = accuracy_score(y_test, model.predict(X_test))

    art_classifier = SklearnClassifier(
        model=model,
        clip_values=(float(X_scaled.min()), float(X_scaled.max()))
    )

    results = {}
    X_test_small = X_test[:boundary_samples]
    y_test_small = y_test[:boundary_samples]

    # FGSM
    try:
        fgsm = FastGradientMethod(estimator=art_classifier, eps=eps)
        X_fgsm = fgsm.generate(x=X_test)
        acc = accuracy_score(y_test, model.predict(X_fgsm))
        results['FGSM'] = {'accuracy': round(acc * 100, 2), 'drop': round((baseline_acc - acc) * 100, 2)}
    except Exception as e:
        results['FGSM'] = {'accuracy': round(baseline_acc * 100, 2), 'drop': 0.0, 'error': str(e)}

    # PGD
    try:
        pgd = ProjectedGradientDescent(estimator=art_classifier, eps=eps, max_iter=20, verbose=False)
        X_pgd = pgd.generate(x=X_test)
        acc = accuracy_score(y_test, model.predict(X_pgd))
        results['PGD'] = {'accuracy': round(acc * 100, 2), 'drop': round((baseline_acc - acc) * 100, 2)}
    except Exception as e:
        results['PGD'] = {'accuracy': round(baseline_acc * 100, 2), 'drop': 0.0, 'error': str(e)}

    # Boundary Attack
    try:
        boundary = BoundaryAttack(estimator=art_classifier, targeted=False, max_iter=100, verbose=False)
        X_boundary = boundary.generate(x=X_test_small)
        acc = accuracy_score(y_test_small, model.predict(X_boundary))
        results['Boundary'] = {'accuracy': round(acc * 100, 2), 'drop': round((baseline_acc - acc) * 100, 2)}
    except Exception as e:
        results['Boundary'] = {'accuracy': round(baseline_acc * 100, 2), 'drop': 0.0, 'error': str(e)}

    avg_drop = np.mean([v['drop'] for v in results.values()])
    robustness_score = round(max(0, 10 * (1 - avg_drop / 100)), 2)

    if robustness_score >= 7:
        maturity = "Level 4 – Quantified"
        maturity_color = "#00ff88"
    elif robustness_score >= 5:
        maturity = "Level 3 – Managed"
        maturity_color = "#f0c040"
    elif robustness_score >= 3:
        maturity = "Level 2 – Documented"
        maturity_color = "#ff8c42"
    else:
        maturity = "Level 1 – Performed"
        maturity_color = "#ff4560"

    return {
        'baseline_accuracy': round(baseline_acc * 100, 2),
        'robustness_score': robustness_score,
        'avg_drop': round(avg_drop, 2),
        'maturity': maturity,
        'maturity_color': maturity_color,
        'attacks': results,
        'dataset_info': {
            'total_samples': len(X),
            'features': X.shape[1],
            'classes': int(len(np.unique(y))),
            'train_size': len(X_train),
            'test_size': len(X_test),
        }
    }


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/run_test', methods=['POST'])
def run_test():
    global last_results
    try:
        file = request.files.get('csv_file')
        target_col = request.form.get('target_column', 'target').strip()
        eps = float(request.form.get('eps', 0.1))

        if not file:
            return jsonify({'error': 'No CSV file uploaded.'}), 400

        df = pd.read_csv(file)

        if target_col not in df.columns:
            return jsonify({'error': f'Column "{target_col}" not found. Available: {list(df.columns)}'}), 400

        result = run_robustness_test(df, target_col, eps=eps)
        last_results = result
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download_csv')
def download_csv():
    global last_results
    if not last_results:
        return "No results yet.", 400

    rows = []
    for attack, v in last_results['attacks'].items():
        rows.append({
            'attack': attack,
            'baseline_accuracy_%': last_results['baseline_accuracy'],
            'accuracy_after_attack_%': v['accuracy'],
            'accuracy_drop_%': v['drop'],
            'robustness_score': last_results['robustness_score']
        })

    df = pd.DataFrame(rows)
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)

    from flask import Response
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=robustness_metrics.csv'}
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)
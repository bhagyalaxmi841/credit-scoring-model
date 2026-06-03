"""
Credit Scoring — Model Training & Evaluation
Trains Logistic Regression, Decision Tree, and Random Forest classifiers.
Produces comprehensive metrics, confusion matrices, and ROC curves.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.model_selection import cross_val_score

from data.generate_dataset import generate_credit_dataset
from models.feature_engineering import CreditFeatureEngineer

# ── Color palette ──────────────────────────────────────────────
COLORS = {
    'rf': '#185FA5',
    'lr': '#0F6E56',
    'dt': '#854F0B',
    'gb': '#993556',
    'pos': '#1D9E75',
    'neg': '#D85A30',
    'bg': '#F8F9FA',
}

PLOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


def get_models():
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=8, min_samples_split=20, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_split=10, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Train model and compute all metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')

    metrics = {
        'name': name,
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'f1': round(f1_score(y_test, y_pred), 4),
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
        'cv_auc_mean': round(cv_scores.mean(), 4),
        'cv_auc_std': round(cv_scores.std(), 4),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'y_prob': y_prob,
        'y_pred': y_pred,
        'fpr': None,
        'tpr': None,
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    metrics['fpr'] = fpr
    metrics['tpr'] = tpr
    return metrics


# ── Plots ──────────────────────────────────────────────────────

def plot_roc_curves(all_metrics):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor('white')

    palette = [COLORS['lr'], COLORS['dt'], COLORS['rf'], COLORS['gb']]
    for i, m in enumerate(all_metrics):
        ax.plot(m['fpr'], m['tpr'], lw=2, color=palette[i],
                label=f"{m['name']} (AUC = {m['roc_auc']:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random classifier')
    ax.fill_between([0, 1], [0, 1], alpha=0.03, color='gray')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — All Models', fontsize=14, fontweight='bold', pad=12)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/roc_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✔ Saved: roc_curves.png")


def plot_confusion_matrix(metrics, model_name_short):
    cm = np.array(metrics['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(5, 4))
    cmap = sns.color_palette("Blues", as_cmap=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                xticklabels=['Predicted 0', 'Predicted 1'],
                yticklabels=['Actual 0', 'Actual 1'],
                linewidths=0.5, linecolor='white', cbar=False)
    ax.set_title(f'Confusion Matrix — {metrics["name"]}', fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/confusion_{model_name_short}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✔ Saved: confusion_{model_name_short}.png")


def plot_feature_importance(model, feature_names, model_name, model_key):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return

    indices = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(range(len(indices)), importances[indices],
                   color=COLORS.get(model_key, '#185FA5'), alpha=0.85, edgecolor='white')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.set_title(f'Feature Importance — {model_name}', fontsize=13, fontweight='bold', pad=10)
    ax.grid(True, axis='x', alpha=0.3)
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/feature_importance_{model_key}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✔ Saved: feature_importance_{model_key}.png")


def plot_metrics_comparison(all_metrics):
    names = [m['name'] for m in all_metrics]
    metric_keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    palette = [COLORS['lr'], COLORS['dt'], COLORS['rf'], COLORS['gb']]

    x = np.arange(len(metric_keys))
    width = 0.18
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor('white')

    for i, (m, color) in enumerate(zip(all_metrics, palette)):
        vals = [m[k] for k in metric_keys]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=m['name'], color=color, alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x); ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0.6, 1.05)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/metrics_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✔ Saved: metrics_comparison.png")


def plot_score_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor('white')

    # Credit score distribution by class
    ax = axes[0]
    for label, color, name in [(1, COLORS['pos'], 'Creditworthy'), (0, COLORS['neg'], 'Not Creditworthy')]:
        subset = df[df['creditworthy'] == label]['credit_score']
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=name, edgecolor='white')
    ax.set_xlabel('Credit Score', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Credit Score Distribution by Class', fontsize=12, fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_facecolor(COLORS['bg'])

    # Payment history vs credit utilization scatter
    ax2 = axes[1]
    colors_arr = [COLORS['pos'] if c == 1 else COLORS['neg'] for c in df['creditworthy']]
    ax2.scatter(df['credit_utilization'], df['payment_history_score'],
                c=colors_arr, alpha=0.3, s=12, edgecolors='none')
    ax2.set_xlabel('Credit Utilization', fontsize=11)
    ax2.set_ylabel('Payment History Score', fontsize=11)
    ax2.set_title('Credit Utilization vs Payment History', fontsize=12, fontweight='bold')
    ax2.set_facecolor(COLORS['bg'])
    patches = [mpatches.Patch(color=COLORS['pos'], label='Creditworthy'),
               mpatches.Patch(color=COLORS['neg'], label='Not Creditworthy')]
    ax2.legend(handles=patches)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/data_exploration.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✔ Saved: data_exploration.png")


def plot_cross_val(all_metrics):
    names = [m['name'] for m in all_metrics]
    means = [m['cv_auc_mean'] for m in all_metrics]
    stds = [m['cv_auc_std'] for m in all_metrics]
    palette = [COLORS['lr'], COLORS['dt'], COLORS['rf'], COLORS['gb']]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor('white')
    bars = ax.barh(names, means, xerr=stds, color=palette, alpha=0.85,
                   edgecolor='white', capsize=5, error_kw={'elinewidth': 1.5})
    for bar, val in zip(bars, means):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=10, fontweight='bold')
    ax.set_xlabel('5-Fold CV ROC-AUC (mean ± std)', fontsize=11)
    ax.set_title('Cross-Validation Performance', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlim(0.6, 1.02)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/cross_validation.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✔ Saved: cross_validation.png")


# ── Main ───────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  CREDIT SCORING MODEL — TRAINING PIPELINE")
    print("=" * 60)

    print("\n[1/5] Generating dataset...")
    df = generate_credit_dataset(n_samples=2000)
    df.to_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'credit_data.csv'), index=False)
    print(f"  ✔ {len(df)} samples | Class balance: {df['creditworthy'].value_counts().to_dict()}")

    print("\n[2/5] Feature engineering...")
    engineer = CreditFeatureEngineer()
    splits = engineer.prepare(df, target_col='creditworthy')
    X_train = splits['X_train']
    X_test = splits['X_test']
    y_train = splits['y_train']
    y_test = splits['y_test']
    feature_names = splits['feature_names']
    print(f"  ✔ {len(feature_names)} features | Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n[3/5] Training & evaluating models...")
    models = get_models()
    all_metrics = []
    trained_models = {}

    for name, model in models.items():
        print(f"  → {name}...")
        m = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        all_metrics.append(m)
        trained_models[name] = model
        print(f"     Accuracy: {m['accuracy']:.4f} | F1: {m['f1']:.4f} | AUC: {m['roc_auc']:.4f} | CV-AUC: {m['cv_auc_mean']:.4f} ± {m['cv_auc_std']:.4f}")

    print("\n[4/5] Generating plots...")
    plot_score_distribution(df)
    plot_roc_curves(all_metrics)
    plot_metrics_comparison(all_metrics)
    plot_cross_val(all_metrics)

    model_keys = ['lr', 'dt', 'rf', 'gb']
    model_name_map = {
        'Logistic Regression': 'lr',
        'Decision Tree': 'dt',
        'Random Forest': 'rf',
        'Gradient Boosting': 'gb',
    }
    for m, (name, model) in zip(all_metrics, trained_models.items()):
        key = model_name_map[name]
        plot_confusion_matrix(m, key)
        plot_feature_importance(model, feature_names, name, key)

    print("\n[5/5] Saving results...")
    report_data = []
    for m in all_metrics:
        report_data.append({
            'model': m['name'],
            'accuracy': m['accuracy'],
            'precision': m['precision'],
            'recall': m['recall'],
            'f1': m['f1'],
            'roc_auc': m['roc_auc'],
            'cv_auc_mean': m['cv_auc_mean'],
            'cv_auc_std': m['cv_auc_std'],
        })
    report_df = pd.DataFrame(report_data)
    report_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports', 'model_results.csv')
    report_df.to_csv(report_path, index=False)
    print(f"  ✔ Saved: reports/model_results.csv")

    print("\n" + "=" * 60)
    print("  SUMMARY — Best Model by ROC-AUC")
    print("=" * 60)
    best = max(all_metrics, key=lambda x: x['roc_auc'])
    print(f"  Model     : {best['name']}")
    print(f"  Accuracy  : {best['accuracy']:.4f}")
    print(f"  Precision : {best['precision']:.4f}")
    print(f"  Recall    : {best['recall']:.4f}")
    print(f"  F1-Score  : {best['f1']:.4f}")
    print(f"  ROC-AUC   : {best['roc_auc']:.4f}")
    print(f"  CV AUC    : {best['cv_auc_mean']:.4f} ± {best['cv_auc_std']:.4f}")
    print("=" * 60)
    print(f"\n  All plots saved to: plots/")
    print(f"  Results saved to : reports/model_results.csv")

    return all_metrics, trained_models, engineer, splits


if __name__ == "__main__":
    main()

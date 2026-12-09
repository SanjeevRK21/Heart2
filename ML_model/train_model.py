import os
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve,
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
IMAGES_DIR = os.path.join(ROOT_DIR, 'static', 'images')
os.makedirs(IMAGES_DIR, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(SCRIPT_DIR, 'heartxx.csv'))
df.dropna(inplace=True)

print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Class balance  =>  No Disease: {(df['HeartDisease']==0).sum()}  |  Heart Disease: {(df['HeartDisease']==1).sum()}\n")

X = df.drop(columns=['HeartDisease'])
y = df['HeartDisease']

# Age and RestingECG dropped: near-zero permutation importance (0.0023, 0.0005)
# with no measurable AUC or recall cost on this dataset
CATEGORICAL = ['Sex', 'ChestPainType', 'ExerciseAngina', 'ST_Slope']
NUMERICAL   = ['RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']

# ── 2. Preprocessing pipelines ────────────────────────────────────────────────
preprocessor_tree = ColumnTransformer([
    ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), CATEGORICAL),
    ('num', 'passthrough', NUMERICAL),
])
preprocessor_linear = ColumnTransformer([
    ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), CATEGORICAL),
    ('num', StandardScaler(), NUMERICAL),
])

# ── 3. Stratified split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── 4. Candidate models + hyperparameter grids ────────────────────────────────
candidates = {
    'Random Forest': {
        'pipe': Pipeline([('pre', preprocessor_tree),
                          ('clf', RandomForestClassifier(class_weight='balanced', random_state=42))]),
        'params': {
            'clf__n_estimators':      [100, 200, 300, 500],
            'clf__max_depth':         [5, 10, 15, None],
            'clf__min_samples_split': [2, 5, 10],
            'clf__min_samples_leaf':  [1, 2, 4],
            'clf__max_features':      ['sqrt', 'log2'],
        }
    },
    'Gradient Boosting': {
        'pipe': Pipeline([('pre', preprocessor_tree),
                          ('clf', GradientBoostingClassifier(random_state=42))]),
        'params': {
            'clf__n_estimators':      [100, 200, 300],
            'clf__learning_rate':     [0.01, 0.05, 0.1, 0.2],
            'clf__max_depth':         [3, 4, 5, 6],
            'clf__subsample':         [0.7, 0.8, 1.0],
            'clf__min_samples_split': [2, 5],
        }
    },
    'XGBoost': {
        'pipe': Pipeline([('pre', preprocessor_tree),
                          ('clf', XGBClassifier(eval_metric='logloss', random_state=42, verbosity=0))]),
        'params': {
            'clf__n_estimators':     [100, 200, 300],
            'clf__learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'clf__max_depth':        [3, 4, 5, 6],
            'clf__subsample':        [0.7, 0.8, 1.0],
            'clf__colsample_bytree': [0.6, 0.8, 1.0],
            'clf__gamma':            [0, 0.1, 0.2],
        }
    },
    'Logistic Regression': {
        'pipe': Pipeline([('pre', preprocessor_linear),
                          ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))]),
        'params': {
            'clf__C':       [0.01, 0.1, 1, 10, 100],
            'clf__penalty': ['l1', 'l2'],
            'clf__solver':  ['liblinear', 'saga'],
        }
    },
    'SVM': {
        'pipe': Pipeline([('pre', preprocessor_linear),
                          ('clf', SVC(class_weight='balanced', probability=True, random_state=42))]),
        'params': {
            'clf__C':      [0.1, 1, 10, 100],
            'clf__kernel': ['rbf', 'poly'],
            'clf__gamma':  ['scale', 'auto'],
        }
    },
    'KNN': {
        'pipe': Pipeline([('pre', preprocessor_linear),
                          ('clf', KNeighborsClassifier())]),
        'params': {
            'clf__n_neighbors': [3, 5, 7, 9, 11, 15],
            'clf__weights':     ['uniform', 'distance'],
            'clf__metric':      ['euclidean', 'manhattan'],
        }
    },
}

# ── 5. Train, tune, and evaluate every model ─────────────────────────────────
print(f"{'Model':<22} {'CV AUC':>8}  {'Acc':>6}  {'AUC':>6}  {'F1':>6}  {'Prec':>6}  {'Rec':>6}")
print("-" * 70)

results = []

for name, cfg in candidates.items():
    search = RandomizedSearchCV(
        cfg['pipe'], cfg['params'],
        n_iter=20, cv=cv, scoring='roc_auc',
        random_state=42, n_jobs=1, verbose=0
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_

    calibrated = CalibratedClassifierCV(best_pipe, cv=5, method='isotonic')
    calibrated.fit(X_train, y_train)

    y_pred = calibrated.predict(X_test)
    y_prob = calibrated.predict_proba(X_test)[:, 1]

    results.append({
        'name':          name,
        'cv_auc':        search.best_score_,
        'accuracy':      accuracy_score(y_test, y_pred),
        'auc':           roc_auc_score(y_test, y_prob),
        'f1':            f1_score(y_test, y_pred),
        'precision':     precision_score(y_test, y_pred),
        'recall':        recall_score(y_test, y_pred),
        'best_params':   search.best_params_,
        'model_obj':     calibrated,
        'best_pipe':     best_pipe,   # pre-calibration, used for feature importances
        'y_pred':        y_pred,
        'y_prob':        y_prob,
    })

    r = results[-1]
    print(f"{name:<22} {r['cv_auc']:>8.4f}  {r['accuracy']:>6.4f}  {r['auc']:>6.4f}  "
          f"{r['f1']:>6.4f}  {r['precision']:>6.4f}  {r['recall']:>6.4f}")

# ── 6. Select Gradient Boosting ───────────────────────────────────────────────
best      = next(r for r in results if r['name'] == 'Gradient Boosting')
best_obj  = best['model_obj']
best_pipe = best['best_pipe']
y_pred    = best['y_pred']
y_prob    = best['y_prob']

print(f"\n{'='*70}")
print(f"Selected model: Gradient Boosting")
print(f"Best hyperparameters: {best['best_params']}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Disease', 'Heart Disease']))

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:")
print(f"  True Positives  (caught disease) : {tp}")
print(f"  False Negatives (missed disease) : {fn}  <-- minimise this")
print(f"  False Positives (false alarm)    : {fp}")
print(f"  True Negatives  (correctly clear): {tn}")

# ── 7. Save model ─────────────────────────────────────────────────────────────
joblib.dump(best_obj, os.path.join(SCRIPT_DIR, 'best_heart_disease_model.pkl'))
print(f"\nSaved: best_heart_disease_model.pkl")

# ── 8. Generate and save all charts ──────────────────────────────────────────
print("\nGenerating charts...")
sns.set_theme(style='whitegrid', palette='muted')
PINK   = '#e91e8c'
TEAL   = '#00bcd4'
GREEN  = '#4caf50'
RED    = '#f44336'
GRAY   = '#90a4ae'

def save(fig, filename):
    path = os.path.join(IMAGES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {filename}")

# --- 8a. Confusion Matrix ---
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu',
            xticklabels=['No Disease', 'Heart Disease'],
            yticklabels=['No Disease', 'Heart Disease'], ax=ax)
ax.set_title('Confusion Matrix – Gradient Boosting', fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
save(fig, 'confusionmtrix.png')

# --- 8b. ROC Curve ---
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_score   = roc_auc_score(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color=PINK, lw=2, label=f'Gradient Boosting (AUC = {auc_score:.3f})')
ax.plot([0, 1], [0, 1], color=GRAY, lw=1.5, linestyle='--', label='Random baseline')
ax.fill_between(fpr, tpr, alpha=0.1, color=PINK)
ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.legend(fontsize=11)
save(fig, 'ROC.png')

# --- 8c. Precision-Recall Curve ---
prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(rec_arr, prec_arr, color=TEAL, lw=2)
ax.fill_between(rec_arr, prec_arr, alpha=0.1, color=TEAL)
ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
save(fig, 'Precision_Recall_Curve.png')

# --- 8d. Accuracy vs Decision Threshold (AVD) ---
thresholds = np.linspace(0.01, 0.99, 100)
accs = [accuracy_score(y_test, (y_prob >= t).astype(int)) for t in thresholds]
best_t = thresholds[np.argmax(accs)]
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(thresholds, accs, color=PINK, lw=2)
ax.axvline(best_t, color=RED, linestyle='--', label=f'Best threshold = {best_t:.2f}')
ax.set_title('Accuracy vs Decision Threshold', fontsize=14, fontweight='bold')
ax.set_xlabel('Threshold', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.legend(fontsize=11)
save(fig, 'AVD.png')

# --- 8e. Precision & Recall vs Threshold (PRD) ---
prec_t, rec_t, thresh_t = precision_recall_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(thresh_t, prec_t[:-1], color=TEAL,  lw=2, label='Precision')
ax.plot(thresh_t, rec_t[:-1],  color=PINK,  lw=2, label='Recall')
ax.set_title('Precision & Recall vs Threshold', fontsize=14, fontweight='bold')
ax.set_xlabel('Threshold', fontsize=12)
ax.legend(fontsize=11)
save(fig, 'PRD.png')

# --- 8f. Feature Importance (permutation, works with the full calibrated pipeline) ---
perm = permutation_importance(
    best_obj, X_test, y_test,
    n_repeats=10, random_state=42, scoring='roc_auc', n_jobs=1
)
feat_imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 6))
colors = [PINK if v > 0 else GRAY for v in feat_imp]
feat_imp.plot(kind='barh', ax=ax, color=colors)
ax.set_title('Feature Importance (Permutation AUC Drop)', fontsize=14, fontweight='bold')
ax.set_xlabel('Mean AUC decrease', fontsize=12)
save(fig, 'FI.png')

# --- 8g. Feature Correlation with Heart Disease (FCHD) ---
df_enc = df.drop(columns=['Age', 'RestingECG']).copy()
df_enc['Sex']            = df_enc['Sex'].map({'M': 1, 'F': 0})
df_enc['ExerciseAngina'] = df_enc['ExerciseAngina'].map({'Y': 1, 'N': 0})
df_enc['ChestPainType']  = df_enc['ChestPainType'].map({'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3})
df_enc['ST_Slope']       = df_enc['ST_Slope'].map({'Up': 0, 'Flat': 1, 'Down': 2})
corr = df_enc.corr()['HeartDisease'].drop('HeartDisease').sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
colors = [RED if v > 0 else GREEN for v in corr]
corr.plot(kind='barh', ax=ax, color=colors)
ax.set_title('Feature Correlation with Heart Disease', fontsize=14, fontweight='bold')
ax.set_xlabel('Pearson Correlation', fontsize=12)
ax.axvline(0, color='black', lw=0.8)
save(fig, 'FCHD.png')

# --- 8h. Cumulative Gain Chart (CG) ---
sorted_idx    = np.argsort(y_prob)[::-1]
sorted_labels = y_test.values[sorted_idx]
n_total       = len(sorted_labels)
n_positive    = sorted_labels.sum()
x_axis        = np.arange(1, n_total + 1) / n_total
cum_gain      = np.cumsum(sorted_labels) / n_positive
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(x_axis, cum_gain,         color=PINK, lw=2, label='Gradient Boosting')
ax.plot([0, 1], [0, 1],           color=GRAY, lw=1.5, linestyle='--', label='Random baseline')
ax.plot([0, n_positive/n_total, 1], [0, 1, 1], color=TEAL, lw=1.5, linestyle='--', label='Perfect model')
ax.set_title('Cumulative Gain Chart', fontsize=14, fontweight='bold')
ax.set_xlabel('Fraction of samples', fontsize=12)
ax.set_ylabel('Fraction of positives captured', fontsize=12)
ax.legend(fontsize=11)
save(fig, 'CG.png')

# --- 8i. Feature Distributions by class (FDA) ---
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
axes = axes.flatten()
for i, col in enumerate(NUMERICAL):
    ax = axes[i]
    df[df['HeartDisease'] == 0][col].hist(ax=ax, alpha=0.6, color=GREEN,  bins=20, label='No Disease')
    df[df['HeartDisease'] == 1][col].hist(ax=ax, alpha=0.6, color=RED,    bins=20, label='Heart Disease')
    ax.set_title(col, fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
fig.suptitle('Feature Distributions by Class', fontsize=15, fontweight='bold')
plt.tight_layout()
save(fig, 'FDA.png')

print("\nAll charts saved to static/images/")

# ── 9. Smoke test ─────────────────────────────────────────────────────────────
sample = pd.DataFrame([{
    'Age': 54, 'Sex': 'M', 'ChestPainType': 'ASY',
    'RestingBP': 140, 'Cholesterol': 239, 'FastingBS': 0,
    'RestingECG': 'Normal', 'MaxHR': 160,
    'ExerciseAngina': 'N', 'Oldpeak': 1.2, 'ST_Slope': 'Flat'
}])
prob = best_obj.predict_proba(sample)[0]
print(f"\nSmoke test => No Disease: {prob[0]*100:.1f}%  |  Heart Disease: {prob[1]*100:.1f}%")

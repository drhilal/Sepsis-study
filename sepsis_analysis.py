

import numpy as np
import pandas as pd
import warnings
import pickle
from collections import Counter

from sklearn.model_selection import LeaveOneOut, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight
from interpret.glassbox import ExplainableBoostingClassifier
from imblearn.over_sampling import BorderlineSMOTE

warnings.filterwarnings('ignore')

# =============================================================================
# 1. DATA LOADING
# =============================================================================
df    = pd.read_excel('sep.xlsx', sheet_name='Sayfa2')
X_raw = df.drop('Factors', axis=1)
y     = df['Factors'].values

print(f"Dataset: {X_raw.shape[0]} samples, {X_raw.shape[1]} NMR metabolite features")
print(f"Class distribution — Sepsis: {y.sum()}, Control: {(y==0).sum()}")

# =============================================================================
# 2. FEATURE ENGINEERING

# =============================================================================
X_df = X_raw.copy()
X_df['ATP_ADP_ratio'] = X_df['ATP'] / (X_df['ADP'] + 1e-6)  
X_df['ATP_AMP_ratio'] = X_df['ATP'] / (X_df['AMP'] + 1e-6)  
X_df['Gln_Glu_ratio'] = X_df['Glutamine'] / (X_df['Glutamate'] + 1e-6)  

feature_names = X_df.columns.tolist()
X_base        = X_df.values
n_pos         = int(y.sum())
n_neg         = int((y == 0).sum())

print(f"Feature matrix: {X_base.shape[0]} × {X_base.shape[1]} (22 candidate features)")

# =============================================================================
# 3. EXPORT ANALYTIC DATASET 

# =============================================================================
export_df = X_df.copy()
export_df.insert(0, 'Group',    ['Sepsis' if yi == 1 else 'Control' for yi in y])
export_df.insert(0, 'SampleID', [f"Sample_{i+1:02d}" for i in range(len(y))])
export_df.to_csv('Supplementary_Table_S3_Analytic_Dataset.csv', index=False)
print("Supplementary Table S3 (analytic dataset) exported.")

# =============================================================================
# 4. HYPERPARAMETER SEARCH SPACES
# =============================================================================

# EBM: 
# Parameters span:
#   learning_rate    : 0.001, 0.003, 0.005, 0.008, 0.010, 0.020, 0.050
#   max_bins         : 64, 128, 256
#   min_samples_leaf : 1, 2, 3, 5
#   outer_bags       : 8, 12, 16, 20
#   max_rounds       : 100, 150, 200, 250, 300, 400, 500
#   interactions     : 0, 3, 5, 7
EBM_CONFIGS = [
    {'learning_rate':0.001,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':400,'interactions':5},
    {'learning_rate':0.003,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':300,'interactions':7},
    {'learning_rate':0.005,'max_bins': 64,'min_samples_leaf':1,'outer_bags':16,'max_rounds':400,'interactions':5},
    {'learning_rate':0.005,'max_bins':128,'min_samples_leaf':1,'outer_bags':16,'max_rounds':400,'interactions':5},
    {'learning_rate':0.005,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':300,'interactions':0},
    {'learning_rate':0.005,'max_bins':256,'min_samples_leaf':3,'outer_bags':12,'max_rounds':250,'interactions':5},
    {'learning_rate':0.005,'max_bins':256,'min_samples_leaf':1,'outer_bags':20,'max_rounds':300,'interactions':5},
    {'learning_rate':0.008,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':300,'interactions':5},
    {'learning_rate':0.010,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':200,'interactions':5},
    {'learning_rate':0.010,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':250,'interactions':7},
    {'learning_rate':0.010,'max_bins':128,'min_samples_leaf':5,'outer_bags': 8,'max_rounds':100,'interactions':3},
    {'learning_rate':0.020,'max_bins':256,'min_samples_leaf':1,'outer_bags':16,'max_rounds':150,'interactions':5},
    {'learning_rate':0.050,'max_bins':128,'min_samples_leaf':2,'outer_bags':12,'max_rounds':100,'interactions':3},
]

# SVM: 

SVM_GRID = {
    'base_estimator__C':      [0.01, 0.1, 1.0, 10, 100],
    'base_estimator__kernel': ['rbf', 'linear', 'poly'],
    'base_estimator__gamma':  ['scale', 'auto', 0.001, 0.01, 0.1],
}

# Logistic Regression: .

LR_GRID = {
    'C':       [0.001, 0.01, 0.1, 1.0, 10, 100],
    'penalty': ['l1', 'l2'],
}

# Gradient Boosting: 
GBM_GRID = {
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth':     [3, 5, 7, 10],
    'n_estimators':  [50, 100, 200, 500],
    'subsample':     [0.6, 0.8, 1.0],
}

# AdaBoost: 
ADA_GRID = {
    'learning_rate': [0.01, 0.1, 0.5, 1.0, 1.5],
    'n_estimators':  [50, 100, 200, 500],
}

# =============================================================================
# 5. PREPROCESSING FUNCTION

# =============================================================================
def preprocess_fold(X_train, X_test):
    # Step 1: log₁(x+1) transformation
    X_tr_log = np.log1p(np.clip(X_train, 0, None))
    X_te_log = np.log1p(np.clip(X_test,  0, None))
    # Step 2: KNN imputation (k=5, Euclidean distance)
    imputer  = KNNImputer(n_neighbors=5)
    X_tr_imp = imputer.fit_transform(X_tr_log)
    X_te_imp = imputer.transform(X_te_log)
    # Step 3: StandardScaler (zero mean, unit variance)
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr_imp)
    X_te_sc  = scaler.transform(X_te_imp)
    return X_tr_sc, X_te_sc


# =============================================================================
# 6. EBM INNER CV FUNCTION

# =============================================================================
def tune_ebm(X_tr_sc, y_tr, inner_cv):
    best_auc, best_cfg = -1, 0
    config_aucs = []
    for cfg_idx, params in enumerate(EBM_CONFIGS):
        fold_aucs = []
        for tr_in, val_in in inner_cv.split(X_tr_sc, y_tr):
            try:
                clf = ExplainableBoostingClassifier(**params, random_state=42)
                clf.fit(X_tr_sc[tr_in], y_tr[tr_in])
                prob = clf.predict_proba(X_tr_sc[val_in])[:, 1]
                if len(np.unique(y_tr[val_in])) > 1:
                    fold_aucs.append(roc_auc_score(y_tr[val_in], prob))
            except Exception:
                pass
        mean_auc = np.mean(fold_aucs) if fold_aucs else np.nan
        config_aucs.append(mean_auc)
        if not np.isnan(mean_auc) and mean_auc > best_auc:
            best_auc, best_cfg = mean_auc, cfg_idx
    return best_cfg, config_aucs


# =============================================================================
# 7. PERFORMANCE METRICS
# =============================================================================
def compute_metrics(y_true, preds, probs, n_pos, n_neg):
    tp = int(((preds == 1) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    sens = tp / n_pos
    spec = tn / n_neg
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    acc  = (tp + tn) / len(y_true)
    f1   = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 0.0
    
    F, H  = 1 - spec, sens
    A_min = (sens + spec) / 2
    if   F <= 0.5 and H > 0.5: A_max = 1 - 2*F*(1-H)
    elif F <= H   and H <= 0.5: A_max = 1 - F/(2*H) if H > 0 else 0.5
    else:                       A_max = 1 - (1-H)/(2*(1-F)) if F < 1 else 0.5
    roc_zm = (A_min + A_max) / 2
    pr     = average_precision_score(y_true, probs)
    brier  = brier_score_loss(y_true, probs)
    return dict(TP=tp, TN=tn, FP=fp, FN=fn,
                Sens=sens, Spec=spec, PPV=ppv, NPV=npv,
                Acc=acc, F1=f1, ROC_ZM=roc_zm, PR=pr, Brier=brier)


def bootstrap_ci(y_true, vals, fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        try:
            scores.append(fn(y_true[idx], vals[idx]))
        except Exception:
            pass
    return (max(0.0, float(np.percentile(scores, 2.5))),
            min(1.0, float(np.percentile(scores, 97.5))))


# =============================================================================
# 8. NESTED LOOCV 
# =============================================================================
def run_nested_loocv(X, y, use_smote=True, analysis_name="Primary"):
    """
    Fully nested LOOCV.

    use_smote=True  → Primary analysis:
                      BorderlineSMOTE applied to full 38-sample training partition
                      AFTER inner CV hyperparameter selection. SVM and LR use
                      class_weight=None (SMOTE already balances classes).

    use_smote=False → Sensitivity analysis:
                      No synthetic oversampling. Class imbalance addressed uniformly
                      across all five models via cost-sensitive learning:
                      compute_sample_weight('balanced') passed to each model's fit().
                      SVM and LR use class_weight=None for consistency.
    """
    print(f"\n{'='*60}")
    print(f"  {analysis_name} Analysis  |  BorderlineSMOTE = {use_smote}")
    print(f"{'='*60}")

    model_names  = ['EBM', 'SVM', 'LR', 'GBM', 'AdaBoost']
    all_preds    = {m: np.zeros(len(y)) for m in model_names}
    all_probs    = {m: np.zeros(len(y)) for m in model_names}
    ebm_sels     = []   # selected config index per outer fold
    ebm_cfg_aucs = []   # 13 inner-CV AUC values per outer fold

    for fold_idx, (train_idx, test_idx) in enumerate(LeaveOneOut().split(X)):
        if fold_idx % 10 == 0:
            print(f"  Outer fold {fold_idx+1}/{len(y)} ...", flush=True)

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr        = y[train_idx]

        # Steps 1–3: preprocessing (fit on training partition only)
        X_tr_sc, X_te_sc = preprocess_fold(X_tr, X_te)

        # Step 4: 3-fold inner CV for hyperparameter selection
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        # ── EBM ──────────────────────────────────────────────────────
        best_cfg, cfg_aucs = tune_ebm(X_tr_sc, y_tr, inner_cv)
        ebm_sels.append(best_cfg)
        ebm_cfg_aucs.append(cfg_aucs)

        # Step 5: class balancing
        if use_smote:
            try:
                bl = BorderlineSMOTE(random_state=42, k_neighbors=3)
                X_tr_f, y_tr_f = bl.fit_resample(X_tr_sc, y_tr)
            except Exception:
                X_tr_f, y_tr_f = X_tr_sc, y_tr
            sw = None  
        else:
            
            X_tr_f, y_tr_f = X_tr_sc, y_tr
            sw = compute_sample_weight('balanced', y_tr)

        # Step 6: final model training (EBM)
        ebm_clf = ExplainableBoostingClassifier(
            **EBM_CONFIGS[best_cfg], random_state=42)
        ebm_clf.fit(X_tr_f, y_tr_f, sample_weight=sw)
        all_preds['EBM'][test_idx] = ebm_clf.predict(X_te_sc)
        all_probs['EBM'][test_idx] = ebm_clf.predict_proba(X_te_sc)[:, 1]

        # ── SVM ──────────────────────────────────────────────────────
        
        base_svm = SVC(probability=False, random_state=42, class_weight=None)
        cal_svm  = CalibratedClassifierCV(base_svm, cv=3, method='sigmoid')
        try:
            srch = RandomizedSearchCV(cal_svm, SVM_GRID, n_iter=15,
                                      cv=inner_cv, scoring='roc_auc',
                                      random_state=42, n_jobs=1)
            srch.fit(X_tr_sc, y_tr)
            best_svm = srch.best_estimator_
        except Exception:
            best_svm = CalibratedClassifierCV(
                SVC(C=1.0, kernel='rbf', gamma='scale',
                    class_weight=None, random_state=42),
                cv=3, method='sigmoid')
        best_svm.fit(X_tr_f, y_tr_f, sample_weight=sw)
        all_preds['SVM'][test_idx] = best_svm.predict(X_te_sc)
        all_probs['SVM'][test_idx] = best_svm.predict_proba(X_te_sc)[:, 1]

        # ── Logistic Regression ───────────────────────────────────────
        
        try:
            srch = RandomizedSearchCV(
                LogisticRegression(max_iter=1000, solver='saga',
                                   class_weight=None, random_state=42),
                LR_GRID, n_iter=12,
                cv=inner_cv, scoring='roc_auc',
                random_state=42, n_jobs=1)
            srch.fit(X_tr_sc, y_tr)
            best_lr = srch.best_estimator_
        except Exception:
            best_lr = LogisticRegression(
                C=1.0, penalty='l2', max_iter=1000,
                solver='liblinear', class_weight=None, random_state=42)
        best_lr.fit(X_tr_f, y_tr_f, sample_weight=sw)
        all_preds['LR'][test_idx] = best_lr.predict(X_te_sc)
        all_probs['LR'][test_idx] = best_lr.predict_proba(X_te_sc)[:, 1]

        # ── Gradient Boosting ─────────────────────────────────────────
        try:
            srch = RandomizedSearchCV(
                GradientBoostingClassifier(random_state=42),
                GBM_GRID, n_iter=20,
                cv=inner_cv, scoring='roc_auc',
                random_state=42, n_jobs=1)
            srch.fit(X_tr_sc, y_tr)
            best_gbm = srch.best_estimator_
        except Exception:
            best_gbm = GradientBoostingClassifier(
                learning_rate=0.05, max_depth=3,
                n_estimators=100, random_state=42)
        best_gbm.fit(X_tr_f, y_tr_f, sample_weight=sw)
        all_preds['GBM'][test_idx] = best_gbm.predict(X_te_sc)
        all_probs['GBM'][test_idx] = best_gbm.predict_proba(X_te_sc)[:, 1]

        # ── AdaBoost ──────────────────────────────────────────────────
        try:
            srch = RandomizedSearchCV(
                AdaBoostClassifier(random_state=42),
                ADA_GRID, n_iter=10,
                cv=inner_cv, scoring='roc_auc',
                random_state=42, n_jobs=1)
            srch.fit(X_tr_sc, y_tr)
            best_ada = srch.best_estimator_
        except Exception:
            best_ada = AdaBoostClassifier(
                learning_rate=0.5, n_estimators=100, random_state=42)
        best_ada.fit(X_tr_f, y_tr_f, sample_weight=sw)
        all_preds['AdaBoost'][test_idx] = best_ada.predict(X_te_sc)
        all_probs['AdaBoost'][test_idx] = best_ada.predict_proba(X_te_sc)[:, 1]

    # ── Print results ─────────────────────────────────────────────────
    print(f"\n  {analysis_name} results:")
    print(f"  {'Model':<12} {'TP':>3} {'TN':>3} {'FP':>3} {'FN':>3}  "
          f"{'Sens':>6} {'Spec':>6} {'Acc':>6} {'F1':>6} "
          f"{'PR-AUC':>8} {'Brier':>7}")
    print(f"  {'-'*70}")
    metrics_all = {}
    for m in model_names:
        met = compute_metrics(y, all_preds[m], all_probs[m], n_pos, n_neg)
        metrics_all[m] = {'metrics': met,
                          'preds': all_preds[m],
                          'probs': all_probs[m]}
        print(f"  {m:<12} {met['TP']:>3} {met['TN']:>3} "
              f"{met['FP']:>3} {met['FN']:>3}  "
              f"{met['Sens']:>6.3f} {met['Spec']:>6.3f} "
              f"{met['Acc']:>6.3f} {met['F1']:>6.3f} "
              f"{met['PR']:>8.3f} {met['Brier']:>7.3f}")

    # ── EBM hyperparameter frequency (primary analysis only) ──────────
    if analysis_name == "Primary":
        freq = Counter(ebm_sels)
        print(f"\n  EBM hyperparameter selection frequency (39 outer folds):")
        print(f"  {'Cfg':>5} {'LR':>7} {'Bins':>5} {'Leaf':>5} "
              f"{'Bags':>5} {'Rounds':>7} {'Inter':>6}  {'n':>3} {'%':>6}")
        print(f"  {'-'*56}")
        for ci in sorted(freq.keys()):
            p = EBM_CONFIGS[ci]
            n_sel = freq[ci]
            print(f"  {ci+1:>5}  {p['learning_rate']:>6.3f}  "
                  f"{p['max_bins']:>4}  {p['min_samples_leaf']:>4}  "
                  f"{p['outer_bags']:>4}    {p['max_rounds']:>5}  "
                  f"{p['interactions']:>5}  {n_sel:>4} {100*n_sel/39:>5.1f}%")
        modal = freq.most_common(1)[0]
        print(f"\n  Modal config: Config {modal[0]+1}  "
              f"({modal[1]}/39 folds, {100*modal[1]/39:.1f}%)")
        print(f"  Modal params: {EBM_CONFIGS[modal[0]]}")

    return metrics_all, ebm_sels, ebm_cfg_aucs


# =============================================================================
# 9. RUN BOTH ANALYSES
# =============================================================================
results_primary, ebm_sels_primary, ebm_fold_aucs = run_nested_loocv(
    X_base, y, use_smote=True,  analysis_name="Primary")

results_sensitivity, _, _ = run_nested_loocv(
    X_base, y, use_smote=False, analysis_name="Sensitivity")


# =============================================================================
# 10. BOOTSTRAP CONFIDENCE INTERVALS (2000 iterations)
# =============================================================================
print("\nComputing 95% bootstrap confidence intervals...")

def add_bootstrap_cis(results, y, n_pos, n_neg):
    for m, d in results.items():
        preds = d['preds']
        probs = d['probs']
        d['ci'] = {
            'Sens':  bootstrap_ci(y, preds,
                        lambda a, b: ((b==1)&(a==1)).sum() / n_pos),
            'Spec':  bootstrap_ci(y, preds,
                        lambda a, b: ((b==0)&(a==0)).sum() / n_neg),
            'Acc':   bootstrap_ci(y, preds,
                        lambda a, b: (a == b).mean()),
            'F1':    bootstrap_ci(y, preds,
                        lambda a, b: (
                            2*((b==1)&(a==1)).sum() /
                            (2*((b==1)&(a==1)).sum() +
                               ((b==1)&(a==0)).sum() +
                               ((b==0)&(a==1)).sum())
                        ) if (2*((b==1)&(a==1)).sum() +
                              ((b==1)&(a==0)).sum() +
                              ((b==0)&(a==1)).sum()) > 0 else 0),
            'PR':    bootstrap_ci(y, probs, average_precision_score),
            'Brier': bootstrap_ci(y, probs, brier_score_loss),
        }

add_bootstrap_cis(results_primary,     y, n_pos, n_neg)
add_bootstrap_cis(results_sensitivity, y, n_pos, n_neg)
print("Done.")


# =============================================================================
# 11. SUPPLEMENTARY TABLE S2 
# =============================================================================
rows = []
for m in ['EBM', 'SVM', 'LR', 'GBM', 'AdaBoost']:
    for aname, res in [
        ('Primary (BorderlineSMOTE)',               results_primary),
        ('Sensitivity (No SMOTE, cost-sensitive weighting)', results_sensitivity),
    ]:
        met = res[m]['metrics']
        ci  = res[m]['ci']
        rows.append({
            'Model':       m,
            'Analysis':    aname,
            'TP':          met['TP'],
            'TN':          met['TN'],
            'FP':          met['FP'],
            'FN':          met['FN'],
            'Sensitivity': f"{met['Sens']:.3f} ({ci['Sens'][0]:.3f}–{ci['Sens'][1]:.3f})",
            'Specificity': f"{met['Spec']:.3f} ({ci['Spec'][0]:.3f}–{ci['Spec'][1]:.3f})",
            'Accuracy':    f"{met['Acc']:.3f}  ({ci['Acc'][0]:.3f}–{ci['Acc'][1]:.3f})",
            'F1-Score':    f"{met['F1']:.3f}  ({ci['F1'][0]:.3f}–{ci['F1'][1]:.3f})",
            'PR-AUC':      f"{met['PR']:.3f}  ({ci['PR'][0]:.3f}–{ci['PR'][1]:.3f})",
            'Brier Score': f"{met['Brier']:.3f} ({ci['Brier'][0]:.3f}–{ci['Brier'][1]:.3f})",
        })

pd.DataFrame(rows).to_csv(
    'Supplementary_Table_S2_Primary_vs_Sensitivity.csv', index=False)
print("Supplementary Table S2 exported.")


# =============================================================================
# 12. SUPPLEMENTARY TABLE S1 
# =============================================================================
freq_counter = Counter(ebm_sels_primary)
freq_rows = []
for cfg_idx, params in enumerate(EBM_CONFIGS):
    n_sel = freq_counter.get(cfg_idx, 0)
    vals  = [ebm_fold_aucs[f][cfg_idx]
             for f in range(39)
             if not np.isnan(ebm_fold_aucs[f][cfg_idx])]
    freq_rows.append({
        'Config_ID':           f"Config {cfg_idx+1}",
        'learning_rate':        params['learning_rate'],
        'max_bins':             params['max_bins'],
        'min_samples_leaf':     params['min_samples_leaf'],
        'outer_bags':           params['outer_bags'],
        'max_rounds':           params['max_rounds'],
        'interactions':         params['interactions'],
        'Times_Selected_n39':   n_sel,
        'Selection_Pct':        round(100 * n_sel / 39, 1),
        'Mean_InnerCV_AUC':     round(np.mean(vals), 4) if vals else 'N/A',
        'SD_InnerCV_AUC':       round(np.std(vals),  4) if vals else 'N/A',
    })

pd.DataFrame(freq_rows).to_csv(
    'Supplementary_Table_S1_EBM_Hyperparameter_Frequency.csv', index=False)
print("Supplementary Table S1 exported.")


# =============================================================================
# 13. SAVE ALL RESULTS
# =============================================================================
with open('results_all.pkl', 'wb') as f:
    pickle.dump({
        'primary':        results_primary,
        'sensitivity':    results_sensitivity,
        'y':              y,
        'feature_names':  feature_names,
        'X_base':         X_base,
        'ebm_configs':    EBM_CONFIGS,
        'ebm_selections': ebm_sels_primary,
        'ebm_fold_aucs':  ebm_fold_aucs,
    }, f)

print("\n" + "="*60)
print("  Analysis complete. Output files:")
print("    results_all.pkl")
print("    Supplementary_Table_S1_EBM_Hyperparameter_Frequency.csv")
print("    Supplementary_Table_S2_Primary_vs_Sensitivity.csv")
print("    Supplementary_Table_S3_Analytic_Dataset.csv")
print("="*60)

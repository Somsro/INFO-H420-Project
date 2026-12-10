"""
Question 8: Free Exploration — Responsible Data Science Analysis
===============================================================
Standalone exploration script investigating three Responsible AI angles:

1. Intersectional Fairness Beyond (sex, age_bin):
   - Evaluates True Positive Rate (Equal Opportunity), Selection Rate, and False Positive Rate
     on unmonitored protected attributes (`race`) and intersectional subgroups
     `(sex, race, age_bin)` for both the baseline classifier and the fair classifier (which was
     only constrained on `["sex", "age_bin"]`).
2. Preprocessing & Thresholding Bias (`AGE_THRESHOLD = 37` and `"Unknown"` imputation):
   - Audits demographic skews in missing values (`workclass`, `occupation`, `native-country` = "Unknown").
   - Sweeps `age_threshold` across [25..60] to measure the trade-off between F1 score and Equal
     Opportunity gap across `(sex, age_bin)` and `age_bin`.
3. Privacy-Fairness-Explainability Interaction Across Epsilon Budgets:
   - Evaluates how varying Local Differential Privacy budgets (`eps` in [0.5, 1.0, 2.0, 5.0])
     affect test accuracy/F1, true-group fairness (audited on real sensitive attributes),
     prediction confidence, and exact TreeSHAP feature reliance on proxy features
     (`marital-status`, `relationship`) vs. sensitive attributes (`sex`, `age_bin`).

Usage:
    Run from the project root directory (where `data/adult.csv` and `src/` reside):
    python exploration_q8.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from fairlearn.metrics import MetricFrame, true_positive_rate, false_positive_rate, selection_rate

from src.pipeline_elements.pipeline import (
    AGE_THRESHOLD,
    CUTTING_SEED,
    MISSING_COLUMNS,
    load_data,
    binarize_age,
    split_data_60_20_20,
    train_model,
    predict,
    evaluate,
)
from src.pipeline_elements.fairness import (
    SENSITIVE,
    fair_train_transform,
    fair_predict,
)
from src.pipeline_elements.privacy import create_private_dataset
from src.pipeline_elements.explainablity import (
    CONFIDENCE_THRESHOLD,
    FEATURE_COLS,
    identify_wrong_confident_predictions,
    investigate_noisy_sensitive_attributes,
    _encoded_feature_names,
    _group_shap_to_original_features,
    _to_dense,
)

DATA_PATH = "data/adult.csv"


# ==============================================================================
# 1. INTERSECTIONAL FAIRNESS BEYOND (sex, age_bin)
# ==============================================================================
def explore_intersectional_fairness(X_test, y_test, baseline_clf, fair_clf, Xt_test):
    print("\n" + "=" * 80)
    print("1. INTERSECTIONAL FAIRNESS BEYOND (sex, age_bin)")
    print("=" * 80)

    y_pred_base = predict(baseline_clf, X_test)
    y_pred_fair = fair_predict(fair_clf, Xt_test)

    metrics = {
        "TPR (Equal Opp.)": true_positive_rate,
        "FPR": false_positive_rate,
        "Selection Rate": selection_rate,
    }

    # 1a. Check monitored sensitive features: ["sex", "age_bin"]
    print("\n--- 1A. Monitored Groups: ['sex', 'age_bin'] ---")
    mf_base_mon = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred_base, sensitive_features=X_test[SENSITIVE])
    mf_fair_mon = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred_fair, sensitive_features=X_test[SENSITIVE])
    print("Baseline TPR gap (sex, age_bin):", round(mf_base_mon.difference(method="between_groups")["TPR (Equal Opp.)"], 4))
    print("Fair Clf TPR gap (sex, age_bin):", round(mf_fair_mon.difference(method="between_groups")["TPR (Equal Opp.)"], 4))

    # 1b. Check unmonitored protected attribute: `race`
    print("\n--- 1B. Unmonitored Attribute: 'race' ---")
    mf_base_race = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred_base, sensitive_features=X_test["race"])
    mf_fair_race = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred_fair, sensitive_features=X_test["race"])
    print("\nBaseline by Race:\n", mf_base_race.by_group.round(4))
    print("Baseline TPR gap (race):", round(mf_base_race.difference(method="between_groups")["TPR (Equal Opp.)"], 4))
    print("\nFair Classifier (trained only on sex/age_bin) by Race:\n", mf_fair_race.by_group.round(4))
    print("Fair Clf TPR gap (race):", round(mf_fair_race.difference(method="between_groups")["TPR (Equal Opp.)"], 4))

    # 1c. Check intersectional subgroups: (sex, race, age_bin) for groups with sufficient support
    intersectional_cols = ["sex", "race", "age_bin"]
    group_counts = X_test.groupby(intersectional_cols).size()
    valid_groups = group_counts[group_counts >= 30].index
    mask = X_test.set_index(intersectional_cols).index.isin(valid_groups)

    X_sub = X_test.loc[mask]
    y_sub = y_test.loc[mask]
    y_base_sub = y_pred_base[mask]
    y_fair_sub = y_pred_fair[mask]

    mf_base_inter = MetricFrame(metrics=metrics, y_true=y_sub, y_pred=y_base_sub, sensitive_features=X_sub[intersectional_cols])
    mf_fair_inter = MetricFrame(metrics=metrics, y_true=y_sub, y_pred=y_fair_sub, sensitive_features=X_sub[intersectional_cols])

    print("\n--- 1C. Intersectional Groups (sex, race, age_bin) [n >= 30] ---")
    comp_df = pd.DataFrame({
        "n_test": X_sub.groupby(intersectional_cols).size(),
        "Base_TPR": mf_base_inter.by_group["TPR (Equal Opp.)"],
        "Fair_TPR": mf_fair_inter.by_group["TPR (Equal Opp.)"],
        "Base_SelRate": mf_base_inter.by_group["Selection Rate"],
        "Fair_SelRate": mf_fair_inter.by_group["Selection Rate"],
    }).round(4)
    print(comp_df.to_string())
    print(
        f"Intersectional TPR Gap — Baseline: {mf_base_inter.difference(method='between_groups')['TPR (Equal Opp.)']:.4f} | "
        f"Fair Clf: {mf_fair_inter.difference(method='between_groups')['TPR (Equal Opp.)']:.4f}"
    )

    return comp_df


# ==============================================================================
# 2. PREPROCESSING & THRESHOLDING BIAS (AGE_THRESHOLD & "Unknown" IMPUTATION)
# ==============================================================================
def _tpr_gap(y_true, y_pred, sensitive_features):
    """
    Compute Equal Opportunity (TPR) difference between groups directly,
    avoiding fairlearn MetricFrame's Python 3.14 closure bug.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if isinstance(sensitive_features, pd.DataFrame):
        sf_df = sensitive_features.reset_index(drop=True)
        group_keys = list(zip(*(sf_df[col].to_numpy() for col in sf_df.columns)))
    else:
        group_keys = np.asarray(sensitive_features).tolist()

    tprs = []
    for grp in set(group_keys):
        mask = np.array([k == grp for k in group_keys])
        # Only include groups that have at least one true positive (y_t == 1)
        if np.any(y_t[mask] == 1):
            tprs.append(float(true_positive_rate(y_t[mask], y_p[mask])))

    return float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0


def explore_preprocessing_bias(file_path=DATA_PATH):
    print("\n" + "=" * 80)
    print("2. PREPROCESSING & THRESHOLDING BIAS ('Unknown' IMPUTATION & AGE_THRESHOLD)")
    print("=" * 80)

    df = load_data(file_path, age_threshold=AGE_THRESHOLD)

    # 2a. Audit missing values imputed as "Unknown" across demographic groups
    print("\n--- 2A. Demographic Skew of Missing Values ('Unknown') ---")
    for col in MISSING_COLUMNS:
        df[f"{col}_is_unknown"] = (df[col] == "Unknown").astype(int)
    df["any_unknown"] = df[[f"{c}_is_unknown" for c in MISSING_COLUMNS]].max(axis=1)

    for group_col in ["sex", "race", "age_bin"]:
        summary = df.groupby(group_col).agg(
            count=("income", "size"),
            pct_any_unknown=("any_unknown", lambda s: round(100 * s.mean(), 2)),
            pct_workclass_unk=("workclass_is_unknown", lambda s: round(100 * s.mean(), 2)),
            pct_occupation_unk=("occupation_is_unknown", lambda s: round(100 * s.mean(), 2)),
            pct_country_unk=("native-country_is_unknown", lambda s: round(100 * s.mean(), 2)),
            positive_income_rate=("income", lambda s: round(100 * s.mean(), 2)),
        )
        print(f"\nMissingness & Income Rate by {group_col}:\n", summary.to_string())

    # Compare model accuracy & F1 on rows with "Unknown" vs complete rows
    clean_df = load_data(file_path, age_threshold=AGE_THRESHOLD)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data_60_20_20(clean_df)
    clf = train_model(X_tr, y_tr)
    y_pr = predict(clf, X_te)

    has_unk_test = (X_te[MISSING_COLUMNS] == "Unknown").any(axis=1)
    acc_complete, f1_complete = evaluate(y_te[~has_unk_test], y_pr[~has_unk_test])
    acc_unknown, f1_unknown = evaluate(y_te[has_unk_test], y_pr[has_unk_test])
    print(f"\nTest Performance — Complete rows (n={(~has_unk_test).sum()}): Acc={acc_complete:.4f}, F1={f1_complete:.4f}")
    print(f"Test Performance — Rows with 'Unknown' (n={has_unk_test.sum()}): Acc={acc_unknown:.4f}, F1={f1_unknown:.4f}")

    # 2b. Sweep age_threshold to inspect F1 vs. Fairness (TPR Gap) trade-off
    print("\n--- 2B. Age Binarization Threshold Sweep (F1 vs. Equal Opportunity Gap) ---")
    thresholds = [25, 30, 35, 37, 40, 45, 50, 55, 60]
    sweep_rows = []

    for th in thresholds:
        df_th = binarize_age(clean_df, age_threshold=th)
        X_tr_t, X_va_t, X_te_t, y_tr_t, y_va_t, y_te_t = split_data_60_20_20(df_th)
        clf_t = train_model(X_tr_t, y_tr_t)
        y_pr_t = predict(clf_t, X_te_t)
        acc_t, f1_t = evaluate(y_te_t, y_pr_t)

        tpr_gap_sens = _tpr_gap(y_te_t, y_pr_t, X_te_t[SENSITIVE])
        tpr_gap_age = _tpr_gap(y_te_t, y_pr_t, X_te_t["age_bin"])
        sweep_rows.append({
            "age_threshold": th,
            "test_acc": round(acc_t, 4),
            "test_f1": round(f1_t, 4),
            "tpr_gap_sex_age": round(tpr_gap_sens, 4),
            "tpr_gap_age_only": round(tpr_gap_age, 4),
        })

    sweep_df = pd.DataFrame(sweep_rows)
    print(sweep_df.to_string(index=False))
    return sweep_df


# ==============================================================================
# 3. PRIVACY-FAIRNESS-EXPLAINABILITY INTERACTION ACROSS EPSILON BUDGETS
# ==============================================================================
def explore_privacy_fairness_explainability(df, X_test_real, y_test_real, eps_values=(0.5, 1.0, 2.0, 5.0)):
    print("\n" + "=" * 80)
    print("3. PRIVACY-FAIRNESS-EXPLAINABILITY INTERACTION ACROSS EPSILON")
    print("=" * 80)

    results = []
    proxy_cols = ["marital-status", "relationship"]

    for eps in eps_values:
        rng = np.random.default_rng(CUTTING_SEED)
        priv_df = create_private_dataset(df, eps=eps, rng=rng)
        X_tr_p, X_va_p, X_te_p, y_tr_p, y_va_p, y_te_p = split_data_60_20_20(priv_df)

        # Train private classifier and evaluate on REAL test set (auditor perspective)
        priv_clf = train_model(X_tr_p, y_tr_p)
        y_pr_on_real = predict(priv_clf, X_test_real)
        acc_real, f1_real = evaluate(y_test_real, y_pr_on_real)

        # Train private+fair classifier and evaluate fairness using REAL sensitive values
        Xt_te_p, priv_fair_clf = fair_train_transform(X_tr_p, y_tr_p, X_te_p)
        y_pr_pf = fair_predict(priv_fair_clf, Xt_te_p)
        acc_pf, f1_pf = evaluate(y_test_real, y_pr_pf)

        priv_tpr_gap = _tpr_gap(y_test_real, y_pr_on_real, X_test_real[SENSITIVE])
        pf_tpr_gap = _tpr_gap(y_test_real, y_pr_pf, X_test_real[SENSITIVE])

        # Wrong & highly confident predictions on private test set + whether real Age/Sex fixes them
        wrong_conf = identify_wrong_confident_predictions(
            priv_clf, X_te_p, y_te_p, confidence_threshold=CONFIDENCE_THRESHOLD, top_k=None, to_print=False
        )
        noise_rep = investigate_noisy_sensitive_attributes(
            priv_clf, X_te_p, X_test_real, y_te_p, confidence_threshold=CONFIDENCE_THRESHOLD, top_k=25, to_print=False
        )
        pct_fixed = round(100 * noise_rep["becomes_correct_with_real_sensitive"].mean(), 2) if len(noise_rep) > 0 else 0.0

        # Exact TreeSHAP attribution on encoded features, grouped back to original features
        sample_instances = (wrong_conf if len(wrong_conf) > 0 else X_te_p).head(25)[FEATURE_COLS]
        prep = priv_clf.named_steps["prep"]
        model = priv_clf.named_steps["model"]
        X_enc = _to_dense(prep.transform(sample_instances))
        encoded_names = _encoded_feature_names(priv_clf)

        tree_exp = shap.TreeExplainer(model)
        sv = tree_exp.shap_values(X_enc)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]

        grouped_rows = [_group_shap_to_original_features(row, encoded_names) for row in sv]
        mean_abs_shap = pd.DataFrame(np.abs(grouped_rows), columns=FEATURE_COLS).mean()
        proxy_shap = float(mean_abs_shap[proxy_cols].sum())
        sens_shap = float(mean_abs_shap[SENSITIVE].sum())

        results.append({
            "eps": eps,
            "priv_acc_real": round(acc_real, 4),
            "priv_f1_real": round(f1_real, 4),
            "priv_tpr_gap_real": round(priv_tpr_gap, 4),
            "priv_fair_acc": round(acc_pf, 4),
            "priv_fair_f1": round(f1_pf, 4),
            "priv_fair_tpr_gap_real": round(pf_tpr_gap, 4),
            "n_wrong_conf_0.9": len(wrong_conf),
            "pct_top25_fixed_by_real_sens": pct_fixed,
            "mean_abs_shap_proxies": round(proxy_shap, 4),
            "mean_abs_shap_sens": round(sens_shap, 4),
        })

    res_df = pd.DataFrame(results)
    print("\nSummary Across Privacy Budgets (eps):\n")
    print(res_df.to_string(index=False))
    return res_df


# ==============================================================================
# VISUALIZATION HELPER FOR FINAL REPORT
# ==============================================================================
def save_exploration_plots(sweep_df, pfe_df, output_path="data/q8_exploration_summary.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: Age threshold vs F1 and TPR gap
    ax1 = axes[0]
    ax1.plot(sweep_df["age_threshold"], sweep_df["test_f1"], marker="o", label="Test F1 Score", color="#1f77b4")
    ax1.plot(sweep_df["age_threshold"], sweep_df["tpr_gap_sex_age"], marker="s", label="TPR Gap (sex, age_bin)", color="#d62728")
    ax1.axvline(AGE_THRESHOLD, color="gray", linestyle="--", label=f"Chosen Threshold ({AGE_THRESHOLD})")
    ax1.set_title("Age Threshold: Utility (F1) vs. Fairness Gap")
    ax1.set_xlabel("Age Binarization Threshold")
    ax1.set_ylabel("Score / Gap")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Epsilon vs Utility & True-Group Fairness
    ax2 = axes[1]
    ax2.plot(pfe_df["eps"], pfe_df["priv_f1_real"], marker="o", label="Private Clf F1 (Real Test)", color="#2ca02c")
    ax2.plot(pfe_df["eps"], pfe_df["priv_fair_tpr_gap_real"], marker="s", label="Private+Fair TPR Gap (Real Sens.)", color="#ff7f0e")
    ax2.plot(pfe_df["eps"], pfe_df["priv_tpr_gap_real"], marker="^", linestyle="--", label="Private Clf TPR Gap (Real Sens.)", color="#9467bd")
    ax2.set_title("LDP Privacy Budget (eps): Utility vs. True Fairness")
    ax2.set_xlabel("Privacy Budget (epsilon)")
    ax2.set_ylabel("Score / Gap")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved summary plots to {output_path}")


if __name__ == "__main__":
    print("Loading dataset and building baseline / fair models...")
    df = load_data(DATA_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_60_20_20(df)

    baseline_clf = train_model(X_train, y_train)
    Xt_test, fair_clf = fair_train_transform(X_train, y_train, X_test)

    # Run all three investigations
    intersectional_df = explore_intersectional_fairness(
        X_test, y_test, baseline_clf, fair_clf, Xt_test
    )
    sweep_df = explore_preprocessing_bias(DATA_PATH)
    pfe_df = explore_privacy_fairness_explainability(df, X_test, y_test)

    # Generate summary figure for the final report
    save_exploration_plots(sweep_df, pfe_df)
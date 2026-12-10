"""
Explainability utilities for the private classifier (Question 6).

Identify wrong but highly confident predictions, explain them (SHAP / LIME / DiCE),
and check whether noisy Age/Sex values are responsible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
import dice_ml
from scipy import sparse

from src.pipeline_elements.pipeline import NUM, CAT, BIN, CUTTING_SEED

CONFIDENCE_THRESHOLD = 0.9
SENSITIVE_FEATURES = ["sex", "age_bin"]
FEATURE_COLS = NUM + CAT + BIN
CLASS_NAMES = ["<=50K", ">50K"]
# age_bin is binary 0/1; treat as categorical under LIME so perturbations stay on {0, 1}.
LIME_CATEGORICAL = CAT + BIN
NON_SENSITIVE_FEATURES = [c for c in FEATURE_COLS if c not in SENSITIVE_FEATURES]


def _prediction_confidence(proba, y_pred):
    """Confidence = probability assigned to the predicted class."""
    y_pred = np.asarray(y_pred).astype(int)
    return proba[np.arange(len(y_pred)), y_pred]


def _feature_frame(X):
    """Keep model input columns only."""
    return X[FEATURE_COLS].copy()


def _pct(n, d):
    """Safe percentage helper."""
    return float(n) / float(d) * 100.0 if d else 0.0


def validate_original_private_alignment(
    X_private,
    X_real,
    y_private=None,
    y_real=None,
    sensitive_features=None,
):
    """
    Verify that private and original splits refer to the same individuals.

    Checks unique indices, identical index sets, matching labels (if provided),
    identical non-sensitive features, and that only sensitive features may differ.
    Alignment is index-based (not positional).
    """
    if sensitive_features is None:
        sensitive_features = SENSITIVE_FEATURES

    if not X_private.index.is_unique:
        raise ValueError("Private dataset index is not unique.")
    if not X_real.index.is_unique:
        raise ValueError("Original dataset index is not unique.")

    private_idx = pd.Index(X_private.index)
    real_idx = pd.Index(X_real.index)
    if not private_idx.equals(real_idx):
        only_private = private_idx.difference(real_idx)
        only_real = real_idx.difference(private_idx)
        raise ValueError(
            "Private and original datasets do not share the same observation indices. "
            f"only_private={len(only_private)}, only_real={len(only_real)}."
        )

    if y_private is not None and y_real is not None:
        y_p = pd.Series(y_private, index=X_private.index)
        y_r = pd.Series(y_real, index=X_real.index).loc[X_private.index]
        if not np.array_equal(y_p.to_numpy(), y_r.to_numpy()):
            n_mismatch = int((y_p.to_numpy() != y_r.to_numpy()).sum())
            raise ValueError(
                f"Ground-truth labels differ between private and original data "
                f"for {n_mismatch} aligned indices."
            )

    missing_private = [c for c in FEATURE_COLS if c not in X_private.columns]
    missing_real = [c for c in FEATURE_COLS if c not in X_real.columns]
    if missing_private or missing_real:
        raise ValueError(
            f"Missing model features. private={missing_private}, real={missing_real}."
        )

    # Compare non-sensitive features on the shared index order of X_private.
    X_real_aligned = X_real.loc[X_private.index, FEATURE_COLS]
    X_private_feat = X_private[FEATURE_COLS]
    for col in NON_SENSITIVE_FEATURES:
        left = X_private_feat[col]
        right = X_real_aligned[col]
        if left.dtype == object or right.dtype == object or pd.api.types.is_string_dtype(left):
            if not (left.astype(str).to_numpy() == right.astype(str).to_numpy()).all():
                n_bad = int((left.astype(str).to_numpy() != right.astype(str).to_numpy()).sum())
                raise ValueError(
                    f"Non-sensitive feature {col!r} differs for {n_bad} observations; "
                    "private/original correspondence is broken."
                )
        else:
            if not np.array_equal(left.to_numpy(), right.to_numpy()):
                n_bad = int((left.to_numpy() != right.to_numpy()).sum())
                raise ValueError(
                    f"Non-sensitive feature {col!r} differs for {n_bad} observations; "
                    "private/original correspondence is broken."
                )

    # Sensitive features are allowed to differ; nothing else from FEATURE_COLS may.
    unexpected = [c for c in FEATURE_COLS if c not in NON_SENSITIVE_FEATURES + list(sensitive_features)]
    if unexpected:
        raise ValueError(f"Unexpected feature columns outside sensitive/non-sensitive split: {unexpected}")

    return True


def identify_wrong_confident_predictions(
    classifier,
    X: pd.DataFrame,
    y: np.ndarray,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    top_k: int = None,
    n_explain: int = None,
    to_print: bool = False,
) -> pd.DataFrame:
    """
    Identify instances where the classifier is wrong but highly confident.

    Confidence is the probability assigned to the predicted class
    (proba[i, y_pred[i]]), consistent with classifier.classes_ order.

    When top_k is set, the returned frame is truncated to the top-k most
    confident mistakes, but the printed summary always reports totals before
    truncation. n_explain controls only the reported / previewed count of
    instances reserved for expensive SHAP/LIME/DiCE explanations.
    """
    y = pd.Series(y, index=X.index)
    X_feat = _feature_frame(X)
    proba = classifier.predict_proba(X_feat)
    y_pred = classifier.predict(X_feat).astype(int)
    confidence = _prediction_confidence(proba, y_pred)

    wrong = y_pred != y.to_numpy()
    confident = confidence >= confidence_threshold
    mask = wrong & confident

    summary = X_feat.loc[mask].copy()
    summary["true_label"] = y.loc[mask].to_numpy()
    summary["pred_label"] = y_pred[mask]
    summary["confidence"] = confidence[mask]
    summary["proba_<=50K"] = proba[mask, 0]
    summary["proba_>50K"] = proba[mask, 1]
    summary = summary.sort_values("confidence", ascending=False)

    n_test = len(X_feat)
    n_wrong = int(wrong.sum())
    n_confident_wrong = len(summary)
    n_fp = int(((summary["true_label"] == 0) & (summary["pred_label"] == 1)).sum())
    n_fn = int(((summary["true_label"] == 1) & (summary["pred_label"] == 0)).sum())
    if n_explain is not None:
        n_selected = min(int(n_explain), n_confident_wrong)
    elif top_k is not None:
        n_selected = min(int(top_k), n_confident_wrong)
    else:
        n_selected = n_confident_wrong

    # Attach audit stats for callers (dropped before CSV export of row-level data).
    summary.attrs["identification_stats"] = {
        "n_test": n_test,
        "n_wrong": n_wrong,
        "n_confident_wrong": n_confident_wrong,
        "n_confident_false_positives": n_fp,
        "n_confident_false_negatives": n_fn,
        "n_selected_for_explanation": n_selected,
        "confidence_threshold": float(confidence_threshold),
    }

    if to_print:
        print(f"Test observations: {n_test}")
        print(f"Incorrect predictions: {n_wrong}")
        print(
            f"Highly confident incorrect predictions "
            f"(threshold={confidence_threshold}): {n_confident_wrong}"
        )
        print(f"  Highly confident false positives  (true<=50K, pred>50K): {n_fp}")
        print(f"  Highly confident false negatives  (true>50K, pred<=50K): {n_fn}")
        print(f"Instances selected for detailed explanation: {n_selected}")
        if n_confident_wrong > 0 and n_selected > 0:
            preview = summary.head(n_selected)
            print(preview[["true_label", "pred_label", "confidence", "sex", "age_bin"]].to_string())

    if top_k is not None:
        summary = summary.head(top_k)

    return summary


def _encoded_feature_names(classifier):
    """Human-readable encoded column names (without ColumnTransformer prefix)."""
    return [name.split("__", 1)[1] for name in classifier.named_steps["prep"].get_feature_names_out()]


def _build_encoded_to_original_map(prep):
    """
    Map each encoded column to exactly one original FEATURE_COLS entry.

    Prefer fitted ColumnTransformer / OneHotEncoder metadata over string prefixes.
    """
    mapping = []
    for name, transformer, columns in prep.transformers_:
        if transformer == "drop" or columns is None or columns == "drop":
            continue
        cols = list(columns)
        if transformer == "passthrough" or name == "bin":
            mapping.extend(cols)
            continue
        if name == "num":
            mapping.extend(cols)
            continue
        if name == "cat":
            ohe = transformer
            if not hasattr(ohe, "categories_"):
                raise ValueError("Categorical transformer is not a fitted OneHotEncoder.")
            if len(ohe.categories_) != len(cols):
                raise ValueError(
                    f"OneHotEncoder categories_ length ({len(ohe.categories_)}) "
                    f"does not match categorical columns ({len(cols)})."
                )
            for feat, cats in zip(cols, ohe.categories_):
                mapping.extend([feat] * len(cats))
            continue
        raise ValueError(f"Unrecognized preprocessor branch {name!r}; cannot map encoded features.")

    expected = len(prep.get_feature_names_out())
    if len(mapping) != expected:
        raise ValueError(
            f"Encoded→original map length {len(mapping)} != n_encoded features {expected}."
        )

    unknown = sorted(set(mapping) - set(FEATURE_COLS))
    if unknown:
        raise ValueError(f"Mapped features not in FEATURE_COLS: {unknown}")

    # Every FEATURE_COLS entry that appears in the preprocessor should be present.
    missing_originals = [f for f in FEATURE_COLS if f not in mapping]
    if missing_originals:
        raise ValueError(f"Original features missing from encoded map: {missing_originals}")

    return mapping


def _group_shap_to_original_features(shap_values_row, encoded_to_original):
    """
    Sum encoded SHAP contributions back to original feature names.

    Every encoded column must map to exactly one original feature; unmapped
    columns raise rather than silently becoming zero.
    """
    shap_values_row = np.asarray(shap_values_row, dtype=float).reshape(-1)
    if len(shap_values_row) != len(encoded_to_original):
        raise ValueError(
            f"SHAP length {len(shap_values_row)} != mapping length {len(encoded_to_original)}."
        )

    grouped = np.zeros(len(FEATURE_COLS), dtype=float)
    feat_index = {f: i for i, f in enumerate(FEATURE_COLS)}
    for value, original in zip(shap_values_row, encoded_to_original):
        if original not in feat_index:
            raise ValueError(f"Unrecognized original feature in SHAP map: {original!r}")
        grouped[feat_index[original]] += value
    return grouped


def _to_dense(matrix):
    """Convert sparse matrices to dense ndarray (for SHAP maskers / plotting inputs)."""
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _predict_positive_proba_sparse(model, data):
    """
    Predict P(>50K) on encoded features using CSR matrices.

    XGBoost was fit on sparse ColumnTransformer output. Calling predict_proba on
    dense arrays yields different probabilities than the Pipeline; SHAP must use
    the sparse path to preserve local accuracy w.r.t. the trained classifier.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return model.predict_proba(sparse.csr_matrix(data))[:, 1]


def _build_shap_explainer(classifier, X_background, max_background=50):
    """
    Build a SHAP explainer on the numerically encoded feature space.

    Explains P(income > 50K) in probability space. Background is the (sampled)
    private training set. The model callable always uses sparse CSR inputs so
    predictions match the Pipeline.
    """
    prep = classifier.named_steps["prep"]
    model = classifier.named_steps["model"]
    background = _feature_frame(X_background)
    if len(background) > max_background:
        background = background.sample(max_background, random_state=CUTTING_SEED)
    X_bg = _to_dense(prep.transform(background))

    def predict_positive_proba(data):
        return _predict_positive_proba_sparse(model, data)

    # PermutationExplainer (selected by shap.Explainer for this callable) is
    # interventional w.r.t. the background. Independent one-hot perturbations can
    # create unrealistic categorical combinations; summing one-hot SHAP values is
    # not identical to Shapley values computed over the original categorical.
    return shap.Explainer(predict_positive_proba, X_bg), prep


def _validate_shap_local_accuracy(
    classifier,
    prep,
    model,
    raw,
    X_enc,
    encoded_shap,
    grouped_shap,
    base_value,
    idx,
    atol=1e-5,
):
    """Enforce SHAP local accuracy and grouping conservation in probability space."""
    pipeline_proba = float(classifier.predict_proba(raw)[0, 1])
    model_proba = float(_predict_positive_proba_sparse(model, X_enc)[0])
    if not np.isclose(pipeline_proba, model_proba, atol=atol, rtol=0):
        raise ValueError(
            f"Instance {idx}: Pipeline P(>50K)={pipeline_proba:.8f} does not match "
            f"sparse-encoded model P(>50K)={model_proba:.8f} "
            f"(discrepancy={pipeline_proba - model_proba:.8e})."
        )

    encoded_recon = float(base_value + np.sum(encoded_shap))
    if not np.isclose(model_proba, encoded_recon, atol=atol, rtol=0):
        raise ValueError(
            f"Instance {idx}: encoded SHAP reconstruction failed. "
            f"actual={model_proba:.8f}, reconstructed={encoded_recon:.8f}, "
            f"discrepancy={model_proba - encoded_recon:.8e}."
        )

    if not np.isclose(np.sum(encoded_shap), np.sum(grouped_shap), atol=atol, rtol=0):
        raise ValueError(
            f"Instance {idx}: sum(encoded SHAP)={np.sum(encoded_shap):.8f} != "
            f"sum(grouped SHAP)={np.sum(grouped_shap):.8f}."
        )

    grouped_recon = float(base_value + np.sum(grouped_shap))
    if not np.isclose(pipeline_proba, grouped_recon, atol=atol, rtol=0):
        raise ValueError(
            f"Instance {idx}: grouped SHAP reconstruction failed. "
            f"actual={pipeline_proba:.8f}, reconstructed={grouped_recon:.8f}, "
            f"discrepancy={pipeline_proba - grouped_recon:.8e}."
        )

    return {
        "index": idx,
        "pipeline_proba_>50K": pipeline_proba,
        "model_sparse_proba_>50K": model_proba,
        "base_value": float(base_value),
        "encoded_reconstruction": encoded_recon,
        "grouped_reconstruction": grouped_recon,
        "encoded_sum": float(np.sum(encoded_shap)),
        "grouped_sum": float(np.sum(grouped_shap)),
        "pipeline_vs_grouped_discrepancy": float(pipeline_proba - grouped_recon),
        "passed": True,
    }


def explain_with_shap(
    classifier,
    X_instances,
    X_background=None,
    show_plots=False,
    plots_dir=None,
    to_print=True,
    validate=True,
):
    """
    Explain selected instances with SHAP values, grouped back to original features.

    Explains P(>50K) in probability space. Local accuracy is validated against the
    full classifier Pipeline when validate=True.

    Limitation: the explainer perturbs encoded one-hot columns independently, which
    can create invalid categorical encodings. Grouped (summed) one-hot contributions
    are a useful aggregation but are not identical to Shapley values defined directly
    over the original categorical variables.

    Returns:
    - explanations: list of dicts with feature contributions for each instance
    """
    if X_background is None:
        X_background = _feature_frame(X_instances)

    if plots_dir is not None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)

    explainer, prep = _build_shap_explainer(classifier, X_background)
    model = classifier.named_steps["model"]
    encoded_names = _encoded_feature_names(classifier)
    encoded_to_original = _build_encoded_to_original_map(prep)
    explanations = []

    for idx in X_instances.index:
        raw = _feature_frame(X_instances.loc[[idx]])
        X_enc_sparse = prep.transform(raw)
        X_enc = _to_dense(X_enc_sparse)
        sv = explainer(X_enc)
        encoded_shap = np.asarray(sv.values[0], dtype=float).reshape(-1)
        base_value = float(np.ravel(sv.base_values)[0])
        grouped = _group_shap_to_original_features(encoded_shap, encoded_to_original)
        contribution = pd.Series(grouped, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)

        validation = None
        if validate:
            validation = _validate_shap_local_accuracy(
                classifier=classifier,
                prep=prep,
                model=model,
                raw=raw,
                X_enc=X_enc,
                encoded_shap=encoded_shap,
                grouped_shap=grouped,
                base_value=base_value,
                idx=idx,
            )

        explanation = {
            "index": idx,
            "base_value": base_value,
            "contributions": contribution,
            "encoded_contributions": pd.Series(encoded_shap, index=encoded_names),
            "validation": validation,
        }
        explanations.append(explanation)

        if to_print:
            row = X_instances.loc[idx]
            true_label = int(row["true_label"]) if "true_label" in X_instances.columns else None
            pred_label = (
                int(row["pred_label"])
                if "pred_label" in X_instances.columns
                else int(classifier.predict(raw)[0])
            )
            conf = float(row["confidence"]) if "confidence" in X_instances.columns else None
            actual_p = float(classifier.predict_proba(raw)[0, 1])
            print(f"\nSHAP explanation for instance {idx}:")
            if true_label is not None:
                msg = f"  true={CLASS_NAMES[true_label]}, pred={CLASS_NAMES[pred_label]}"
                if conf is not None:
                    msg += f", confidence={conf:.3f}"
                print(msg)
            print(f"  Actual P(>50K)={actual_p:.6f}; SHAP base+sum={base_value + grouped.sum():.6f}")
            if validation is not None:
                print("  Local-accuracy validation: PASSED")
            print("  Top feature contributions (toward P(>50K)):")
            for feat, value in contribution.head(8).items():
                direction = "pushes >50K" if value > 0 else "pushes <=50K"
                print(f"    {feat:20s} {value:+.4f} ({direction})")

        if show_plots or plots_dir is not None:
            # Display original (raw) feature values beside grouped contributions.
            row_exp = shap.Explanation(
                values=grouped,
                base_values=base_value,
                data=raw.iloc[0].to_numpy(),
                feature_names=FEATURE_COLS,
            )
            shap.plots.waterfall(row_exp, max_display=len(FEATURE_COLS), show=False)
            plt.title(f"SHAP Waterfall — instance {idx}")
            plt.tight_layout()
            if plots_dir is not None:
                out_path = plots_dir / f"shap_waterfall_instance_{idx}.png"
                plt.savefig(out_path, bbox_inches="tight", dpi=150)
                if to_print:
                    print(f"  Saved plot: {out_path}")
            if show_plots:
                plt.show()
            else:
                plt.close()

    return explanations


def explain_with_lime(classifier, X_train, X_instances, num_features=8, to_print=True):
    """
    Explain selected instances with LIME (integer-encoded categoricals).

    Explains the *predicted* class (not necessarily P(>50K)). For false negatives
    this is the opposite polarity of SHAP's P(>50K) explanations — do not compare
    magnitudes directly.

    Returns:
    - explanations: list of dicts with index, label, score, and feature weights
    """
    X_train_lime = _feature_frame(X_train)
    cat_maps = {}
    for col in LIME_CATEGORICAL:
        if col in BIN:
            # Keep deterministic {0, 1} labels for the binary age indicator.
            cats = [0, 1]
        else:
            cats = sorted(X_train_lime[col].astype(str).unique())
        cat_maps[col] = cats
        if col in BIN:
            X_train_lime[col] = X_train_lime[col].astype(int)
        else:
            mapping = {val: i for i, val in enumerate(cats)}
            X_train_lime[col] = X_train_lime[col].astype(str).map(mapping)

    def lime_predict_proba(arr):
        df_in = pd.DataFrame(arr, columns=FEATURE_COLS)
        for col in LIME_CATEGORICAL:
            cats = cat_maps[col]
            decoded = []
            for v in df_in[col]:
                i = int(np.clip(round(float(v)), 0, len(cats) - 1))
                decoded.append(cats[i])
            df_in[col] = decoded
            if col in BIN:
                df_in[col] = df_in[col].astype(int)
        for col in NUM:
            df_in[col] = df_in[col].astype(float)
        return classifier.predict_proba(df_in)

    categorical_features = [FEATURE_COLS.index(c) for c in LIME_CATEGORICAL]
    categorical_names = {
        FEATURE_COLS.index(c): [str(v) for v in cat_maps[c]] for c in LIME_CATEGORICAL
    }

    explainer = LimeTabularExplainer(
        training_data=X_train_lime.values.astype(float),
        feature_names=FEATURE_COLS,
        categorical_features=categorical_features,
        categorical_names=categorical_names,
        class_names=CLASS_NAMES,
        random_state=CUTTING_SEED,
    )

    explanations = []
    for idx in X_instances.index:
        raw = _feature_frame(X_instances.loc[[idx]])
        lime_row = raw.copy()
        for col in LIME_CATEGORICAL:
            cats = cat_maps[col]
            if col in BIN:
                val = int(lime_row[col].iloc[0])
                if val not in cats:
                    raise ValueError(f"Instance {idx}: invalid age_bin={val}")
                lime_row[col] = val
            else:
                mapping = {val: i for i, val in enumerate(cats)}
                mapped = lime_row[col].astype(str).map(mapping)
                if mapped.isna().any():
                    unseen = raw[col].astype(str).iloc[0]
                    raise ValueError(
                        f"Instance {idx}: categorical value {unseen!r} for {col} "
                        "is not in the LIME training vocabulary."
                    )
                lime_row[col] = mapped.astype(int)

        pred_label = (
            int(X_instances.loc[idx, "pred_label"])
            if "pred_label" in X_instances.columns
            else int(classifier.predict(raw)[0])
        )
        exp = explainer.explain_instance(
            lime_row.values[0].astype(float),
            lime_predict_proba,
            num_features=num_features,
            labels=(pred_label,),
        )
        items = exp.as_list(label=pred_label)
        score = float(exp.score)
        explanations.append(
            {
                "index": idx,
                "explained_label": pred_label,
                "explained_class": CLASS_NAMES[pred_label],
                "score": score,
                "items": items,
            }
        )

        if to_print:
            print(
                f"\nLIME explanation for instance {idx} "
                f"(toward predicted class {CLASS_NAMES[pred_label]}):"
            )
            print(f"  Local surrogate fidelity (R^2): {score:.4f}")
            for feat, weight in items:
                print(f"    {feat:40s} {weight:+.4f}")

    return explanations


def explain_with_dice(
    classifier,
    X_train,
    y_train,
    X_instances,
    total_cfs=3,
    features_to_keep_fixed=None,
    to_print=True,
):
    """
    Generate DiCE counterfactuals for selected instances.
    By default sex and age_bin stay fixed.

    Counterfactuals come from random search and are not necessarily minimal,
    realistic, or actionable — they probe classifier behaviour under the chosen
    feature-variation policy.

    Returns:
    - counterfactuals: dict mapping instance index -> DataFrame of query + CFs
    - summary: dict with change-frequency statistics
    """
    if features_to_keep_fixed is None:
        features_to_keep_fixed = SENSITIVE_FEATURES

    train_df = _feature_frame(X_train)
    train_df["income"] = pd.Series(y_train, index=X_train.index).to_numpy()

    dice_data = dice_ml.Data(
        dataframe=train_df,
        continuous_features=NUM + BIN,
        outcome_name="income",
    )
    dice_model = dice_ml.Model(model=classifier, backend="sklearn")
    dice_exp = dice_ml.Dice(dice_data, dice_model, method="random")
    features_to_vary = [c for c in FEATURE_COLS if c not in features_to_keep_fixed]

    counterfactuals = {}
    change_counts = {c: 0 for c in features_to_vary}
    n_cf_total = 0
    n_single_feature = 0
    n_flipped = 0

    for idx in X_instances.index:
        query = _feature_frame(X_instances.loc[[idx]])
        pred = (
            int(X_instances.loc[idx, "pred_label"])
            if "pred_label" in X_instances.columns
            else int(classifier.predict(query)[0])
        )
        query_proba = classifier.predict_proba(query)[0]
        try:
            cf = dice_exp.generate_counterfactuals(
                query,
                total_CFs=total_cfs,
                desired_class="opposite",
                features_to_vary=features_to_vary,
                random_seed=CUTTING_SEED,
            )
            c_df = cf.cf_examples_list[0].final_cfs_df.copy().reset_index(drop=True)
        except Exception as exc:
            if to_print:
                print(f"\nDiCE could not generate counterfactuals for instance {idx}: {exc}")
            counterfactuals[idx] = None
            continue

        if c_df is None or len(c_df) == 0:
            if to_print:
                print(f"\nDiCE returned no counterfactuals for instance {idx}.")
            counterfactuals[idx] = None
            continue

        if len(c_df) < total_cfs and to_print:
            print(
                f"\nDiCE generated only {len(c_df)}/{total_cfs} counterfactuals "
                f"for instance {idx}."
            )

        q_df = query.copy().reset_index(drop=True)
        q_df["income"] = pred
        q_df["proba_<=50K"] = float(query_proba[0])
        q_df["proba_>50K"] = float(query_proba[1])
        q_df.index = [f"query_{idx}"]

        cf_features = c_df[FEATURE_COLS]
        cf_preds = classifier.predict(cf_features).astype(int)
        cf_probas = classifier.predict_proba(cf_features)
        c_df = c_df.copy()
        c_df["income"] = cf_preds
        c_df["proba_<=50K"] = cf_probas[:, 0]
        c_df["proba_>50K"] = cf_probas[:, 1]

        # Verify sensitive attributes stayed fixed.
        for sens in features_to_keep_fixed:
            q_val = query[sens].iloc[0]
            if sens in BIN:
                bad = c_df[sens].astype(int) != int(q_val)
            else:
                bad = c_df[sens].astype(str) != str(q_val)
            if bad.any():
                raise ValueError(
                    f"Instance {idx}: DiCE changed fixed sensitive feature {sens!r}."
                )

        changed_feature_lists = []
        for i in range(len(c_df)):
            changed = []
            for col in features_to_vary:
                left = query[col].iloc[0]
                right = c_df.loc[i, col]
                if col in NUM + BIN:
                    if not np.isclose(float(left), float(right), equal_nan=True):
                        changed.append(col)
                else:
                    if str(left) != str(right):
                        changed.append(col)
            changed_feature_lists.append(changed)
            for col in changed:
                change_counts[col] += 1
            n_cf_total += 1
            if len(changed) == 1:
                n_single_feature += 1
            if int(cf_preds[i]) != pred:
                n_flipped += 1

        c_df["changed_features"] = [",".join(ch) if ch else "" for ch in changed_feature_lists]
        c_df["n_changed_features"] = [len(ch) for ch in changed_feature_lists]
        c_df["flips_prediction"] = (cf_preds != pred)
        c_df.index = [f"CF[{i}]_{idx}" for i in range(len(c_df))]

        combined = pd.concat([q_df, c_df], axis=0, sort=False)
        counterfactuals[idx] = combined

        if to_print:
            print(f"\nDiCE counterfactuals for instance {idx} (sex/age_bin kept fixed):")
            display_cols = FEATURE_COLS + ["income", "proba_<=50K", "proba_>50K", "changed_features"]
            print(combined[[c for c in display_cols if c in combined.columns]].to_string())
            flipped = int((cf_preds != pred).sum())
            print(f"  Valid counterfactuals generated: {len(c_df)} (requested {total_cfs})")
            print(f"  Counterfactuals that flip the prediction: {flipped}/{len(c_df)}")
            print(f"  Query P(pred={CLASS_NAMES[pred]})={float(query_proba[pred]):.4f}")
            for i, changed in enumerate(changed_feature_lists):
                print(
                    f"  CF[{i}] changed ({len(changed)}): {changed or '[]'}; "
                    f"P(>50K)={cf_probas[i, 1]:.4f}; flip={bool(cf_preds[i] != pred)}"
                )
            n_single = sum(1 for ch in changed_feature_lists if len(ch) == 1)
            if n_single:
                print(f"  Single-feature counterfactuals: {n_single}/{len(c_df)}")

    summary = {
        "n_counterfactuals": n_cf_total,
        "n_flipped": n_flipped,
        "n_single_feature": n_single_feature,
        "feature_change_counts": change_counts,
        "most_frequent_changes": sorted(
            change_counts.items(), key=lambda kv: (-kv[1], kv[0])
        ),
    }
    if to_print and n_cf_total:
        print("\nDiCE feature-change summary (across all generated counterfactuals):")
        for feat, count in summary["most_frequent_changes"]:
            if count > 0:
                print(f"  {feat:20s} changed in {count}/{n_cf_total} CFs")
        print(
            f"  Single-feature CFs: {n_single_feature}/{n_cf_total}; "
            f"flips: {n_flipped}/{n_cf_total}"
        )

    return counterfactuals, summary


def _predict_scenario(classifier, row, true_label, confidence_threshold):
    """Run one restoration scenario and return prediction diagnostics."""
    pred = int(classifier.predict(row)[0])
    proba = classifier.predict_proba(row)[0]
    conf = float(proba[pred])
    true_proba = float(proba[int(true_label)])
    return {
        "pred": pred,
        "confidence": conf,
        "true_class_proba": true_proba,
        "proba_<=50K": float(proba[0]),
        "proba_>50K": float(proba[1]),
        "correct": pred == int(true_label),
        "wrong_and_confident": (pred != int(true_label)) and (conf >= confidence_threshold),
    }


def investigate_noisy_sensitive_attributes(
    classifier,
    X_private,
    X_real,
    y,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    top_k=None,
    to_print=True,
    y_real=None,
):
    """
    For wrong+confident private predictions, restore real sex/age_bin values
    under four scenarios and measure the effect on the same trained classifier.

    Scenarios (no retraining; all other features unchanged):
      1) privatized observation
      2) restore only age_bin
      3) restore only sex
      4) restore both sensitive attributes

    By default analyzes ALL highly confident incorrect predictions (top_k=None).
    Original sensitive values are auditor-only information.

    Returns:
    - report: detailed per-instance DataFrame
    - summary: aggregate statistics dict
    """
    validate_original_private_alignment(
        X_private, X_real, y_private=y, y_real=y_real if y_real is not None else y
    )

    y = pd.Series(y, index=X_private.index)
    summary_all = identify_wrong_confident_predictions(
        classifier,
        X_private,
        y,
        confidence_threshold=confidence_threshold,
        top_k=None,
        to_print=False,
    )

    if top_k is not None:
        summary_all = summary_all.head(top_k)

    if len(summary_all) == 0:
        if to_print:
            print("No wrong+confident instances found; cannot investigate noisy Age/Sex.")
        empty = pd.DataFrame()
        return empty, {"n_analyzed": 0}

    rows = []
    for idx in summary_all.index:
        private_row = _feature_frame(X_private.loc[[idx]])
        true_label = int(y.loc[idx])

        sex_private = private_row["sex"].iloc[0]
        age_private = int(private_row["age_bin"].iloc[0])
        sex_real = X_real.loc[idx, "sex"]
        age_real = int(X_real.loc[idx, "age_bin"])
        sex_noisy = sex_private != sex_real
        age_noisy = age_private != age_real

        row_age = private_row.copy()
        row_age["age_bin"] = age_real
        row_sex = private_row.copy()
        row_sex["sex"] = sex_real
        row_both = private_row.copy()
        row_both["sex"] = sex_real
        row_both["age_bin"] = age_real

        private_out = _predict_scenario(classifier, private_row, true_label, confidence_threshold)
        age_out = _predict_scenario(classifier, row_age, true_label, confidence_threshold)
        sex_out = _predict_scenario(classifier, row_sex, true_label, confidence_threshold)
        both_out = _predict_scenario(classifier, row_both, true_label, confidence_threshold)

        # Mutually exclusive outcome of restoring both attributes.
        if both_out["correct"]:
            both_outcome = "corrected"
        elif both_out["wrong_and_confident"]:
            both_outcome = "still_wrong_and_confident"
        else:
            both_outcome = "still_wrong_not_confident"

        delta_true = both_out["true_class_proba"] - private_out["true_class_proba"]
        if np.isclose(delta_true, 0.0, atol=1e-12):
            true_proba_change_dir = "unchanged"
        elif delta_true > 0:
            true_proba_change_dir = "increased"
        else:
            true_proba_change_dir = "decreased"

        rows.append(
            {
                "index": idx,
                "true_label": true_label,
                "sex_private": sex_private,
                "sex_real": sex_real,
                "age_bin_private": age_private,
                "age_bin_real": age_real,
                "sex_noisy": bool(sex_noisy),
                "age_bin_noisy": bool(age_noisy),
                "noise_pattern": (
                    "none"
                    if not sex_noisy and not age_noisy
                    else "age_only"
                    if age_noisy and not sex_noisy
                    else "sex_only"
                    if sex_noisy and not age_noisy
                    else "both"
                ),
                "private_pred": private_out["pred"],
                "private_confidence": private_out["confidence"],
                "private_true_class_proba": private_out["true_class_proba"],
                "age_only_pred": age_out["pred"],
                "age_only_confidence": age_out["confidence"],
                "age_only_true_class_proba": age_out["true_class_proba"],
                "age_only_correct": age_out["correct"],
                "age_only_delta_true_proba": age_out["true_class_proba"] - private_out["true_class_proba"],
                "sex_only_pred": sex_out["pred"],
                "sex_only_confidence": sex_out["confidence"],
                "sex_only_true_class_proba": sex_out["true_class_proba"],
                "sex_only_correct": sex_out["correct"],
                "sex_only_delta_true_proba": sex_out["true_class_proba"] - private_out["true_class_proba"],
                "both_pred": both_out["pred"],
                "both_confidence": both_out["confidence"],
                "both_true_class_proba": both_out["true_class_proba"],
                "both_correct": both_out["correct"],
                "both_wrong_and_confident": both_out["wrong_and_confident"],
                "both_outcome": both_outcome,
                "both_delta_true_proba": delta_true,
                "both_true_proba_change": true_proba_change_dir,
            }
        )

    report = pd.DataFrame(rows).set_index("index")
    aggregate = _summarize_noise_restoration(report)

    if to_print:
        _print_noise_restoration_summary(report, aggregate)

    return report, aggregate


def _summarize_noise_restoration(report: pd.DataFrame) -> dict:
    n = len(report)
    if n == 0:
        return {"n_analyzed": 0}

    def count_mask(mask):
        return int(mask.sum())

    none_m = report["noise_pattern"] == "none"
    age_m = report["noise_pattern"] == "age_only"
    sex_m = report["noise_pattern"] == "sex_only"
    both_m = report["noise_pattern"] == "both"
    any_noise = ~none_m

    corrected = report["both_outcome"] == "corrected"
    still_conf = report["both_outcome"] == "still_wrong_and_confident"
    still_not = report["both_outcome"] == "still_wrong_not_confident"

    deltas = report["both_delta_true_proba"]
    summary = {
        "n_analyzed": n,
        "n_no_sensitive_modified": count_mask(none_m),
        "pct_no_sensitive_modified": _pct(count_mask(none_m), n),
        "n_age_only_modified": count_mask(age_m),
        "pct_age_only_modified": _pct(count_mask(age_m), n),
        "n_sex_only_modified": count_mask(sex_m),
        "pct_sex_only_modified": _pct(count_mask(sex_m), n),
        "n_both_modified": count_mask(both_m),
        "pct_both_modified": _pct(count_mask(both_m), n),
        "n_corrected_by_age_only": count_mask(report["age_only_correct"]),
        "pct_corrected_by_age_only": _pct(count_mask(report["age_only_correct"]), n),
        "n_corrected_by_sex_only": count_mask(report["sex_only_correct"]),
        "pct_corrected_by_sex_only": _pct(count_mask(report["sex_only_correct"]), n),
        "n_corrected_by_both": count_mask(corrected),
        "pct_corrected_by_both": _pct(count_mask(corrected), n),
        "n_still_wrong_not_confident": count_mask(still_not),
        "pct_still_wrong_not_confident": _pct(count_mask(still_not), n),
        "n_still_wrong_and_confident": count_mask(still_conf),
        "pct_still_wrong_and_confident": _pct(count_mask(still_conf), n),
        "n_true_proba_increased": count_mask(report["both_true_proba_change"] == "increased"),
        "n_true_proba_decreased": count_mask(report["both_true_proba_change"] == "decreased"),
        "n_true_proba_unchanged": count_mask(report["both_true_proba_change"] == "unchanged"),
        "mean_delta_true_class_proba": float(deltas.mean()) if n else 0.0,
        "median_delta_true_class_proba": float(deltas.median()) if n else 0.0,
        "max_improvement_true_class_proba": float(deltas.max()) if n else 0.0,
        "max_deterioration_true_class_proba": float(deltas.min()) if n else 0.0,
        "n_with_any_noise": count_mask(any_noise),
        "pct_corrected_by_both_among_noisy": _pct(
            count_mask(corrected & any_noise), count_mask(any_noise)
        ),
        "pct_still_wrong_and_confident_among_noisy": _pct(
            count_mask(still_conf & any_noise), count_mask(any_noise)
        ),
        "pct_still_wrong_not_confident_among_noisy": _pct(
            count_mask(still_not & any_noise), count_mask(any_noise)
        ),
    }
    return summary


def _print_noise_restoration_summary(report: pd.DataFrame, aggregate: dict):
    print("\nInvestigation: are noisy Age/Sex responsible for wrong+confident predictions?")
    print(f"  Analyzed highly confident incorrect predictions: {aggregate['n_analyzed']}")
    print(
        f"  Noise patterns: none={aggregate['n_no_sensitive_modified']} "
        f"({aggregate['pct_no_sensitive_modified']:.1f}%), "
        f"age_only={aggregate['n_age_only_modified']} "
        f"({aggregate['pct_age_only_modified']:.1f}%), "
        f"sex_only={aggregate['n_sex_only_modified']} "
        f"({aggregate['pct_sex_only_modified']:.1f}%), "
        f"both={aggregate['n_both_modified']} ({aggregate['pct_both_modified']:.1f}%)"
    )
    print(
        f"  Corrected by restoring only age_bin: "
        f"{aggregate['n_corrected_by_age_only']} ({aggregate['pct_corrected_by_age_only']:.1f}%)"
    )
    print(
        f"  Corrected by restoring only sex: "
        f"{aggregate['n_corrected_by_sex_only']} ({aggregate['pct_corrected_by_sex_only']:.1f}%)"
    )
    print(
        f"  Corrected by restoring both: "
        f"{aggregate['n_corrected_by_both']} ({aggregate['pct_corrected_by_both']:.1f}%)"
    )
    print(
        f"  Still wrong, no longer highly confident: "
        f"{aggregate['n_still_wrong_not_confident']} "
        f"({aggregate['pct_still_wrong_not_confident']:.1f}%)"
    )
    print(
        f"  Still wrong and highly confident: "
        f"{aggregate['n_still_wrong_and_confident']} "
        f"({aggregate['pct_still_wrong_and_confident']:.1f}%)"
    )
    print(
        f"  Among instances with any sensitive noise (n={aggregate['n_with_any_noise']}): "
        f"corrected={aggregate['pct_corrected_by_both_among_noisy']:.1f}%, "
        f"still confident errors={aggregate['pct_still_wrong_and_confident_among_noisy']:.1f}%"
    )
    print(
        f"  True-class probability change after restoring both: "
        f"mean={aggregate['mean_delta_true_class_proba']:+.6f}, "
        f"median={aggregate['median_delta_true_class_proba']:+.6f}, "
        f"max improvement={aggregate['max_improvement_true_class_proba']:+.6f}, "
        f"max deterioration={aggregate['max_deterioration_true_class_proba']:+.6f}"
    )
    print(
        f"  True-class P direction: increased={aggregate['n_true_proba_increased']}, "
        f"decreased={aggregate['n_true_proba_decreased']}, "
        f"unchanged={aggregate['n_true_proba_unchanged']}"
    )
    print(
        "  Note: this experiment measures the inference-time effect of noisy Sex/Age. "
        "It does not isolate how privacy noise shaped the relationships learned at training time."
    )


def _save_question6_artifacts(
    results_dir,
    all_confident_errors,
    selected,
    shap_explanations,
    lime_explanations,
    dice_explanations,
    dice_summary,
    noise_report,
    noise_summary,
):
    """Persist structured Question 6 artefacts under results_dir."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    all_confident_errors.to_csv(results_dir / "confident_errors.csv")
    selected.to_csv(results_dir / "selected_instances.csv")

    shap_rows = []
    shap_val_rows = []
    for exp in shap_explanations:
        idx = exp["index"]
        for feat, value in exp["contributions"].items():
            shap_rows.append({"index": idx, "feature": feat, "shap_value": float(value)})
        if exp.get("validation"):
            shap_val_rows.append(exp["validation"])
    pd.DataFrame(shap_rows).to_csv(results_dir / "shap_contributions.csv", index=False)
    pd.DataFrame(shap_val_rows).to_csv(results_dir / "shap_validation.csv", index=False)

    lime_rows = []
    for exp in lime_explanations:
        # Support both legacy tuple returns and new dict returns.
        if isinstance(exp, tuple):
            idx, items = exp
            score = np.nan
            explained_class = ""
            explained_label = np.nan
        else:
            idx = exp["index"]
            items = exp["items"]
            score = exp.get("score", np.nan)
            explained_class = exp.get("explained_class", "")
            explained_label = exp.get("explained_label", np.nan)
        for rank, (feat, weight) in enumerate(items, start=1):
            lime_rows.append(
                {
                    "index": idx,
                    "explained_label": explained_label,
                    "explained_class": explained_class,
                    "fidelity_score": score,
                    "rank": rank,
                    "rule": feat,
                    "weight": float(weight),
                }
            )
    pd.DataFrame(lime_rows).to_csv(results_dir / "lime_explanations.csv", index=False)

    dice_rows = []
    for idx, combined in dice_explanations.items():
        if combined is None:
            dice_rows.append({"instance_index": idx, "row_id": None, "status": "failed"})
            continue
        tmp = combined.copy()
        tmp["instance_index"] = idx
        tmp["row_id"] = tmp.index.astype(str)
        tmp["status"] = "ok"
        dice_rows.append(tmp.reset_index(drop=True))
    if dice_rows:
        dice_df = pd.concat(dice_rows, ignore_index=True, sort=False)
    else:
        dice_df = pd.DataFrame()
    dice_df.to_csv(results_dir / "dice_counterfactuals.csv", index=False)

    noise_report.to_csv(results_dir / "noise_restoration_report.csv")
    payload = {
        "noise_restoration": noise_summary,
        "dice_summary": {
            "n_counterfactuals": dice_summary.get("n_counterfactuals", 0),
            "n_flipped": dice_summary.get("n_flipped", 0),
            "n_single_feature": dice_summary.get("n_single_feature", 0),
            "feature_change_counts": dice_summary.get("feature_change_counts", {}),
        },
        "identification_stats": selected.attrs.get(
            "identification_stats", all_confident_errors.attrs.get("identification_stats", {})
        ),
    }
    with open(results_dir / "noise_restoration_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def study_private_classifier_explainability(
    private_classifier,
    X_train_private,
    y_train_private,
    X_test_private,
    y_test_private,
    X_test_real,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    top_k=5,
    show_plots=False,
    plots_dir=None,
    results_dir=None,
    to_print=True,
    y_test_real=None,
):
    """
    End-to-end Question 6 analysis for the private classifier.

    Expensive explainers (SHAP / LIME / DiCE) run on the top_k most confident
    mistakes. The sensitive-attribute restoration study runs on all highly
    confident incorrect predictions.
    """
    if y_test_real is None:
        y_test_real = y_test_private

    if to_print:
        print("0) Validating alignment between private and original test sets...")
    validate_original_private_alignment(
        X_test_private, X_test_real, y_private=y_test_private, y_real=y_test_real
    )
    if to_print:
        print("  Alignment validation: PASSED")

    if to_print:
        print("1) Identifying wrong but highly confident predictions...")
    all_confident = identify_wrong_confident_predictions(
        private_classifier,
        X_test_private,
        y_test_private,
        confidence_threshold=confidence_threshold,
        top_k=None,
        n_explain=top_k,
        to_print=to_print,
    )
    selected = all_confident.head(top_k) if top_k is not None else all_confident.copy()
    if all_confident.attrs:
        selected.attrs = dict(all_confident.attrs)

    if len(selected) == 0:
        if to_print:
            print("No instances to explain.")
        return {
            "wrong_confident": selected,
            "all_confident_errors": all_confident,
            "shap": [],
            "lime": [],
            "dice": {},
            "dice_summary": {},
            "noise_report": all_confident,
            "noise_summary": {"n_analyzed": 0},
        }

    if to_print:
        print("\n2) Explaining selected instances with SHAP...")
        print(
            "  Note: SHAP explains P(>50K) in probability space. "
            "One-hot columns are perturbed independently; grouped categorical "
            "contributions sum encoded SHAP values and are not identical to "
            "Shapley values over the original categoricals."
        )
    shap_explanations = explain_with_shap(
        private_classifier,
        selected,
        X_background=X_train_private,
        show_plots=show_plots,
        plots_dir=plots_dir,
        to_print=to_print,
        validate=True,
    )

    if to_print:
        print("\n3) Explaining selected instances with LIME...")
        print(
            "  Note: LIME explains the predicted class; SHAP explains P(>50K). "
            "Signs/magnitudes are not directly comparable, especially for false negatives."
        )
    lime_explanations = explain_with_lime(
        private_classifier, X_train_private, selected, to_print=to_print
    )

    if to_print:
        print("\n4) Generating DiCE counterfactuals (keeping sex/age_bin fixed)...")
        print(
            "  Note: DiCE uses random search; counterfactuals are not necessarily "
            "minimal, realistic, or actionable."
        )
    dice_explanations, dice_summary = explain_with_dice(
        private_classifier,
        X_train_private,
        y_train_private,
        selected,
        to_print=to_print,
    )

    if to_print:
        print(
            "\n5) Checking whether noisy Age/Sex caused the confident mistakes "
            "(all highly confident errors)..."
        )
    noise_report, noise_summary = investigate_noisy_sensitive_attributes(
        private_classifier,
        X_test_private,
        X_test_real,
        y_test_private,
        confidence_threshold=confidence_threshold,
        top_k=None,
        to_print=to_print,
        y_real=y_test_real,
    )

    if to_print and len(selected) > 0 and len(noise_report) > 0:
        print("\nDetailed restoration table for the selected explanation instances:")
        detail_cols = [
            "true_label",
            "sex_noisy",
            "age_bin_noisy",
            "private_pred",
            "private_confidence",
            "private_true_class_proba",
            "age_only_correct",
            "sex_only_correct",
            "both_correct",
            "both_outcome",
            "both_delta_true_proba",
        ]
        print(noise_report.loc[selected.index, detail_cols].to_string())

    if results_dir is not None:
        _save_question6_artifacts(
            results_dir=results_dir,
            all_confident_errors=all_confident,
            selected=selected,
            shap_explanations=shap_explanations,
            lime_explanations=lime_explanations,
            dice_explanations=dice_explanations,
            dice_summary=dice_summary,
            noise_report=noise_report,
            noise_summary=noise_summary,
        )
        if to_print:
            print(f"\nStructured Question 6 results saved under: {Path(results_dir).resolve()}")

    return {
        "wrong_confident": selected,
        "all_confident_errors": all_confident,
        "shap": shap_explanations,
        "lime": lime_explanations,
        "dice": dice_explanations,
        "dice_summary": dice_summary,
        "noise_report": noise_report,
        "noise_summary": noise_summary,
    }

"""
Explainability utilities for the private classifier (Question 6).

Identify wrong but highly confident predictions, explain them (SHAP / LIME / DiCE),
and check whether noisy Age/Sex values are responsible.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
import dice_ml

from src.pipeline_elements.pipeline import NUM, CAT, BIN, CUTTING_SEED

CONFIDENCE_THRESHOLD = 0.9
SENSITIVE_FEATURES = ["sex", "age_bin"]
FEATURE_COLS = NUM + CAT + BIN
CLASS_NAMES = ["<=50K", ">50K"]

def _prediction_confidence(proba, y_pred):
    """Confidence = probability assigned to the predicted class."""
    y_pred = np.asarray(y_pred).astype(int)
    return proba[np.arange(len(y_pred)), y_pred]


def _feature_frame(X):
    """Keep model input columns only."""
    return X[FEATURE_COLS].copy()


def identify_wrong_confident_predictions(classifier, X: pd.DataFrame, y: np.ndarray, confidence_threshold: float = CONFIDENCE_THRESHOLD, top_k: int = None, to_print: bool = False) -> pd.DataFrame:
    """
    Identify instances where the classifier is wrong but highly confident.
    Parameters:
    - classifier: trained sklearn Pipeline
    - X: pandas DataFrame, features
    - y: array-like, true labels
    - confidence_threshold: float, minimum predicted-class probability
    - top_k: optional int, keep only the top-k most confident mistakes
    - to_print: bool, print a short summary if True
    Returns:
    - summary: pandas DataFrame with selected feature rows plus true/pred/confidence
    """
    #match indices of X and y
    y = pd.Series(y, index=X.index)
    #keep only the features we need
    X_feat = _feature_frame(X)
    #returns 2d array of shape (n_samples, n_classes)
    proba = classifier.predict_proba(X_feat)
    #returns 1d array of shape (n_samples,)
    y_pred = classifier.predict(X_feat)
    #returns 1d array of shape (n_samples,)
    confidence = _prediction_confidence(proba, y_pred)

    #change y from pandas Series to numpy array to be able to create the conditions for the mask
    wrong = y_pred != y.to_numpy()
    confident = confidence >= confidence_threshold
    mask = wrong & confident

    summary = X_feat.loc[mask].copy()
    summary["true_label"] = y.loc[mask].to_numpy()
    summary["pred_label"] = y_pred[mask]
    summary["confidence"] = confidence[mask]
    #select the probability of the predicted class 0 or 1(indexing keeping only the rows that are True in the mask)
    summary["proba_<=50K"] = proba[mask, 0]
    summary["proba_>50K"] = proba[mask, 1]
    summary = summary.sort_values("confidence", ascending=False)

    if top_k is not None:
        summary = summary.head(top_k)

    if to_print:
        print(f"Wrong but highly confident instances (threshold={confidence_threshold}): {len(summary)}")
        if len(summary) > 0:
            #print only relevant columns to have better readability and to string to ensure that everything is visible
            print(summary[["true_label", "pred_label", "confidence", "sex", "age_bin"]].to_string())
            print(summary.head(5).to_string())

    return summary


def _encoded_feature_names(classifier):
    #num___columns-name split to get the original name
    return [name.split("__", 1)[1] for name in classifier.named_steps["prep"].get_feature_names_out()]


def _to_dense(matrix):
    # categorical features are stored as sparse matrices, so we need to convert them to dense matrices(fill up with zeros to make it dense)
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _group_shap_to_original_features(shap_values_row, encoded_names):
    """Sum one-hot SHAP contributions back to the original feature names."""
    #initialize an array of zeros with the length of the number of features
    grouped = np.zeros(len(FEATURE_COLS))
    for j, feat in enumerate(FEATURE_COLS):#(index, feature name)
        if feat in NUM or feat in BIN:
            col_indices = [k for k, name in enumerate(encoded_names) if name == feat]
        else:
            #returns all k-index values that belong to column name that starts with feat
            col_indices = [k for k, name in enumerate(encoded_names) if name.startswith(feat + "_")]
        if col_indices:
            #groups shap values of the same feat using array indexing with the collected k(column indices)
            grouped[j] = np.asarray(shap_values_row)[col_indices].sum()
    #returns the grouped array that has the sum of the shap values of the same feature
    return grouped


def _build_shap_explainer(classifier, X_background, max_background=50):
    """
    Build a SHAP explainer on the numerically encoded feature space.
    """
    prep = classifier.named_steps["prep"]
    model = classifier.named_steps["model"]
    background = _feature_frame(X_background) #keep only the features we need
    if len(background) > max_background:#to keep shap fast limit the number of background samples from which average is taken
        background = background.sample(max_background, random_state=CUTTING_SEED)
    X_bg = _to_dense(prep.transform(background))

    #function that shap uses to play around with different values of the features to see how the model would predict
    def predict_positive_proba(data):
        return model.predict_proba(np.asarray(data))[:, 1]

    return shap.Explainer(predict_positive_proba, X_bg), prep


def explain_with_shap(classifier, X_instances, X_background=None, show_plots=False, plots_dir=None, to_print=True):
    """
    Explain selected instances with SHAP values, grouped back to original features.

    Parameters:
    - show_plots: if True, display waterfall plots interactively
    - plots_dir: optional path; if set, save waterfall PNGs there

    Returns:
    - explanations: list of dicts with feature contributions for each instance
    """
    if X_background is None:
        X_background = _feature_frame(X_instances)

    if plots_dir is not None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)

    explainer, prep = _build_shap_explainer(classifier, X_background)
    # name of features 
    encoded_names = _encoded_feature_names(classifier)
    explanations = []

    for idx in X_instances.index:
        raw = _feature_frame(X_instances.loc[[idx]])
        X_enc = _to_dense(prep.transform(raw))
        #values of the features for the instance
        sv = explainer(X_enc)
        grouped = _group_shap_to_original_features(sv.values[0], encoded_names)
        #match each feature name to the corresponding shap value
        contribution = pd.Series(grouped, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)

        explanation = {
            "index": idx,
            "base_value": float(np.ravel(sv.base_values)[0]), #this is the avg contribution from x_bg
            "contributions": contribution,
        }
        explanations.append(explanation)

        if to_print:
            row = X_instances.loc[idx]#rather than datafram of 1 row (double brackets), it returns series 
            #check if true_label is in the series
            true_label = int(row["true_label"]) if "true_label" in X_instances.columns else None
            #check if pred_label is in the series
            pred_label = (
                int(row["pred_label"])
                if "pred_label" in X_instances.columns
                else int(classifier.predict(raw)[0]) #predict the class of the instance otherwise
            )
            conf = float(row["confidence"]) if "confidence" in X_instances.columns else None
            print(f"\nSHAP explanation for instance {idx}:")
            if true_label is not None:
                msg = f"  true={CLASS_NAMES[true_label]}, pred={CLASS_NAMES[pred_label]}"
                if conf is not None:
                    msg += f", confidence={conf:.3f}"
                print(msg)#print the message of the true label, the predicted and the confidence 
            print("  Top feature contributions (toward P(>50K)):")
            for feat, value in contribution.head(8).items():
                #in shap negative values push towards <=50K, positive values push towards >50K
                direction = "pushes >50K" if value > 0 else "pushes <=50K"
                print(f"    {feat:20s} {value:+.4f} ({direction})")

        if show_plots or plots_dir is not None:
            row_exp = shap.Explanation(
                values=grouped,
                base_values=float(np.ravel(sv.base_values)[0]),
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

    Returns:
    - explanations: list of (index, list of (feature_condition, weight))
    """
    X_train_lime = _feature_frame(X_train)
    cat_maps = {}
    for col in CAT:
        #gets all the unique values of the categorical column
        cats = sorted(X_train_lime[col].astype(str).unique())
        cat_maps[col] = cats #saves the list in dictionary
        #creates a mapping of the values to integers
        mapping = {val: i for i, val in enumerate(cats)}
        #replaces the string values in the column with the integers
        X_train_lime[col] = X_train_lime[col].astype(str).map(mapping)

    def lime_predict_proba(arr):
        df_in = pd.DataFrame(arr, columns=FEATURE_COLS)
        for col in CAT:
            cats = cat_maps[col]
            #replaces the integers with the string values, so decodes from int to category string
            df_in[col] = [cats[int(np.clip(round(v), 0, len(cats) - 1))] for v in df_in[col]]
        for col in NUM + BIN:
            #converts the values to floats
            df_in[col] = df_in[col].astype(float)
        return classifier.predict_proba(df_in)

    explainer = LimeTabularExplainer(
        training_data=X_train_lime.values,#values returns 2d numpy array without column names
        feature_names=FEATURE_COLS,
        categorical_features=[FEATURE_COLS.index(c) for c in CAT],#returns the index of the categorical feature
        categorical_names={FEATURE_COLS.index(c): cat_maps[c] for c in CAT},
        class_names=CLASS_NAMES,
        random_state=CUTTING_SEED,
    )

    explanations = []
    for idx in X_instances.index:
        raw = _feature_frame(X_instances.loc[[idx]])#2d dataframe of 1 row
        lime_row = raw.copy()
        for col in CAT:
            cats = cat_maps[col]
            mapping = {val: i for i, val in enumerate(cats)}#creates a mapping of the values to integers
            #replaces the string values in the column with the integers
            lime_row[col] = lime_row[col].astype(str).map(mapping).fillna(0).astype(int)

        pred_label = (
            int(X_instances.loc[idx, "pred_label"])
            if "pred_label" in X_instances.columns
            else int(classifier.predict(raw)[0])#Lime explains the predicted class unlike shap which predicts class p>50
        )
        exp = explainer.explain_instance(
            lime_row.values[0],
            lime_predict_proba,#translator function so lime can query pipeline on synthetic neighbor rows 
            num_features=num_features,#return the top 8 (default) most important local conditions.
            labels=(pred_label,),#1 item tuple to tell lime to compyte weights for pred_label
            )
        items = exp.as_list(label=pred_label)# Extracts the explanation as a list of (rule_string, weight)
        explanations.append((idx, items))

        if to_print:
            print(f"\nLIME explanation for instance {idx} (toward {CLASS_NAMES[pred_label]}):")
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

    Returns:
    - counterfactuals: dict mapping instance index -> DataFrame of query + CFs
    """
    if features_to_keep_fixed is None:
        features_to_keep_fixed = SENSITIVE_FEATURES

    train_df = _feature_frame(X_train)
    #add the income column to the dataframe
    train_df["income"] = pd.Series(y_train, index=X_train.index).to_numpy()

    dice_data = dice_ml.Data(
        dataframe=train_df,#passes the label as well compared to shap and lime which only pass the features
        continuous_features=NUM + BIN,#dice infers that the ones that are not in the list are categorical
        outcome_name="income",#except outcome name
    )
    # pipeline handles preprocessing internally, DiCE can generate raw human-readable DataFrames
    dice_model = dice_ml.Model(model=classifier, backend="sklearn")
    ##countefactural search engine using random sampling 
    dice_exp = dice_ml.Dice(dice_data, dice_model, method="random")
    features_to_vary = [c for c in FEATURE_COLS if c not in features_to_keep_fixed]

    counterfactuals = {}
    for idx in X_instances.index:
        query = _feature_frame(X_instances.loc[[idx]])
        pred = (
            int(X_instances.loc[idx, "pred_label"])
            if "pred_label" in X_instances.columns
            else int(classifier.predict(query)[0])
        )
        try:
            cf = dice_exp.generate_counterfactuals(
                query,
                total_CFs=total_cfs,#how many counterfactuals to generate per instance
                desired_class="opposite",
                features_to_vary=features_to_vary,
                random_seed=CUTTING_SEED,
            )
            #cf_examples_list is a list of counterfactual examples you select 0 for the first row and save it as a dataframe
            c_df = cf.cf_examples_list[0].final_cfs_df.copy().reset_index(drop=True)
            #sometimes cant generate counterfactuals, so we catch the exception and print a message
        except Exception as exc:
            if to_print:
                print(f"\nDiCE could not generate counterfactuals for instance {idx}: {exc}")
            counterfactuals[idx] = None
            continue

        q_df = query.copy().reset_index(drop=True)
        q_df["income"] = pred
        q_df.index = [f"query_{idx}"]
        #get the whole row along with prediction label which if not available we predict it
        if "income" not in c_df.columns:
            c_df["income"] = classifier.predict(c_df[FEATURE_COLS])
        #index the counterfactuals with CF_[index]_instance_index of row 
        c_df.index = [f"CF[{i}]_{idx}" for i in range(len(c_df))]
        #concat the query and the counterfactuals so that 4 row dataframe is created with query and 3 counterfactuals
        combined = pd.concat([q_df, c_df])
        #save into dictionary with key as instance index and value as the combined dataframe
        counterfactuals[idx] = combined

        if to_print:
            #make sure counterfactuals actually flip the prediction
            print(f"\nDiCE counterfactuals for instance {idx} (sex/age_bin kept fixed):")
            print(combined.to_string())
            cf_preds = classifier.predict(c_df[FEATURE_COLS])
            flipped = int((cf_preds != pred).sum())
            print(f"  Counterfactuals that flip the prediction: {flipped}/{len(c_df)}")

    return counterfactuals


def investigate_noisy_sensitive_attributes(
    classifier,
    X_private,
    X_real,
    y,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    top_k=5,
    to_print=True,
):
    """
    For wrong+confident private predictions, restore the real sex/age_bin values
    and check whether the model becomes correct / less confident.
    Assumes X_private and X_real share the same index (same split seed).
    Returns:
    - report: pandas DataFrame summarizing the effect of restoring real sensitive values
    """
    y = pd.Series(y, index=X_private.index)
    summary = identify_wrong_confident_predictions(
        classifier,
        X_private,
        y,
        confidence_threshold=confidence_threshold,
        top_k=top_k,
        to_print=False,
    )

    if len(summary) == 0:
        if to_print:
            print("No wrong+confident instances found; cannot investigate noisy Age/Sex.")
        return summary

    rows = []
    for idx in summary.index:
        private_row = _feature_frame(X_private.loc[[idx]])
        real_row = private_row.copy()
        real_row["sex"] = X_real.loc[idx, "sex"]
        real_row["age_bin"] = X_real.loc[idx, "age_bin"]

        private_pred = int(classifier.predict(private_row)[0])
        private_proba = classifier.predict_proba(private_row)[0]
        private_conf = float(private_proba[private_pred])

        real_pred = int(classifier.predict(real_row)[0])
        real_proba = classifier.predict_proba(real_row)[0]
        real_conf = float(real_proba[real_pred])

        true_label = int(y.loc[idx])
        sex_flipped = private_row["sex"].iloc[0] != X_real.loc[idx, "sex"]
        age_flipped = int(private_row["age_bin"].iloc[0]) != int(X_real.loc[idx, "age_bin"])

        rows.append({
            "index": idx,
            "true_label": true_label,
            "private_pred": private_pred,
            "private_confidence": private_conf,
            "real_pred": real_pred,
            "real_confidence": real_conf,
            "sex_noisy": sex_flipped,
            "age_bin_noisy": age_flipped,
            "becomes_correct_with_real_sensitive": real_pred == true_label,
            "confidence_drop": private_conf - real_conf,
        })

    report = pd.DataFrame(rows).set_index("index")

    if to_print:
        n = len(report)
        n_noisy = int((report["sex_noisy"] | report["age_bin_noisy"]).sum())
        n_fixed = int(report["becomes_correct_with_real_sensitive"].sum())
        print("\nInvestigation: are noisy Age/Sex responsible for wrong+confident predictions?")
        print(f"  Analyzed instances: {n}")
        print(f"  Instances with noisy sex and/or age_bin: {n_noisy}/{n}")
        print(f"  Become correct after restoring real sex/age_bin: {n_fixed}/{n}")
        print(report.to_string())
        if n_fixed > 0:
            print(
                "  Conclusion: for some mistakes, the noisy sensitive attributes are responsible "
                "(prediction flips to the true label once Age/Sex are restored)."
            )
        else:
            print(
                "  Conclusion: restoring real Age/Sex does not fix these mistakes; "
                "other features are the main drivers of the confident errors."
            )

    return report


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
    to_print=True,
):
    """
    End-to-end Question 6 analysis for the private classifier.
    """
    if to_print:
        print("1) Identifying wrong but highly confident predictions...")
    wrong_confident = identify_wrong_confident_predictions(
        private_classifier,
        X_test_private,
        y_test_private,
        confidence_threshold=confidence_threshold,
        top_k=top_k,
        to_print=to_print,
    )

    if len(wrong_confident) == 0:
        if to_print:
            print("No instances to explain.")
        return {
            "wrong_confident": wrong_confident,
            "shap": [],
            "lime": [],
            "dice": {},
            "noise_report": wrong_confident,
        }

    if to_print:
        print("\n2) Explaining those instances with SHAP...")
    shap_explanations = explain_with_shap(
        private_classifier,
        wrong_confident,
        X_background=X_train_private,
        show_plots=show_plots,
        plots_dir=plots_dir,
        to_print=to_print,
    )

    if to_print:
        print("\n3) Explaining those instances with LIME...")
    lime_explanations = explain_with_lime(
        private_classifier, X_train_private, wrong_confident, to_print=to_print
    )

    if to_print:
        print("\n4) Generating DiCE counterfactuals (keeping sex/age_bin fixed)...")
    dice_explanations = explain_with_dice(
        private_classifier,
        X_train_private,
        y_train_private,
        wrong_confident,
        to_print=to_print,
    )

    if to_print:
        print("\n5) Checking whether noisy Age/Sex caused the confident mistakes...")
    noise_report = investigate_noisy_sensitive_attributes(
        private_classifier,
        X_test_private,
        X_test_real,
        y_test_private,
        confidence_threshold=confidence_threshold,
        top_k=top_k,
        to_print=to_print,
    )

    return {
        "wrong_confident": wrong_confident,
        "shap": shap_explanations,
        "lime": lime_explanations,
        "dice": dice_explanations,
        "noise_report": noise_report,
    }

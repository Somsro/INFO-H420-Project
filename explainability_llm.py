import json
import os
import urllib.request
import urllib.error
import numpy as np
import pandas as pd
from pipeline import AGE_THRESHOLD



LLM_URL = os.environ.get("LLM_URL", "http://localhost:11434/v1") #Ollama exposes an OpenAI-compatible server on this port by default (LM Studio: http://localhost:1234/v1).
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b") #Small local model, run with Ollama.

TOP_K = 5 #Number of features given to the LLM. More than that and the text becomes hard to read.

#Plain names for the features, so the LLM (and the reader) does not see column names such as "education-num".
FEATURE_NAMES = {
    "education-num": "years of education",
    "capital-gain": "capital gain",
    "capital-loss": "capital loss",
    "hours-per-week": "hours worked per week",
    "workclass": "type of employer",
    "marital-status": "marital status",
    "occupation": "occupation",
    "relationship": "role in the household",
    "race": "race",
    "sex": "sex",
    "native-country": "country of origin",
    "age_bin": "age group",
}

SYSTEM_PROMPT = (
    "You explain the decisions of a machine learning model to a person with no technical background. "
    "The model predicts whether a person earns more than 50K dollars per year. "
    "You are given the prediction and the features that influenced it the most, with the direction of their influence. "
    "Write one short paragraph (at most 120 words) in plain English. "
    "Only use the facts you are given: do not invent features, values or reasons. "
    "Mention the most important features first, say whether each one pushed towards or away from earning more than 50K, "
    "and end with one sentence about how confident the model is. Do not use the words log-odds, coefficient or feature. "
    "This explains what the model relies on, not causes: never say that changing a characteristic would change the income."
)


def readable_value(feature, value):
    """
    Return a human readable version of a feature value.
    """
    if feature == "age_bin":
        return f"{AGE_THRESHOLD} or older" if value == 1 else f"under {AGE_THRESHOLD}"
    return str(value)

def format_confidence(explanation):
    """
    Confidence of the model in its prediction, as text. Above 99% we do not round to "100%", the model is never certain.
    """
    confidence = max(explanation["probability"], 1 - explanation["probability"])
    return "more than 99%" if confidence > 0.99 else f"{confidence:.0%}"

def explain_instance(clf, X_background, x):
    """
    Local explanation of one prediction of the logistic regression pipeline.
    Since the model is linear in the transformed space, the contribution of each column to the log-odds is
    coef * (x - mean of the background), which is exactly the SHAP value of a linear model (assuming independent features).
    The contributions of the one-hot columns are summed so we get one contribution per original feature.

    Parameters:
    - clf: trained Pipeline (preprocessor + LogisticRegression), as returned by train_model
    - X_background: pandas DataFrame, data used as the reference (usually the training set)
    - x: pandas DataFrame with one row, the instance to explain

    Returns:
    - explanation: dict with the prediction, the probabilities and the contribution of every feature
    """
    prep, model = clf.named_steps["prep"], clf.named_steps["model"]
    coef = model.coef_[0]

    Xt_background = prep.transform(X_background)
    background_mean = np.asarray(Xt_background.mean(axis=0)).ravel()
    xt = prep.transform(x)
    xt = xt.toarray().ravel() if hasattr(xt, "toarray") else np.asarray(xt).ravel()

    column_contributions = coef * (xt - background_mean)
    # Column names look like "cat__sex_Male", we map each column back to its original feature ("sex").
    original_features = list(x.columns)
    contributions = {}
    for name, contribution in zip(prep.get_feature_names_out(), column_contributions):
        column = name.split("__", 1)[1]
        feature = next(f for f in original_features if column == f or column.startswith(f + "_"))
        contributions[feature] = contributions.get(feature, 0.0) + contribution

    base_logit = model.intercept_[0] + coef @ background_mean
    logit = base_logit + sum(contributions.values()) #Equal to the decision function of the model (property of SHAP values).
    proba = 1 / (1 + np.exp(-logit))

    features = sorted(
        ({"feature": f, "value": readable_value(f, x.iloc[0][f]), "contribution": c} for f, c in contributions.items()),
        key=lambda d: abs(d["contribution"]), reverse=True,
    )
    return {
        "prediction": int(proba >= 0.5),
        "probability": float(proba), #Probability of income > 50K
        "base_probability": float(1 / (1 + np.exp(-base_logit))), #Probability for an "average" person of the background
        "features": features,
    }

def build_prompt(explanation, top_k=TOP_K, true_label=None):
    """
    Turn an explanation into the facts given to the LLM.

    Parameters:
    - explanation: dict, returned by explain_instance
    - (opt) top_k: int, number of features to give to the LLM
    - (opt) true_label: int, real income of the person, if we want the LLM to comment on a mistake

    Returns:
    - prompt: str, user message for the LLM
    """
    pred = "more than 50K" if explanation["prediction"] == 1 else "50K or less"
    lines = [
        f"Prediction: this person earns {pred} per year.",
        f"Confidence of the model: {format_confidence(explanation)}.",
        f"For comparison, an average person gets a {explanation['base_probability']:.0%} chance of earning more than 50K.",
        "Most influential characteristics, from most to least important:",
    ]
    for f in explanation["features"][:top_k]:
        direction = "towards more than 50K" if f["contribution"] > 0 else "towards 50K or less"
        strength = "strongly" if abs(f["contribution"]) > 1 else "moderately" if abs(f["contribution"]) > 0.3 else "slightly"
        lines.append(f"- {FEATURE_NAMES[f['feature']]} = {f['value']}: pushes {strength} {direction}.")
    if true_label is not None and true_label != explanation["prediction"]:
        real = "more than 50K" if true_label == 1 else "50K or less"
        lines.append(f"Note: in reality this person earns {real}, so the model is wrong. Say it in the paragraph.")
    return "\n".join(lines)

def template_explanation(explanation, top_k=TOP_K, true_label=None):
    """
    Deterministic text explanation, used when the LLM is not available (and as a baseline to compare with the LLM).
    """
    pred = "more than 50K" if explanation["prediction"] == 1 else "50K or less"
    up = [f"{FEATURE_NAMES[f['feature']]} ({f['value']})" for f in explanation["features"][:top_k] if f["contribution"] > 0]
    down = [f"{FEATURE_NAMES[f['feature']]} ({f['value']})" for f in explanation["features"][:top_k] if f["contribution"] <= 0]
    text = f"The model predicts that this person earns {pred} per year, with {format_confidence(explanation)} confidence."
    if up:
        text += f" What pushed the prediction towards a higher income: {', '.join(up)}."
    if down:
        text += f" What pushed it towards a lower income: {', '.join(down)}."
    if true_label is not None and true_label != explanation["prediction"]:
        text += " In reality, this prediction is wrong."
    return text

def ask_llm(prompt, url=LLM_URL, model=LLM_MODEL, timeout=120):
    """
    Send the prompt to a local LLM through the OpenAI-compatible chat completions API (Ollama or LM Studio).

    Returns:
    - text: str, answer of the LLM
    """
    if model is None:
        with urllib.request.urlopen(f"{url}/models", timeout=timeout) as response:
            model = json.load(response)["data"][0]["id"]

    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "temperature": 0.2, #Low temperature so the LLM sticks to the facts.
    }
    request = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()

def check_faithfulness(text, explanation, top_k=3):
    """
    Simple check that the LLM did not forget the most important features.
    A feature counts as mentioned if the text contains its name or its value (e.g. "married" for marital status).

    Returns:
    - missing: list of str, top features that are not mentioned in the text
    """
    text = text.lower()
    missing = []
    for f in explanation["features"][:top_k]:
        words = [FEATURE_NAMES[f["feature"]].split()[0], f["feature"], f["value"].lower().split("-")[0]]
        if not any(w in text for w in words):
            missing.append(FEATURE_NAMES[f["feature"]])
    return missing

def explain_in_natural_language(clf, X_background, x, true_label=None, use_llm=True):
    """
    Full natural language interface: explanation -> prompt -> LLM -> text.
    Raises an error if the LLM (Ollama) cannot be reached, the template is only used if use_llm=False.

    Returns:
    - text: str, natural language explanation
    - explanation: dict, the underlying explanation (to compare with the text)
    - source: str, "llm" or "template"
    """
    explanation = explain_instance(clf, X_background, x)
    if not use_llm:
        return template_explanation(explanation, true_label=true_label), explanation, "template"
    try:
        return ask_llm(build_prompt(explanation, true_label=true_label)), explanation, "llm"
    except urllib.error.HTTPError as e: #Ollama is running but answered with an error (e.g. 404 when the model is not pulled).
        raise RuntimeError(f"Ollama answered with an error ({e}). Is the model available? Run: ollama pull {LLM_MODEL}") from e
    except (urllib.error.URLError, OSError) as e: #Nothing is listening on LLM_URL.
        raise RuntimeError(f"Ollama is not reachable at {LLM_URL} ({e}). Install it from https://ollama.com, "
                           f"start it with: ollama serve, and pull the model with: ollama pull {LLM_MODEL}") from e

def find_confident_wrong(clf, X, y, threshold=0.9):
    """
    Find the instances where the model is wrong with a confidence above the threshold.

    Returns:
    - wrong: pandas DataFrame, indices of X with the confidence and the true label, most confident first
    """
    proba = clf.predict_proba(X)[:, 1]
    confidence = np.maximum(proba, 1 - proba)
    pred = (proba >= 0.5).astype(int)
    mask = (pred != y.to_numpy()) & (confidence >= threshold)
    wrong = pd.DataFrame({"confidence": confidence[mask], "true_label": y.to_numpy()[mask]}, index=X.index[mask])
    return wrong.sort_values("confidence", ascending=False)

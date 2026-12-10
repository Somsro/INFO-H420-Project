from pathlib import Path
import atexit
import sys

from src.pipeline_elements.pipeline import *
from src.pipeline_elements.fairness import *
from src.pipeline_elements.privacy import *
from src.pipeline_elements.explainablity import *
from src.pipeline_elements.explainability_llm import *

# Save all printed text and generated plots under results/
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


class _Tee:
    """Write to multiple streams (console + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


_log_file = open(RESULTS_DIR / "run_log.txt", "w", encoding="utf-8")
sys.stdout = _Tee(sys.__stdout__, _log_file)


def _restore_stdout():
    sys.stdout = sys.__stdout__
    if not _log_file.closed:
        _log_file.close()


atexit.register(_restore_stdout)

df = load_data("data/adult.csv")
X_train, X_val, X_test, y_train, y_val, y_test = split_data_60_20_20(df)


print(f"Best age threshold: {AGE_THRESHOLD}")
print("\n")




"""
Question 1
"""
print("\n-----------------------------------------\nQuestion 1:")
print("Building classifier and predicting on the test set...")
classifier = train_model(X_train, y_train)
y_pred = predict(classifier, X_test)
print("Done.\n")
print("Evaluation of the classifier on the test set:")
evaluate(y_test, y_pred, to_print=True)


"""
Question 3
"""
print("\n-----------------------------------------\nQuestion 3:")
print("Evaluation of the fairness metric on the classifier :")
evaluate_fairness(y_test, y_pred, X_test[SENSITIVE], to_print=True)

print("Building fair classifier and predicting on the test set...")
Xt_test, fair_classifier = fair_train_transform(X_train, y_train, X_test)
y_pred_fair = fair_predict(fair_classifier, Xt_test)
print("Done.\n")
print("Evaluation of the fairness metric on the fair classifier :")
evaluate_fairness(y_test, y_pred_fair, X_test[SENSITIVE], to_print=True)
print("Evaluation of the fair classifier on the test set:")
evaluate(y_test, y_pred_fair, to_print=True)


"""
Question 4
"""
print("\n-----------------------------------------\nQuestion 4:")
print("Computing the crosstab of the original dataset...")
original_crosstab = compute_crosstab(df)
print(original_crosstab)

"""
for eps in [0.1, 0.5, 1.0, 2.0]:
    # We do not specify a rng so that we are not biased by an unlucky random seed. (but it will make the results not reproducible so the report will differ)
    crosstabs = []
    errors = []
    estimations_errors = []
    for n in range(10): # We do 10 runs to reduce the variance of the results.
        private_dataset = create_private_dataset(df, eps=eps)
        private_crosstab = compute_crosstab(private_dataset)
        crosstabs.append(private_crosstab)
        error = abs(original_crosstab - private_crosstab)
        errors.append(error)
        estimated_crosstab = estimate_original_crosstab(private_dataset, eps=eps) # Get the estimated value of the crosstab
        estimations_errors.append(abs(original_crosstab - estimated_crosstab))
    print(f"\nEPS {eps} DONE:")
    print(f"\nAverage private crosstabs for eps {eps}:")
    print(sum(crosstabs)/len(crosstabs))
    print(f"\nAverage error for eps {eps}:")
    print(sum(errors)/len(errors))
    print(f"\nAverage estimation error for eps {eps}:")
    print(sum(estimations_errors)/len(estimations_errors))

#(See the effect of epsilon in the readme)
"""

#Arbitrary choice of epsilon for the rest of the project
eps = 1.0
rng = np.random.default_rng(CUTTING_SEED) # We set the rng to a fixed seed so that theses results are reproducible.




print("Computing the crosstab of the private dataset...")
private_dataset = create_private_dataset(df, eps=eps, rng=rng)
print(compute_crosstab(private_dataset))
X_train_private, X_val_private, X_test_private, y_train_private, y_val_private, y_test_private = split_data_60_20_20(private_dataset)
print("Training a private classifier on the private dataset and predicting on the private test set...")
private_classifier = train_model(X_train_private, y_train_private)
y_pred_private = predict(private_classifier, X_test_private)
print("Done.\n")
print("Evaluation of the private classifier on the private test set...")
evaluate(y_test_private, y_pred_private, to_print=True)
print("Done.\n")
print("Evaluation of the private classifier on the original test set...")
y_pred = predict(private_classifier, X_test)
evaluate(y_test, y_pred, to_print=True)


"""
Question 5
"""


print("\n-----------------------------------------\nQuestion 5:")
print("Building private+fair classifier and predicting on the private test set...")
Xt_test_private, private_fair_classifier = fair_train_transform(X_train_private, y_train_private, X_test_private)
y_pred_private_fair = fair_predict(private_fair_classifier, Xt_test_private)
print("Done.\n")
print("Evaluation of the fairness metric on the private+fair classifier (using the original test set):")
evaluate_fairness(y_test, y_pred_private_fair, X_test[SENSITIVE], to_print=True)
print("Evaluation of the fairness metric on the fair classifier (using the original test set):")
evaluate_fairness(y_test, y_pred_fair, X_test[SENSITIVE], to_print=True)


"""
Question 6
"""

print("\n-----------------------------------------\nQuestion 6:")
print("Studying explainability of the private classifier...")
# X_test has the real Age/Sex values; alignment is also validated inside the study helper.
Q6_DIR = RESULTS_DIR / "question6"
study_private_classifier_explainability(
    private_classifier=private_classifier,
    X_train_private=X_train_private,
    y_train_private=y_train_private,
    X_test_private=X_test_private,
    y_test_private=y_test_private,
    X_test_real=X_test,
    y_test_real=y_test,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    top_k=5,
    show_plots=False,  # plots are saved under plots_dir; set True to open interactive windows
    plots_dir=PLOTS_DIR,
    results_dir=Q6_DIR,
    to_print=True,
)
print("Done.\n")
print(f"Results saved to: {RESULTS_DIR.resolve()}")
print(f"  - text log: {RESULTS_DIR / 'run_log.txt'}")
print(f"  - plots:    {PLOTS_DIR}")
print(f"  - question6 tables: {Q6_DIR}")

"""
Question 7
"""
print("\n-----------------------------------------\nQuestion 7:")
# We explain the private classifier (the one studied in question 6), with the private training set as reference.
# Question 7 uses TreeSHAP in log-odds space (see explainability_llm.explain_instance); it does not
# consume auditor-only original Sex/Age values from the Question 6 restoration study.
wrong = find_confident_wrong(private_classifier, X_test_private, y_test_private)
print(f"{len(wrong)} instances of the private test set are wrong with a confidence >= 90%.")

# Pick a verified correct prediction (index[0] is not guaranteed to be correct).
_y_pred_private = predict(private_classifier, X_test_private)
_correct_mask = _y_pred_private == y_test_private.to_numpy()
if not _correct_mask.any():
    raise RuntimeError("No correctly classified private-test instance available for Question 7.")
correct_idx = X_test_private.index[_correct_mask][0]

examples = {
    "Correct prediction": correct_idx,
    "Confident but wrong prediction": wrong.index[0],
}
for title, idx in examples.items():
    x = X_test_private.loc[[idx]]
    text, explanation, source = explain_in_natural_language(
        private_classifier, X_train_private, x, true_label=y_test_private.loc[idx]
    )
    print(f"\n{title} (person {idx}):")
    print("Raw explanation (feature, value, contribution to the log-odds):")
    for f in explanation["features"][:TOP_K]:
        print(f"  {f['feature']:<15} {f['value']:<25} {f['contribution']:+.3f}")
    print(f"Natural language explanation ({source}):\n{text}")
    missing = check_faithfulness(text, explanation)
    if missing:
        print(f"Warning: the explanation does not mention {missing}")

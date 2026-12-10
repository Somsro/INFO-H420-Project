# INFO-H420-Project
Data found at : https://archive.ics.uci.edu/dataset/2/adult



# How to run the project
## Natural-language explanations (Ollama)

Question 7 sends explanations to a local Ollama server at `http://localhost:11434/v1`. The Python package installed with `pip install ollama` is only a client library; it does not install the Ollama application or start the server.

On Windows:

1. Install the Ollama application from [ollama.com/download](https://ollama.com/download).
2. Restart the terminal (and VS Code, if needed), then check that `ollama --version` works.
3. Download the default model: `ollama pull llama3.2:3b`.
4. Start the Ollama application. If its server is not already running, start it from PowerShell with `ollama serve`.
5. Run the project again with `python main.py`.



The age threshold was found by running the function seek_best_age_threshold() in pipeline.py. It returns 37, which will be used during all the project. (it was found by testing thresholds from 20 to 70 and selecting the one that gave the highest F1 score on the validation set).

The classifier was trained using XGBoost. The results are : accuracy = 0.865, F1 score = 0.684.


Fairness metric chosen : Equal opportunity. Was done so the model aims to have equal true positive rates for both (age, sex) groups. Demographic parity was not chosen because it would hide the inequalities in the society between men and women. 
Chosing equal opportunity might reduce the accuracy and f1 scores of the model since there is not a lot of data for the minority groups (female and age >= 37) so the TPR can be unstable. However, on the contrary of demographic parity, choosing equal opportunity does not affect the accuracy of the model concerning predictions for an income of less than 50K. 
The fair classifier was trained using the ExponentiatedGradient algorithm. Then, the evaluation of the classifier and the fair classifier was done using the MetricFrame class from the fairlearn library. 

The results are shown below.
- The biggest equal-opportunity gap decreases by about 60% relatively, from 0.209 to 0.084. 
- Accuracy drops by 0.0068 (0.68 percentage points), and F1 drops by 0.0198 (about 2.9% relatively).  

This shows the trade-off between fairness and accuracy.


## Equal opportunity : TPR par groupe

| Group | Classifier | Fair classifier | Difference |
|---|---|---|---|
| Woman, Young (`age_bin=0`) | 0,444 | 0,514 | +0,070 |
| Woman, Old (`age_bin=1`) | 0,515 | 0,546 | +0,031 |
| Man, Young (`age_bin=0`) | 0,552 | 0,597 | +0,045 |
| Man, Old (`age_bin=1`) | 0,653 | 0,592 | −0,061 |
| **Biggest gap** | **0,209** | **0,084** | **−0,125** |

## Fairness metrics

| Metric | Classifier | Fair classifier | Difference |
|---|---|---|---|
| Accuracy | 0,865 | 0,858 | −0,007 |
| F1 score | 0,684 | 0,664 | −0,020 |

## Privacy metrics
### Cross tab of the original dataset
Using the crosstab() method from pandas, we can see the distribution of the sensitive attributes (sex and age). They are shown bellow.
| sex    | age = 0 | age = 1 | Total  |
|--------|------------:|------------:|-------:|
| Female |       5 841 |       4 930 | 10 771 |
| Male   |       9 982 |      11 808 | 21 790 |
| **Total** |  15 823  |      16 738 | 32 561 |

As seen in the course, we can use the sequential composition which explains the choice of eps/2 for each of the sensitive attributes (sex and age).

The probability of noise depending on the epsilon value, as well as the estimation results averaged over 10 runs (explaining the float values), is shown below.

Probability of keeping the truth = 1/(1+exp(-ε/2))
| Total ε | ε per attribute | Probability of keeping the truth | Probability of flipping |
|---:|---:|---:|---:|
| 0.1 | 0.05 | 51.25% | 48.75% |
| 0.5 | 0.25 | 56.22% | 43.78% |
| 1.0 | 0.50 | 62.25% | 37.75% |
| 2.0 | 1.00 | 73.11% | 26.89% |

### Average private crosstabs compared with the original

| ε | Sex | Original (age_bin 0) | Private average (age_bin 0) | Original (age_bin 1) | Private average (age_bin 1) |
|---:|---|---:|---:|---:|---:|
| 0.1 | Female | 5841 | 8082.2 | 4930 | 8079.6 |
| 0.1 | Male | 9982 | 8203.5 | 11808 | 8195.7 |
| 0.5 | Female | 5841 | 7808.3 | 4930 | 7805.8 |
| 0.5 | Male | 9982 | 8429.4 | 11808 | 8517.5 |
| 1.0 | Female | 5841 | 7434.6 | 4930 | 7486.8 |
| 1.0 | Male | 9982 | 8717.1 | 11808 | 8922.5 |
| 2.0 | Female | 5841 | 6909.8 | 4930 | 6829.4 |
| 2.0 | Male | 9982 | 9178.3 | 11808 | 9643.5 |

### Average absolute error between the original and private crosstabs

| ε | Sex | age_bin 0 | age_bin 1 |
|---:|---|---:|---:|
| 0.1 | Female | 2241.2 | 3149.6 |
| 0.1 | Male | 1778.5 | 3612.3 |
| 0.5 | Female | 1967.3 | 2875.8 |
| 0.5 | Male | 1552.6 | 3290.5 |
| 1.0 | Female | 1593.6 | 2556.8 |
| 1.0 | Male | 1264.9 | 2885.5 |
| 2.0 | Female | 1068.8 | 1899.4 |
| 2.0 | Male | 803.7 | 2164.5 |

### Average estimation error

| ε | Sex | age_bin 0 | age_bin 1 |
|---:|---|---:|---:|
| 0.1 | Female | 79367.309146 | 79320.969989 |
| 0.1 | Male | 80046.541618 | 79692.528320 |
| 0.5 | Female | 2146.639178 | 2130.907581 |
| 0.5 | Male | 2025.130263 | 2055.490828 |
| 1.0 | Female | 540.352544 | 673.359452 |
| 1.0 | Male | 454.789776 | 537.262867 |
| 2.0 | Female | 215.895192 | 175.585182 |
| 2.0 | Male | 184.655381 | 161.187445 |

### Private classifier results
As arbitrary choice, we will use the epsilon value of 1.0 for the rest of the project.

The private classifier was evaluated on the private test set and achieved an accuracy of 86.00% and an F1 score of 0.668 (split 60/20/20 on the private dataset). Compared with 86.46% and 0.684 for the original classifier, accuracy decreased by 0.46 percentage points. The raw F1 scores differ by about 0.017.  
Privacy therefore had a very small impact on model performance.

The private classifier was also evaluated on the original test set and achieved an accuracy of 85.89% and an F1 score of 0.666. Compared with the original classifier, accuracy decreased by 0.57 percentage points and F1 by 0.018. This allows us to conclude that the private classifier is very close to the original classifier in terms of accuracy and F1 score.
Overall, the privacy had a very small impact on the performance of the model.

For the rest of the project, the private dataset will be used for the evaluation.

## Comparaison of the private+fair classifier with the fair classifier

| Classifier | Female, age_bin = 0 | Female, age_bin = 1 | Male, age_bin = 0 | Male, age_bin = 1 | Biggest gap |
|---|---:|---:|---:|---:|---:|
| Fair classifier | 0.514 | 0.546 | 0.597 | 0.592 | **0.084** |
| Private+fair classifier | 0.514 | 0.485 | 0.597 | 0.599 | **0.115** |

The class that got the most affected by the privacy is the female, age_bin = 1 class (woman above the age threshold specified at the beginning). The fair classifier had a TPR of 54.6% meanwhile the private+fair classifier had a TPR of 48.5%. This makes sense since this class is the one with the least number of samples (~4900 individuals) in the dataset. So bringing noice to theses samples has a bigger impact on the model. On the contrary, the TPR of male, age_bin = 0 stayed at 59.7%.  
The biggest gap between the 4 TPR's increased from 8.4% to 11.5% which shows that the privacy had a negative impact on the fairness of the model.

## Explainability results (Question 6)

At a confidence threshold of 0.9, the private classifier made five incorrect high-confidence predictions. All five were true `>50K` cases predicted as `<=50K`. SHAP and LIME explanations highlighted features such as zero capital gain, never-married status, hours worked, and education; the leading contributions varied by instance.

DiCE generated three counterfactuals for each instance while keeping `sex` and `age_bin` fixed. All three counterfactuals flipped the prediction for each of the five instances. In a separate check, four of the five instances had noisy `sex` and/or `age_bin`, but restoring the original sensitive values corrected none of the predictions (0/5).


## Explainability and LLMs (question 7)
### Explainability method : SHAP
We chose SHAP (feature attributions based on Shapley values). Since the classifier is a logistic regression, we use the closed form of LinearSHAP seen in the course : φᵢ = wᵢ(xᵢ − E[Xᵢ]), computed in the transformed space (after scaling and one-hot encoding). The contributions of the one-hot columns are then summed to get one value per original feature (e.g. all the `occupation_*` columns become `occupation`). The background used for E[X] is the (private) training set, which corresponds to interventional SHAP.

Why SHAP and not another method :
- It is exact for a linear model (no sampling, no approximation, no extra library), whereas LIME would only approximate a model that is already linear.
- Local accuracy : base value + Σ φᵢ = output of the model (in log-odds). So the facts given to the LLM are exactly what the model computed, and the text can be checked against them.
- A signed value per feature is easy to turn into sentences ("pushes towards more than 50K").
- It allows to explain wrong predictions, which links with question 6.

Caveats (from the course) : SHAP explains what the model relies on, not causality, and the values depend on the background data (here the private training set, with noisy age and sex).

### Natural language interface
The code is in `explainability_llm.py`. The pipeline is : explanation → prompt → local LLM → text.
- The LLM is `llama3.2:3b` (3.2B parameters, Q4 quantization) running locally with Ollama, called through its OpenAI-compatible API (`http://localhost:11434/v1`). LM Studio can be used instead by setting the `LLM_URL` and `LLM_MODEL` environment variables.
- The prompt contains the prediction, the confidence, the probability for an average person, and the 5 most important features with their value, direction and a strength ("slightly" if |φ| ≤ 0.3, "moderately" if ≤ 1, "strongly" otherwise). The log-odds values are not given to the LLM : small models handle numbers badly and log-odds mean nothing to a non-technical reader.
- The system prompt asks for one short paragraph in plain English, to only use the given facts, and to never present the explanation as causal. The temperature is 0.2 so the LLM sticks to the facts.
- If Ollama is not running or the model is not pulled, an error is raised with the command to fix it (a template explanation is only used if `use_llm=False`).
- A simple faithfulness check verifies that the 3 most important features are mentioned in the text.

### Results
We explain the private classifier on two instances of the private test set : a correct prediction and a confident (≥ 90%) but wrong one (109 instances of the private test set are wrong with a confidence ≥ 90%).

**Correct prediction (person 15548)** : predicted ≤ 50K, confidence > 99%.

| Feature | Value | φ (log-odds) |
|---|---|---:|
| native-country | Dominican-Republic | −1.360 |
| marital-status | Married-spouse-absent | −1.027 |
| occupation | Handlers-cleaners | −0.717 |
| race | Other | −0.634 |
| education-num | 8 | −0.584 |

> The model predicts that this person earns 50K or less per year, with over 99% confidence in its prediction. The most influential factors in this decision are the person's country of origin, being from the Dominican Republic, and their marital status, being married with an absent spouse. These two factors push the prediction strongly towards 50K or less. Other characteristics, such as occupation, race, and education, also play a role, but to a lesser extent.

**Confident but wrong prediction (person 6433)** : predicted > 50K, confidence > 99%, really ≤ 50K.

| Feature | Value | φ (log-odds) |
|---|---|---:|
| capital-gain | 41310 | +13.764 |
| education-num | 1 | −2.549 |
| marital-status | Married-civ-spouse | +1.384 |
| occupation | Farming-fishing | −0.920 |
| native-country | Mexico | −0.912 |

> The model predicts that this person earns more than 50K per year, but surprisingly, they actually earn 50K or less. The model's confidence in this prediction is over 99%. The most influential factors in this prediction are capital gain, which strongly pushes towards earning more than 50K, and years of education, which strongly pushes towards earning 50K or less. Marital status and occupation also play a role, with being married and in a farming or fishing occupation moderately pushing towards earning 50K or less.

The wrong prediction is explained by a single very large capital gain (φ = +13.8), which outweighs everything else, including only 1 year of education. A linear model cannot "doubt" such an extreme value.

### Observations
- The first text is faithful to the explanation and easy to understand.
- The second text contains an error : it says that being married pushes "moderately towards 50K or less", whereas φ = +1.384 pushes strongly towards more than 50K. The LLM merged two features with opposite directions in one sentence. Our faithfulness check does not detect it, because it only checks that the features are mentioned, not their direction.
- So a small local LLM makes the explanation much easier to read, but it can distort it. The explanation should always be shown with the underlying values (or checked automatically), and the LLM should not be trusted alone. A bigger model or one sentence per feature would reduce this risk.
- The output of the LLM can change between runs (even with a low temperature), so the texts above can differ from a new run.
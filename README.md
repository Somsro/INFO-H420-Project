# INFO-H420-Project
Data found at : https://archive.ics.uci.edu/dataset/2/adult

The age threshold was found by running the function seek_best_age_threshold() in pipeline.py. It returns 39, which will be used during all the project. (it was found by testing thresholds from 20 to 70 and selecting the one that gave the highest F1 score on the validation set)

The classifier was trained using logistic regression. The results are : accuracy = 0.843, F1 score = 0.639.


Fairness metric chosen : Equal opportunity. Was done so the model aims to have equal true positive rates for both (age, sex) groups. Demographic parity was not chosen because it would hide the inequalities in the society between men and women. 
Chosing equal opportunity might reduce the accuracy and f1 scores of the model since there is not a lot of data for the minority groups (female and age >= 39) so the TPR can be unstable. However, on the contrary of demographic parity, choosing equal opportunity does not affect the accuracy of the model concerning predictions for an income of less than 50K. 
The fair classifier was trained using the ExponentiatedGradient algorithm. Then, the evaluation of the classifier and the fair classifier was done using the MetricFrame class from the fairlearn library. 

The results are shown below. We can see a notable difference (66%) in the fairness metric (Equal opportunity) between the classifier and the fair classifier. The accuracy descreased by 2% and the F1 score decreased by 9%. This shows the trade-off between fairness and accuracy.


## Equal opportunity : TPR par groupe

| Group | Classifier | Fair classifier | Difference |
|---|---|---|---|
| Woman, Young (`age_bin=0`) | 0,442 | 0,477 | +0,035 |
| Woman, Old (`age_bin=1`) | 0,470 | 0,503 | +0,034 |
| Man, Young (`age_bin=0`) | 0,501 | 0,545 | +0,044 |
| Man, Old (`age_bin=1`) | 0,640 | 0,496 | −0,144 |
| **Biggest gap** | **0,198** | **0,068** | **−0,130** |

## Fairness metrics

| Metric | Classifier | Fair classifier | Difference |
|---|---|---|---|
| Accuracy | 0,843 | 0,825 | −0,018 |
| F1 score | 0,639 | 0,583 | −0,056 |

## Privacy metrics
### Cross tab of the original dataset
Using the crosstab() method from pandas, we can see the distribution of the sensitive attributes (sex and age). They are shown bellow.
| sex    | age = 0 | age = 1 | Total  |
|--------|------------:|------------:|-------:|
| Female |       6 306 |       4 465 | 10 771 |
| Male   |      11 202 |      10 588 | 21 790 |
| **Total** |  17 508  |      15 053 | 32 561 |

as seen in the course, we can use the sequential composition which explains the choice of eps/2 for each of the sensitive attributes (sex and age).

the probability of a noise depending on the epsilon value as well as the results of estimation (averaged over 10 runs, explaining the float values) for each epsilon value is shown below.

| Total ε | ε per attribute | Probability of keeping the truth | Probability of flipping |
|---:|---:|---:|---:|
| 0.1 | 0.05 | 51.25% | 48.75% |
| 0.5 | 0.25 | 56.22% | 43.78% |
| 1.0 | 0.50 | 62.25% | 37.75% |
| 2.0 | 1.00 | 73.11% | 26.89% |

### Average private crosstabs compared with the original

| ε | Sex | Original (age_bin 0) | Private average (age_bin 0) | Original (age_bin 1) | Private average (age_bin 1) |
|---:|---|---:|---:|---:|---:|
| 0.1 | Female | 6306 | 8138.6 | 4465 | 8083.7 |
| 0.1 | Male | 11202 | 8177.9 | 10588 | 8160.8 |
| 0.5 | Female | 6306 | 7850.2 | 4465 | 7788.8 |
| 0.5 | Male | 11202 | 8535.2 | 10588 | 8386.8 |
| 1.0 | Female | 6306 | 7622.0 | 4465 | 7318.6 |
| 1.0 | Male | 11202 | 8984.5 | 10588 | 8635.9 |
| 2.0 | Female | 6306 | 7221.7 | 4465 | 6522.9 |
| 2.0 | Male | 11202 | 9601.4 | 10588 | 9215.0 |

### Average difference between the original and private crosstabs

| ε | Sex | age_bin 0 | age_bin 1 |
|---:|---|---:|---:|
| 0.1 | Female | 1832.6 | 3618.7 |
| 0.1 | Male | 3024.1 | 2427.2 |
| 0.5 | Female | 1544.2 | 3323.8 |
| 0.5 | Male | 2666.8 | 2201.2 |
| 1.0 | Female | 1316.0 | 2853.6 |
| 1.0 | Male | 2217.5 | 1952.1 |
| 2.0 | Female | 915.7 | 2057.9 |
| 2.0 | Male | 1600.6 | 1373.0 |

### Average estimation error

| ε | Sex | age_bin 0 | age_bin 1 |
|---:|---|---:|---:|
| 0.1 | Female | 65198.102562 | 65096.410887 |
| 0.1 | Male | 66835.892550 | 66734.200875 |
| 0.5 | Female | 1744.985852 | 2080.638774 |
| 0.5 | Male | 1709.448147 | 1850.133330 |
| 1.0 | Female | 865.313189 | 969.542169 |
| 1.0 | Male | 855.585083 | 959.814063 |
| 2.0 | Female | 179.047270 | 156.442630 |
| 2.0 | Male | 226.153124 | 188.034428 |

### Private classifier results
As arbitrary choice, we will use the epsilon value of 1.0 for the rest of the project.

The private classifier was evaluated on the private test set and achieved an accuracy of 84,11% and a F1 score of 0.631 on the private test set (split 60/20/20 on the private dataset). Compared with 84.34% and 0.639 for the original classifier, we can see that the accuracy decreased by 0.23% and the F1 score decreased by 0.008 so the privacy had a very small impact on the performance of the model.

The private classifier was also evaluated on the original test set and achieved an accuracy of 84.23% and a F1 score of 0.638. A decrease of 0.11% for the accuracy and 0.001 for the F1 score compared with the original classifier. This allows us to conclude that the private classifier is very close to the original classifier in terms of accuracy and F1 score. 
Overall, the privacy had a very small impact on the performance of the model.

For the rest of the project, the private dataset will be used for the evaluation.

## Comparaison of the private+fair classifier with the fair classifier

| Classifier | Female, age_bin = 0 | Female, age_bin = 1 | Male, age_bin = 0 | Male, age_bin = 1 | Biggest gap |
|---|---:|---:|---:|---:|---:|
| Fair classifier | 0.477 | 0.503 | 0.545 | 0.496 | **0.068** |
| Private+fair classifier | 0.512 | 0.436 | 0.584 | 0.573 | **0.148** |

The class that got the most affected by the privacy is the female, age_bin = 1 class (woman above the age threshold specified at the beginning). The fair classifier had a TPR of 50.3% meanwhile the private+fair classifier had a TPR of 43.6%. This makes sense since this class is the one with the least number of samples (~4500 individuals) in the dataset. So bringing noice to theses samples has a bigger impact on the model. On the contrary, the TPR of the largest class (male, age_bin = 0) increased from 54.5% to 58.4%.  
The biggest gap between the 4 TPR's doubled from 6.8% to 14.8% which shows that the privacy had a negative impact on the fairness of the model.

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

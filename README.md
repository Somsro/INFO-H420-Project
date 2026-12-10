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


# Project results

## 1. Classification & Age threshold
The age threshold was found by running the function seek_best_age_threshold() in pipeline.py. It returns 37, which will be used during all the project.
`seek_best_age_threshold` returns the age threshold by testing thresholds from 20 to 70 and selecting the one that gives the highest F1 score on the validation set.

The classifier was trained using XGBoost.  
Indeed, since XGBoost is a tree-based model, it can handle non-linearities and interactions between features so it is designed for binary classification.  
For example, martial-status, capital-gain and education-num might have non-linear effects on the income. So a linear model would have a difficult time predicting their income.

The results are : 
- Accuracy = 0.865
- F1 score = 0.684


## 2. Sustainability

### Methodology & Assumptions

The Software Carbon Intensity (SCI) is evaluated using the Green Software Foundation (GSF) formula:

$$\text{SCI} = \frac{(E \cdot I) + M}{R}$$

* **Energy & Duration Measurement (`CodeCarbon`):** Both training and test inference were averaged over **$N = 100$ loops**.The measurements of E (energy consumption) and of duration were taken with the CodeCarbon library in Python on a laptop with Windows 11.
* **System Boundaries & Functional Units ($R$):**
  * **Provider boundary (Training):** $R = 1\text{ training run}$, reflecting the cost borne by the model provider to produce an updated classifier.
  * **Consumer boundary (Inference):** $R = 1\,000\text{ predictions}$ ($R = 9.769$ units on the 9,769-row test set), normalizing per-query serving impact.
* **Carbon Intensity ($I$):** Set to **$160\ \text{gCO}_2\text{eq/kWh}$** for the baseline, corresponding to Belgium's annual grid average (130–185 $\text{gCO}_2\text{eq/kWh}$).
* **Embodied Emissions ($M$):** Modeled in Python as $M = \text{TE} \times \frac{t}{\text{Lifespan}} \times \text{Share}$, assuming a laptop with **$\text{TE} = 300\ \text{kgCO}_2\text{eq}$** total embodied emissions over a **5 year lifespan** ($157\,788\,000\text{ s}$) and a **resource share of 1** (since `n_jobs=-1` saturates all CPU cores).

### Baseline SCI Results (Python / CodeCarbon)

| Boundary | Functional Unit ($R$) | Mean Energy $E$ (kWh) | Mean Duration $t$ (s) | Operational ($E \cdot I$) | Embodied ($M$) | SCI Score ($\text{gCO}_2\text{eq} / R$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Provider (Training)** | 1 training run | $1.7328 \times 10^{-6}$ | 0.3256 | $2.77 \times 10^{-4}$ | $6.19 \times 10^{-4}$ | **$8.9624 \times 10^{-4}$** |
| **Consumer (Inference)** | 1,000 predictions | $2.8098 \times 10^{-7}$ | 0.0551 | $4.50 \times 10^{-5}$ | $1.05 \times 10^{-4}$ | **$1.5335 \times 10^{-5}$** |

Because training is fast and lightweight, hardware embodied emissions ($M$) account for **69.1%** of the baseline training SCI, while operational electricity ($E \cdot I$) represents **30.9%**.

### Carbon-Aware Simulation (GSF Impact Framework)

To ensure a standardized, reproducible audit, the Carbon-Aware simulation was executed via the GSF **Impact Framework** (`manifest.yaml` $\rightarrow$ `output.yaml`). Total measurements over the 100 training loops (`duration = 32.56 s`, `energy = 0.00017328 kWh`) were passed with `training-runs = 100`. *(Note: The built-in `SciEmbodied` v1.1.1 plugin uses a default hardware profile of $1\,000\ \text{kgCO}_2\text{eq}$ over 4 years, yielding $M = 2.58 \times 10^{-3}\ \text{gCO}_2\text{eq/run}$.)*

Five stylized grid profiles grounded in European grid ranges to test sensitivity across varying carbon intensities were simulated:

| Scenario | Grid Intensity $I$ ($\text{gCO}_2\text{eq/kWh}$) | Operational ($E \cdot I$ / run) | Embodied ($M$ / run) | SCI ($\text{gCO}_2\text{eq/run}$) | $\Delta$ vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Belgium - Average)** | 160 | $2.77 \times 10^{-4}$ | $2.58 \times 10^{-3}$ | **$2.8584 \times 10^{-3}$** | — |
| **Time Shift - Peak Demand (BE, 19:00)** | 280 | $4.85 \times 10^{-4}$ | $2.58 \times 10^{-3}$ | **$3.0664 \times 10^{-3}$** | **+7.3%** |
| **Time Shift - Off-Peak (BE, 13:00)** | 85 | $1.47 \times 10^{-4}$ | $2.58 \times 10^{-3}$ | **$2.7285 \times 10^{-3}$** | **-4.5%** |
| **Location Shift - Low-Carbon Cloud** | 30 | $5.20 \times 10^{-5}$ | $2.58 \times 10^{-3}$ | **$2.6332 \times 10^{-3}$** | **-7.9%** |
| **Location Shift - High-Carbon Grid** | 550 | $9.53 \times 10^{-4}$ | $2.58 \times 10^{-3}$ | **$3.5342 \times 10^{-3}$** | **+23.6%** |

### Discussion & Trade-offs

* **Diminishing returns due to embodied carbon:** Even when shifting to a very low-carbon grid ($30\ \text{gCO}_2\text{eq/kWh}$), total SCI drops by only **7.9%** under the Impact Framework profile (and **25.1%** under the laptop profile) because fixed hardware amortization ($M$) dominates short CPU-bound workloads. Conversely, running on a high carbon grid ($550\ \text{gCO}_2\text{eq/kWh}$) increases total impact by **23.6%**.
* **Temporal shifting trade-offs:** Delaying training from peak hours (19:00) to off-peak hours (13:00) cuts operational electricity emissions by **69.6%** ($\frac{4.85 \times 10^{-4} - 1.47 \times 10^{-4}}{4.85 \times 10^{-4}} = \frac{280 - 85}{280} \approx 69.6\%$) without infrastructure changes, corresponding to an **11.0%** reduction in total SCI ($3.0664 \times 10^{-3}$ vs. $2.7285 \times 10^{-3}\ \text{gCO}_2\text{eq}$). This introduces scheduling latency acceptable for periodic offline retraining, though unsuitable for real-time updates.
* **Spatial shifting trade-offs:** Migrating compute to low-carbon regions yields the largest operational reduction, but introduces **GDPR and data sovereignty constraints** (as *Adult* contains sensitive personal attributes such as age, sex, and income), regional cloud pricing differences, and network data-transfer overhead.
* **Training vs. inference scale:** While a single training run ($8.96 \times 10^{-4}\ \text{gCO}_2\text{eq}$) emits roughly **58.4×** more than 1,000 predictions ($1.53 \times 10^{-5}\ \text{gCO}_2\text{eq}$), continuous serving in production quickly becomes the dominant footprint once cumulative volume exceeds ~58,400 predictions.

## 3. Fairness
Fairness metric chosen is the Equal opportunity.  
This metric was chosen so that the model aims to have equal true positive rates for both (age, sex) groups. Demographic parity was not chosen because it would hide the inequalities in the society between men and women. 
Choosing equal opportunity might reduce the accuracy and f1 scores of the model since there is not a lot of data for the minority groups (female and age >= 37) so the TPR can be unstable. However, on the contrary of demographic parity, choosing equal opportunity does not affect the accuracy of the model concerning predictions for an income of less than 50K. 
The fair classifier was trained using the ExponentiatedGradient algorithm. Then, the evaluation of the classifier and the fair classifier was done using the MetricFrame class from the fairlearn library. 

The results and tables are shown below.
- The biggest equal-opportunity gap decreases by about 60% relatively, from 0.209 to 0.084. 
- Accuracy drops by 0.0068 (0.68 percentage points), and F1 drops by 0.0198 (about 2.9% relatively).  


### Equal opportunity : TPR per groupe

| Group | Classifier | Fair classifier | Difference |
|---|---|---|---|
| Woman, Young (`age_bin=0`) | 0,444 | 0,514 | +0,070 |
| Woman, Old (`age_bin=1`) | 0,515 | 0,546 | +0,031 |
| Man, Young (`age_bin=0`) | 0,552 | 0,597 | +0,045 |
| Man, Old (`age_bin=1`) | 0,653 | 0,592 | −0,061 |
| **Biggest gap** | **0,209** | **0,084** | **−0,125** |

### Fairness metrics

| Metric | Classifier | Fair classifier | Difference |
|---|---|---|---|
| Accuracy | 0,865 | 0,858 | −0,007 |
| F1 score | 0,684 | 0,664 | −0,020 |

This shows the trade-off between fairness and accuracy.

## 4. Privacy
### Cross tab of the original dataset
Using the crosstab() method from pandas, we can see the distribution of the sensitive attributes (sex and age). They are shown below.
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

### Private classifier performance
As arbitrary choice, we will use the epsilon value of 1.0 for the rest of the project.

The private classifier was evaluated on the private test set and achieved an accuracy of 86.00% and an F1 score of 0.668 (split 60/20/20 on the private dataset). Compared with 86.46% and 0.684 for the original classifier, accuracy decreased by 0.46 percentage points. The raw F1 scores differ by about 0.017.  
Privacy therefore had a very small impact on model performance.

The private classifier was also evaluated on the original test set and achieved an accuracy of 85.89% and an F1 score of 0.666. Compared with the original classifier, accuracy decreased by 0.57 percentage points and F1 by 0.018. This allows us to conclude that the private classifier is very close to the original classifier in terms of accuracy and F1 score.
Overall, the privacy had a very small impact on the performance of the model.

For the rest of the project, the private dataset will be used for the evaluation.

## 5. Privacy and fairness
Here is a table showing the TPR for each group for the fair classifier and the private+fair classifier.

| Classifier | Female, age_bin = 0 | Female, age_bin = 1 | Male, age_bin = 0 | Male, age_bin = 1 | Biggest gap |
|---|---:|---:|---:|---:|---:|
| Fair classifier | 0.514 | 0.546 | 0.597 | 0.592 | **0.084** |
| Private+fair classifier | 0.514 | 0.485 | 0.597 | 0.599 | **0.115** |

The class that got the most affected by the privacy is the female, age_bin = 1 class (woman above the age threshold specified at the beginning). The fair classifier had a TPR of 54.6% meanwhile the private+fair classifier had a TPR of 48.5%. This makes sense since this class is the one with the least number of samples (~4900 individuals) in the dataset. So bringing noise to theses samples has a bigger impact on the model. On the contrary, the TPR of male, age_bin = 0 stayed at 59.7%.  
The biggest gap between the 4 TPRs increased from 8.4% to 11.5% which shows that the privacy had a negative impact on the fairness of the model.

## 6. Explainability
TODO


## 7. Explainability and LLMs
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

## Free exploration (question 8)

For our free exploration (implemented in `q8_exploration.py`), we investigated three Responsible Data Science questions across the full UCI Adult dataset (48,842 instances fetched via `ucimlrepo`):
1. **Intersectional fairness** beyond the monitored `["sex", "age_bin"]` attributes.
2. **Preprocessing and thresholding bias** introduced by `"Unknown"` missing-value imputation and the choice of `AGE_THRESHOLD = 37`.
3. **Privacy–fairness–explainability interactions** across varying Local Differential Privacy (LDP) budgets ($\varepsilon \in \{0.5, 1.0, 2.0, 5.0\}$).

### 1. Intersectional fairness beyond `(sex, age_bin)`

While constraining `ExponentiatedGradient` with `TruePositiveRateParity` on `["sex", "age_bin"]` cuts the monitored Equal Opportunity (TPR) gap nearly in half—from **0.1518** down to **0.0813**—auditing unmonitored and intersectional subgroups shows that fairness does not automatically transfer:

| Evaluation slice | Baseline TPR gap | Fair classifier TPR gap | Change |
|---|---:|---:|---:|
| Monitored: `["sex", "age_bin"]` | 0.1518 | 0.0813 | −0.0705 |
| Unmonitored: `race` | 0.3155 | 0.3750 | +0.0595 |
| Intersectional: `(sex, race, age_bin)` ($n \ge 30$) | 0.3613 | 0.3000 | −0.0613 |

- **Unmonitored `race` disparity worsens:** Because `race` is not included in the fairness constraint, the TPR gap across racial groups increases from **0.3155** to **0.3750**. Specifically, `Black` TPR drops from **0.6154** to **0.5641**, `Asian-Pac-Islander` TPR drops from **0.6905** to **0.6190**, and `Amer-Indian-Eskimo` stays at **0.3750**.
- **Hidden intersectional gaps:** Slicing by `(sex, race, age_bin)` (for test groups with $n \ge 30$) leaves a **0.3000** TPR gap even after mitigation. For instance, `Female, Asian-Pac-Islander, age_bin = 1` remains at **0.5000** TPR (selection rate **0.1220**), and `Male, Black, age_bin = 1` drops from **0.6197** to **0.5211**, whereas `Female, Black, age_bin = 0` sits at **0.8000**.
- **Takeaway:** Auditing and mitigating bias solely on marginal protected attributes (`sex`, `age_bin`) can leave substantial disparities intact for unmonitored and intersectional minorities.

### 2. Preprocessing skew (`"Unknown"`) and thresholding trade-offs (`AGE_THRESHOLD = 37`)

#### Demographic skew in missing values (`"Unknown"`)
Replacing missing values (`?` / `NaN`) in `workclass`, `occupation`, and `native-country` with `"Unknown"` affects demographic groups unevenly:

| Group attribute | Subgroup | Count | Any `"Unknown"` | `workclass` unk. | `occupation` unk. | `native-country` unk. | `>50K` rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **Sex** | Female | 16,192 | 9.25% | 7.84% | 7.86% | 1.53% | 10.93% |
| **Sex** | Male | 32,650 | 6.50% | 4.68% | 4.70% | 1.87% | 30.38% |
| **Race** | White | 41,762 | 6.85% | 5.53% | 5.55% | 1.37% | 25.40% |
| **Race** | Amer-Indian-Eskimo | 470 | 7.45% | 7.45% | 7.45% | 0.00% | 11.70% |
| **Race** | Black | 4,685 | 9.75% | 6.96% | 7.02% | 2.82% | 12.08% |
| **Race** | Other | 406 | 13.05% | 7.64% | 7.64% | 5.91% | 12.32% |
| **Race** | Asian-Pac-Islander | 1,519 | 14.22% | 6.32% | 6.32% | 8.43% | 26.93% |
| **Age** | `age_bin = 0` (`< 37`) | 23,694 | 8.00% | 6.37% | 6.42% | 1.72% | 12.44% |
| **Age** | `age_bin = 1` (`>= 37`) | 25,148 | 6.86% | 5.13% | 5.13% | 1.79% | 34.75% |

- Missingness is **not Missing Completely at Random (MCAR)**: women have higher missingness than men (**9.25%** vs. **6.50%**), and `Asian-Pac-Islander` (**14.22%**) and `Other` (**13.05%**) have more than double the missingness rate of `White` (**6.85%**), largely driven by missing `native-country` (**8.43%** vs. **1.37%**).
- **Accuracy vs. F1 divergence on incomplete rows:** On the test set, rows with `"Unknown"` ($n = 713$) achieve higher raw accuracy (**0.9088** vs. **0.8704** on complete rows, $n = 9,056$) but a much lower F1 score (**0.6199** vs. **0.7156**). Because missing employment attributes strongly correlate with lower `>50K` prevalence, the classifier defaults more heavily to `<=50K` on incomplete records.

#### Age binarization threshold sweep
Sweeping `age_threshold` across `[25, 30, 35, 37, 40, 45, 50, 55, 60]` highlights how an F1-driven threshold affects group disparity:

| `age_threshold` | Test Accuracy | Test F1 | TPR gap `["sex", "age_bin"]` | TPR gap (`age_bin` only) |
|---:|---:|---:|---:|---:|
| 25 | 0.8715 | 0.7094 | 0.3609 | 0.2569 |
| 30 | 0.8713 | 0.7081 | 0.2926 | 0.2387 |
| 35 | 0.8735 | 0.7139 | 0.1527 | 0.1240 |
| **37 (chosen)** | **0.8732** | **0.7118** | **0.1518** | **0.1149** |
| 40 | 0.8724 | 0.7082 | 0.1386 | 0.1066 |
| 45 | 0.8692 | 0.7024 | 0.1241 | 0.0542 |
| 50 | 0.8714 | 0.7068 | 0.1407 | 0.0024 |
| 55 | 0.8719 | 0.7078 | 0.1916 | 0.0402 |
| 60 | 0.8710 | 0.7051 | 0.2807 | 0.1174 |

- `AGE_THRESHOLD = 37` sits near the utility peak (**F1 = 0.7118**, **Accuracy = 0.8732**) while avoiding the severe disparities seen at extreme thresholds (`25` gives a **0.3609** gap; `60` gives **0.2807**).
- Moving the cutoff slightly higher to **45** or **50** lowers the `age_bin`-only TPR gap to **0.0542** and **0.0024** (and the `["sex", "age_bin"]` gap to **0.1241** at threshold 45) for less than 0.01 F1 loss, showing that threshold selection itself acts as a fairness–utility lever.

### 3. Privacy–fairness–explainability interaction across $\varepsilon$

Finally, we evaluated how varying the LDP budget $\varepsilon$ affects real-test performance, true-group fairness (audited using the ground-truth `sex` and `age_bin` values), confident errors ($\text{confidence} \ge 0.90$), and TreeSHAP attributions for proxy features (`marital-status` + `relationship`) versus sensitive features (`sex` + `age_bin`):

| $\varepsilon$ | Private Acc (real) | Private F1 (real) | Private TPR gap (real) | Private+Fair Acc | Private+Fair F1 | Private+Fair TPR gap (real) | Wrong & conf. ($\ge 0.9$) | Top-25 fixed by real sens. | Mean \|SHAP\| proxies | Mean \|SHAP\| sensitive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.8709 | 0.7056 | 0.1484 | 0.8707 | 0.7041 | 0.1318 | 115 | 0.0% | 1.4086 | 0.1544 |
| 1.0 | 0.8705 | 0.7034 | 0.1484 | 0.8693 | 0.7035 | 0.1318 | 116 | 0.0% | 1.4234 | 0.1350 |
| 2.0 | 0.8720 | 0.7097 | 0.1250 | 0.8706 | 0.7034 | 0.1235 | 110 | 0.0% | 1.3863 | 0.1750 |
| 5.0 | 0.8747 | 0.7156 | 0.1449 | 0.8681 | 0.6959 | 0.1293 | 107 | 0.0% | 1.6472 | 0.1013 |

- **Stability of utility and fairness across $\varepsilon$:** Real-test accuracy rises gradually from **0.8709** ($\varepsilon = 0.5$) to **0.8747** ($\varepsilon = 5.0$), while adding fairness mitigation (`Private+Fair`) consistently reduces the audited TPR gap across all privacy levels (e.g., from **0.1484** to **0.1318** at $\varepsilon = 1.0$, and from **0.1449** to **0.1293** at $\varepsilon = 5.0$).
- **Proxy dominance over noisy sensitive attributes:** Across every $\varepsilon$ value, **0.0%** of the top-25 confident errors ($\text{confidence} \ge 0.90$) flip to the true label when restoring the original `sex` and `age_bin` values. Exact TreeSHAP attributions confirm why: on these high-confidence errors, proxy features (`marital-status` and `relationship`) carry **7.9x to 16.3x** more attribution weight (**1.3863–1.6472**) than `sex` and `age_bin` (**0.1013–0.1750**). Even when sensitive attributes are randomized for privacy, correlated household/marital features continue to drive the model's confident predictions.
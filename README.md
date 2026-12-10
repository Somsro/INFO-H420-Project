# INFO-H420-Management of Data Science and Business Workflows Project  

Date of submission. 10 of December 2026
Group members. Renata Espinosa, Denis Legue, Monwar Mahtab Hawlader, Aghaei Araei Hossein, Disdero Devon, Robin Marchand.
Group Letter. C

Data found at: [https://archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult)

# Project results

## 1. Classification & Age threshold

The age threshold was found by running the function seek_best_age_threshold() in pipeline.py. It returns 37, which will be used throughout the project.
`seek_best_age_threshold` returns the age threshold by testing thresholds from 20 to 70 and selecting the one that gives the highest F1 score on the validation set.

The classifier was trained using XGBoost.  
XGBoost is a tree-based model that can handle non-linearities and interactions between features and can be used for binary classification.  
For example, marital-status, capital-gain and education-num might have non-linear effects on the income. So a linear model would have a difficult time predicting income.

The results are: 

- Accuracy = 0.865
- F1 score = 0.684

## 2. Sustainability

### Methodology & Assumptions

The Software Carbon Intensity (SCI) is evaluated using the Green Software Foundation (GSF) formula:

$$
\text{SCI} = \frac{(E \cdot I) + M}{R}
$$

- **Energy & Duration Measurement (**`CodeCarbon`**):** Both training and test inference were averaged over **$N = 100$ loops**. The measurements of E (energy consumption) and of duration were taken with the CodeCarbon library in Python on a laptop with Windows 11.
- **System Boundaries & Functional Units ($R$):**
  - **Provider boundary (Training):** $R = 1\text{ training run}$, reflecting the cost borne by the model provider to produce an updated classifier.
  - **Consumer boundary (Inference):** $R = 1000\text{ predictions}$ ($R = 9.769$ units on the 9,769-row test set used for this sustainability experiment), normalizing per-query serving impact.
- **Carbon Intensity ($I$):** Set to **$160\ \text{gCO}_2\text{eq/kWh}$** for the baseline, corresponding to Belgium's annual grid average (130–185 $\text{gCO}_2\text{eq/kWh}$).
- **Embodied Emissions ($M$):** Modeled in Python as $M = \text{TE} \times \frac{t}{\text{Lifespan}} \times \text{Share}$, assuming a laptop with **$\text{TE} = 300\ \text{kgCO}_2\text{eq}$** total embodied emissions over a **5-year lifespan** ($157788000\text{ s}$) and a **resource share of 1** (since `n_jobs=-1` saturates all CPU cores).

### Baseline SCI Results (Python / CodeCarbon)


| Boundary                 | Functional Unit ($R$) | Mean Energy $E$ (kWh)   | Mean Duration $t$ (s) | Operational ($E \cdot I$) | Embodied ($M$)        | SCI Score ($\text{gCO}_2\text{eq} / R$) |
| ------------------------ | --------------------- | ----------------------- | --------------------- | ------------------------- | --------------------- | --------------------------------------- |
| **Provider (Training)**  | 1 training run        | $1.7328 \times 10^{-6}$ | 0.3256                | $2.77 \times 10^{-4}$     | $6.19 \times 10^{-4}$ | **$8.9624 \times 10^{-4}$**             |
| **Consumer (Inference)** | 1,000 predictions     | $2.8098 \times 10^{-7}$ | 0.0551                | $4.50 \times 10^{-5}$     | $1.05 \times 10^{-4}$ | **$1.5335 \times 10^{-5}$**             |


Because training is fast and lightweight, hardware embodied emissions ($M$) account for **69.1%** of the baseline training SCI, while operational electricity ($E \cdot I$) represents **30.9%**.

### Carbon-Aware Simulation (GSF Impact Framework)

To ensure a standardized, reproducible audit, the Carbon-Aware simulation was executed via the GSF **Impact Framework** (`manifest.yaml` $\rightarrow$ `output.yaml`). Total measurements over the 100 training loops (`duration = 32.56 s`, `energy = 0.00017328 kWh`) were passed with `training-runs = 100`. *(Note: The built-in* `SciEmbodied` *v1.1.1 plugin uses a default hardware profile of $1000\ \text{kgCO}_2\text{eq}$ over 4 years, yielding $M = 2.58 \times 10^{-3}\ \text{gCO}_2\text{eq/run}$.)*

Five stylized grid profiles grounded in European grid ranges to test sensitivity across varying carbon intensities were simulated:


| Scenario                                 | Grid Intensity $I$ ($\text{gCO}_2\text{eq/kWh}$) | Operational ($E \cdot I$ / run) | Embodied ($M$ / run)  | SCI ($\text{gCO}_2\text{eq/run}$) | $\Delta$ vs. Baseline |
| ---------------------------------------- | ------------------------------------------------ | ------------------------------- | --------------------- | --------------------------------- | --------------------- |
| **Baseline (Belgium - Average)**         | 160                                              | $2.77 \times 10^{-4}$           | $2.58 \times 10^{-3}$ | **$2.8584 \times 10^{-3}$**       | —                     |
| **Time Shift - Peak Demand (BE, 19:00)** | 280                                              | $4.85 \times 10^{-4}$           | $2.58 \times 10^{-3}$ | **$3.0664 \times 10^{-3}$**       | **+7.3%**             |
| **Time Shift - Off-Peak (BE, 13:00)**    | 85                                               | $1.47 \times 10^{-4}$           | $2.58 \times 10^{-3}$ | **$2.7285 \times 10^{-3}$**       | **-4.5%**             |
| **Location Shift - Low-Carbon Cloud**    | 30                                               | $5.20 \times 10^{-5}$           | $2.58 \times 10^{-3}$ | **$2.6332 \times 10^{-3}$**       | **-7.9%**             |
| **Location Shift - High-Carbon Grid**    | 550                                              | $9.53 \times 10^{-4}$           | $2.58 \times 10^{-3}$ | **$3.5342 \times 10^{-3}$**       | **+23.6%**            |


### Discussion & Trade-offs

- **Diminishing returns due to embodied carbon:** Even when shifting to a very low-carbon grid ($30\ \text{gCO}_2\text{eq/kWh}$), total SCI drops by only **7.9%** under the Impact Framework profile (and **25.1%** under the laptop profile) because fixed hardware amortization ($M$) dominates short CPU-bound workloads. Conversely, running on a high carbon grid ($550\ \text{gCO}_2\text{eq/kWh}$) increases total impact by **23.6%**.
- **Temporal shifting trade-offs:** Delaying training from peak hours (19:00) to off-peak hours (13:00) cuts operational electricity emissions by **69.6%** ($\frac{4.85 \times 10^{-4} - 1.47 \times 10^{-4}}{4.85 \times 10^{-4}} = \frac{280 - 85}{280} \approx 69.6$) without infrastructure changes, corresponding to an **11.0%** reduction in total SCI ($3.0664 \times 10^{-3}$ vs. $2.7285 \times 10^{-3}\ \text{gCO}_2\text{eq}$). This introduces scheduling latency acceptable for periodic offline retraining, though unsuitable for real-time updates.
- **Spatial shifting trade-offs:** Migrating compute to low-carbon regions yields the largest operational reduction, but introduces **GDPR and data sovereignty constraints** (as *Adult* contains sensitive personal attributes such as age, sex, and income), regional cloud pricing differences, and network data-transfer overhead.
- **Training vs. inference scale:** While a single training run ($8.96 \times 10^{-4}\ \text{gCO}_2\text{eq}$) emits roughly **58.4×** more than 1,000 predictions ($1.53 \times 10^{-5}\ \text{gCO}_2\text{eq}$), continuous serving in production quickly becomes the dominant footprint once cumulative volume exceeds ~58,400 predictions.

## 3. Fairness

The fairness metric chosen is equal opportunity.  
This metric was chosen so that the model aims to have equal true positive rates for both (age, sex) groups. Demographic parity was not chosen because it requires equal positive prediction rates regardless of differences in observed income prevalence between groups. 
Choosing equal opportunity might reduce the accuracy and F1 scores of the model since there is not a lot of data for the minority groups (female and age >= 37) so the TPR can be unstable. Unlike demographic parity, equal opportunity constrains only the true positive rate; it does not directly constrain the false positive rate. 
The fair classifier was trained using the ExponentiatedGradient algorithm. Then, the evaluation of the classifier and the fair classifier was done using the MetricFrame class from the fairlearn library. 

The results and tables are shown below.

- The biggest equal-opportunity gap decreases by about 60% relatively, from 0.209 to 0.084. 
- Accuracy drops by 0.0068 (0.68 percentage points), and F1 drops by 0.0198 (about 2.9% relatively).

### Equal opportunity: TPR per group


| Group                      | Classifier | Fair classifier | Difference |
| -------------------------- | ---------- | --------------- | ---------- |
| Woman, Young (`age_bin=0`) | 0,444      | 0,514           | +0,070     |
| Woman, Old (`age_bin=1`)   | 0,515      | 0,546           | +0,031     |
| Man, Young (`age_bin=0`)   | 0,552      | 0,597           | +0,045     |
| Man, Old (`age_bin=1`)     | 0,653      | 0,592           | −0,061     |
| **Biggest gap**            | **0,209**  | **0,084**       | **−0,125** |


### Fairness metrics


| Metric   | Classifier | Fair classifier | Difference |
| -------- | ---------- | --------------- | ---------- |
| Accuracy | 0,865      | 0,858           | −0,007     |
| F1 score | 0,684      | 0,664           | −0,020     |


This shows the trade-off between fairness and accuracy.

## 4. Privacy

### Cross tab of the original dataset

Using the crosstab() method from pandas, we can see the distribution of the sensitive attributes (sex and age). They are shown below.


| sex       | age = 0 | age = 1 | Total  |
| --------- | ------- | ------- | ------ |
| Female    | 5 841   | 4 930   | 10 771 |
| Male      | 9 982   | 11 808  | 21 790 |
| **Total** | 15 823  | 16 738  | 32 561 |


As seen in the course, we can use the sequential composition which explains the choice of eps/2 for each of the sensitive attributes (sex and age).

The probability of noise depending on the epsilon value, as well as the estimation results averaged over 10 runs (explaining the float values), is shown below.

Probability of keeping the truth = 1/(1+exp(-ε/2))


| Total ε | ε per attribute | Probability of keeping the truth | Probability of flipping |
| ------- | --------------- | -------------------------------- | ----------------------- |
| 0.1     | 0.05            | 51.25%                           | 48.75%                  |
| 0.5     | 0.25            | 56.22%                           | 43.78%                  |
| 1.0     | 0.50            | 62.25%                           | 37.75%                  |
| 2.0     | 1.00            | 73.11%                           | 26.89%                  |


### Average private crosstabs compared with the original


| ε   | Sex    | Original (age_bin 0) | Private average (age_bin 0) | Original (age_bin 1) | Private average (age_bin 1) |
| --- | ------ | -------------------- | --------------------------- | -------------------- | --------------------------- |
| 0.1 | Female | 5841                 | 8082.2                      | 4930                 | 8079.6                      |
| 0.1 | Male   | 9982                 | 8203.5                      | 11808                | 8195.7                      |
| 0.5 | Female | 5841                 | 7808.3                      | 4930                 | 7805.8                      |
| 0.5 | Male   | 9982                 | 8429.4                      | 11808                | 8517.5                      |
| 1.0 | Female | 5841                 | 7434.6                      | 4930                 | 7486.8                      |
| 1.0 | Male   | 9982                 | 8717.1                      | 11808                | 8922.5                      |
| 2.0 | Female | 5841                 | 6909.8                      | 4930                 | 6829.4                      |
| 2.0 | Male   | 9982                 | 9178.3                      | 11808                | 9643.5                      |


### Average absolute error between the original and private crosstabs


| ε   | Sex    | age_bin 0 | age_bin 1 |
| --- | ------ | --------- | --------- |
| 0.1 | Female | 2241.2    | 3149.6    |
| 0.1 | Male   | 1778.5    | 3612.3    |
| 0.5 | Female | 1967.3    | 2875.8    |
| 0.5 | Male   | 1552.6    | 3290.5    |
| 1.0 | Female | 1593.6    | 2556.8    |
| 1.0 | Male   | 1264.9    | 2885.5    |
| 2.0 | Female | 1068.8    | 1899.4    |
| 2.0 | Male   | 803.7     | 2164.5    |


### Average estimation error


| ε   | Sex    | age_bin 0    | age_bin 1    |
| --- | ------ | ------------ | ------------ |
| 0.1 | Female | 79367.309146 | 79320.969989 |
| 0.1 | Male   | 80046.541618 | 79692.528320 |
| 0.5 | Female | 2146.639178  | 2130.907581  |
| 0.5 | Male   | 2025.130263  | 2055.490828  |
| 1.0 | Female | 540.352544   | 673.359452   |
| 1.0 | Male   | 454.789776   | 537.262867   |
| 2.0 | Female | 215.895192   | 175.585182   |
| 2.0 | Male   | 184.655381   | 161.187445   |


### Private classifier performance

We chose an epsilon value of 1.0 for the rest of the project.

The private classifier was evaluated on the private test set and achieved an accuracy of 86.00% and an F1 score of 0.668 (split 60/20/20 on the private dataset). Compared with 86.46% and 0.684 for the original classifier, accuracy decreased by 0.46 percentage points. The raw F1 scores differ by about 0.017.  
Privacy therefore had a small impact on the measured model performance.

The private classifier was also evaluated on the original test set and achieved an accuracy of 85.89% and an F1 score of 0.666. Compared with the original classifier, accuracy decreased by 0.57 percentage points and F1 by 0.018. This allows us to conclude that the private classifier is very close to the original classifier in terms of accuracy and F1 score.
Overall, privacy had a small impact on the measured performance of the model.

For the rest of the project, the private dataset will be used for the evaluation.

## 5. Privacy and fairness

Here is a table showing the TPR for each group for the fair classifier and the private+fair classifier.


| Classifier              | Female, age_bin = 0 | Female, age_bin = 1 | Male, age_bin = 0 | Male, age_bin = 1 | Biggest gap |
| ----------------------- | ------------------- | ------------------- | ----------------- | ----------------- | ----------- |
| Fair classifier         | 0.514               | 0.546               | 0.597             | 0.592             | **0.084**   |
| Private+fair classifier | 0.514               | 0.485               | 0.597             | 0.599             | **0.115**   |


The group most affected by privacy was Female, age_bin = 1 (women aged 37 or older). The fair classifier had a TPR of 54.6%, while the private+fair classifier had a TPR of 48.5%. This group has the fewest samples (~4,900 individuals) in the dataset, which may contribute to its sensitivity to noise. In contrast, the TPR of male, age_bin = 0 stayed at 59.7%.  
The biggest gap between the 4 TPRs increased from 8.4 to 11.5 percentage points, which shows that the privacy had a negative impact on the fairness of the model.

## 6. Explainability

The private classifier (ε = 1.0) incorrectly classified 912 of the 6,513 test instances. It is worth noting that the Of these, 90 had a confidence of at least 90%: 88 false negatives and 2 false positives. The five most confident errors were selected for detailed analysis using SHAP, LIME and DiCE. All five were false negatives, with confidence ranging from 99.28% to 99.89%. They shared several characteristics: private workclass, never married, no capital gain or loss, and between 21 and 41 working hours per week. Based on their privatized attributes, three were female and two were male.

SHAP was used to explain the probability of earning more than 50K. Marital status was the largest negative contributor in four of the five instances, while hours per week was the largest contributor for instance 13229, which worked only 21 hours per week. Capital gain contributed negatively in all five cases. Education had a positive contribution for instances 13229 and 14993 (education-num = 13), but a negative contribution for the remaining three. Age and Sex had relatively small contributions. The grouped SHAP values reconstructed the classifier probabilities for all five instances.

LIME also identified the absence of capital gain and the never-married status as important factors supporting the predicted class (≤ 50K). Capital gain was the leading contributor in all five explanations, followed by marital status. The local surrogate R² ranged from 0.590 to 0.653, indicating that the explanations were approximate. Unlike SHAP, LIME explains the predicted class, so their contribution signs must be interpreted accordingly.

DiCE generated three counterfactuals per instance while keeping Age and Sex fixed. All 15 counterfactuals reversed the prediction, and all involved increasing capital gain. Four required changing only capital gain. These results further highlight the importance of this feature, although the generated changes are not necessarily minimal or realistic.

To investigate the effect of privacy noise, the original Age and Sex values were restored separately and jointly for all 90 highly confident errors, without retraining the classifier or modifying other features.


| Sensitive attributes modified by noise | Instances  |
| -------------------------------------- | ---------- |
| Neither                                | 39 (43.3%) |
| Age only                               | 18 (20.0%) |
| Sex only                               | 20 (22.2%) |
| Both                                   | 13 (14.4%) |


Restoring either attribute individually or both together did not correct any prediction. After restoring both, 86 instances (95.6%) remained highly confident errors, while four (4.4%) remained incorrect but fell below the confidence threshold. Among the 51 instances affected by noise, 92.2% remained highly confident errors. The average probability assigned to the true class increased by only 0.097 percentage points.

These results suggest that noisy Age and Sex values were not the main direct cause of the highly confident incorrect predictions. Other features, particularly marital status and capital gain, had greater influence in the selected explanations. However, the restoration experiment only measures the effect of noise at inference time and does not rule out its influence during training.

## 7. Explainability and LLMs

### Explainability method: SHAP

We chose SHAP (feature attributions based on Shapley values). For the current XGBoost private classifier, we use TreeSHAP in log-odds space (`pred_contribs=True`), computed in the transformed space (after scaling and one-hot encoding). The contributions of the one-hot columns are then summed to get one value per original feature (e.g. all the `occupation_*` columns become `occupation`). The tree-path reference value provides the base log-odds; attributions are then aggregated back to the original features.

Why SHAP:

- TreeSHAP is exact for tree ensembles (no sampling of coalitions), so the attributions match the model computation.
- Local accuracy : base value + Σ φᵢ = output of the model (in log-odds). So the facts given to the LLM are exactly what the model computed, and the text can be checked against them.
- A signed value per feature is easy to turn into sentences ("pushes towards more than 50K").
- It allows us to explain wrong predictions, which links with question 6.

Caveats (from the course) : SHAP explains what the model relies on, not causality, and the values depend on the model path / reference used by TreeSHAP (here the private classifier trained on noisy age and sex).

### Natural language interface

The code is in `explainability_llm.py`. The pipeline is : explanation → prompt → local LLM → text.

- The LLM is `llama3.2:3b` (3.2B parameters, Q4 quantization) running locally with Ollama, called through its OpenAI-compatible API (`http://localhost:11434/v1`). LM Studio can be used instead by setting the `LLM_URL` and `LLM_MODEL` environment variables.
- The prompt contains the prediction, the confidence, the reference probability, and the 5 most important features with their value, direction and a strength ("slightly" if |φ| ≤ 0.3, "moderately" if ≤ 1, "strongly" otherwise). The log-odds values are not given to the LLM : small models handle numbers badly and log-odds mean nothing to a non-technical reader.
- The system prompt asks for one short paragraph in plain English, to only use the given facts, and to never present the explanation as causal. The temperature is 0.2 so the LLM sticks to the facts.
- If Ollama is not running or the model is not pulled, an error is raised with the command to fix it (a template explanation is only used if `use_llm=False`).
- A simple faithfulness check verifies that the 3 most important features are mentioned in the text.

### Results

With the XGBoost private classifier (ε = 1.0), 90 private-test predictions are incorrect with confidence ≥ 90%. We explain one correct prediction and the most confident wrong prediction.

**Correct prediction (person 15548)** : predicted ≤ 50K.


| Feature        | Value                 | φ (log-odds) |
| -------------- | --------------------- | ------------ |
| marital-status | Married-spouse-absent | −1.106       |
| education-num  | 8                     | −0.781       |
| hours-per-week | 56                    | +0.657       |
| occupation     | Handlers-cleaners     | −0.604       |
| native-country | Dominican-Republic    | −0.476       |


> The model predicts that this person earns 50K or less per year, with a high level of confidence. The most important factors that influenced this prediction are the person's marital status, with being married and absent from their spouse pushing them towards this outcome. Education level and hours worked per week also played a role, with more education and fewer hours pushing them towards earning less. The person's occupation and country of origin also had a moderate impact, with certain jobs and countries of origin associated with lower earnings.

**Confident but wrong prediction (person 23273)** : predicted ≤ 50K, confidence > 99%, really > 50K.


| Feature        | Value         | φ (log-odds) |
| -------------- | ------------- | ------------ |
| marital-status | Never-married | −2.138       |
| relationship   | Own-child     | −1.286       |
| hours-per-week | 32            | −0.816       |
| occupation     | Other-service | −0.776       |
| education-num  | 10            | −0.275       |


> The model predicts that this person earns 50K or less per year, but surprisingly, they actually earn more than 50K. The model's confidence in this prediction is extremely high, over 99%. The most influential factors in this prediction are the person's marital status, role in the household, hours worked per week, occupation, and years of education. Specifically, being never-married, having a role in the household, working 32 hours a week, having an occupation other than service, and having 10 years of education all pushed the prediction in the direction of earning 50K or less, with the first two factors having the strongest influence.

The wrong prediction is driven by several negative contributions (especially never-married and Own-child), which outweigh weaker signals and lead the model to predict ≤ 50K with very high confidence even though the true label is > 50K.

### Observations

- The first text is mostly readable, but our faithfulness check flagged that it did not mention "years of education" (it said "Education level" instead). It also distorts hours-per-week: φ = +0.657 pushes towards more than 50K (56 hours), yet the text talks about fewer hours pushing towards earning less.
- The second text gets the overall direction right (all top features push towards ≤ 50K), but it misreads `Other-service` as "an occupation other than service" and stays vague on relationship ("role in the household" instead of Own-child). The faithfulness check only verifies that features are mentioned, not that values or directions are correct.
- So a small local LLM makes the explanation much easier to read, but it can distort it. The explanation should always be shown with the underlying values (or checked automatically), and the LLM should not be trusted alone. A bigger model or one sentence per feature would reduce this risk.
- The output of the LLM can change between runs (even with a low temperature), so the texts above can differ from a new run.

## 8. Free exploration

For our free exploration (implemented in `q8_exploration.py`), we investigated three Responsible Data Science questions across the full UCI Adult dataset (48,842 instances fetched via `ucimlrepo`):

1. **Intersectional fairness** beyond the monitored `["sex", "age_bin"]` attributes.
2. **Preprocessing and thresholding bias** introduced by `"Unknown"` missing-value imputation and the choice of `AGE_THRESHOLD = 37`.
3. **Privacy–fairness–explainability interactions** across varying Local Differential Privacy (LDP) budgets ($\varepsilon \in 0.5, 1.0, 2.0, 5.0$).

### 1. Intersectional fairness beyond `(sex, age_bin)`

While constraining `ExponentiatedGradient` with `TruePositiveRateParity` on `["sex", "age_bin"]` cuts the monitored Equal Opportunity (TPR) gap nearly in half—from **0.1518** down to **0.0813**—auditing unmonitored and intersectional subgroups shows that fairness does not automatically transfer:


| Evaluation slice                                    | Baseline TPR gap | Fair classifier TPR gap | Change  |
| --------------------------------------------------- | ---------------- | ----------------------- | ------- |
| Monitored: `["sex", "age_bin"]`                     | 0.1518           | 0.0813                  | −0.0705 |
| Unmonitored: `race`                                 | 0.3155           | 0.3750                  | +0.0595 |
| Intersectional: `(sex, race, age_bin)` ($n \ge 30$) | 0.3613           | 0.3000                  | −0.0613 |


- **Unmonitored** `race` **disparity worsens:** Because `race` is not included in the fairness constraint, the TPR gap across racial groups increases from **0.3155** to **0.3750**. Specifically, `Black` TPR drops from **0.6154** to **0.5641**, `Asian-Pac-Islander` TPR drops from **0.6905** to **0.6190**, and `Amer-Indian-Eskimo` stays at **0.3750**.
- **Hidden intersectional gaps:** Slicing by `(sex, race, age_bin)` (for test groups with $n \ge 30$) leaves a **0.3000** TPR gap even after mitigation. For instance, `Female, Asian-Pac-Islander, age_bin = 1` remains at **0.5000** TPR (selection rate **0.1220**), and `Male, Black, age_bin = 1` drops from **0.6197** to **0.5211**, whereas `Female, Black, age_bin = 0` sits at **0.8000**.
- **Takeaway:** Auditing and mitigating bias solely on marginal protected attributes (`sex`, `age_bin`) can leave substantial disparities intact for unmonitored and intersectional minorities.

### 2. Preprocessing skew (`"Unknown"`) and thresholding trade-offs (`AGE_THRESHOLD = 37`)

#### Demographic skew in missing values (`"Unknown"`)

Replacing missing values (`?` / `NaN`) in `workclass`, `occupation`, and `native-country` with `"Unknown"` affects demographic groups unevenly:


| Group attribute | Subgroup                | Count  | Any `"Unknown"` | `workclass` unk. | `occupation` unk. | `native-country` unk. | `>50K` rate |
| --------------- | ----------------------- | ------ | --------------- | ---------------- | ----------------- | --------------------- | ----------- |
| **Sex**         | Female                  | 16,192 | 9.25%           | 7.84%            | 7.86%             | 1.53%                 | 10.93%      |
| **Sex**         | Male                    | 32,650 | 6.50%           | 4.68%            | 4.70%             | 1.87%                 | 30.38%      |
| **Race**        | White                   | 41,762 | 6.85%           | 5.53%            | 5.55%             | 1.37%                 | 25.40%      |
| **Race**        | Amer-Indian-Eskimo      | 470    | 7.45%           | 7.45%            | 7.45%             | 0.00%                 | 11.70%      |
| **Race**        | Black                   | 4,685  | 9.75%           | 6.96%            | 7.02%             | 2.82%                 | 12.08%      |
| **Race**        | Other                   | 406    | 13.05%          | 7.64%            | 7.64%             | 5.91%                 | 12.32%      |
| **Race**        | Asian-Pac-Islander      | 1,519  | 14.22%          | 6.32%            | 6.32%             | 8.43%                 | 26.93%      |
| **Age**         | `age_bin = 0` (`< 37`)  | 23,694 | 8.00%           | 6.37%            | 6.42%             | 1.72%                 | 12.44%      |
| **Age**         | `age_bin = 1` (`>= 37`) | 25,148 | 6.86%           | 5.13%            | 5.13%             | 1.79%                 | 34.75%      |


- Missingness is **not Missing Completely at Random (MCAR)**: women have higher missingness than men (**9.25%** vs. **6.50%**), and `Asian-Pac-Islander` (**14.22%**) and `Other` (**13.05%**) have more than double the missingness rate of `White` (**6.85%**), largely driven by missing `native-country` (**8.43%** vs. **1.37%**).
- **Accuracy vs. F1 divergence on incomplete rows:** On the test set, rows with `"Unknown"` ($n = 713$) achieve higher raw accuracy (**0.9088** vs. **0.8704** on complete rows, $n = 9,056$) but a much lower F1 score (**0.6199** vs. **0.7156**). Because missing employment attributes strongly correlate with lower `>50K` prevalence, the classifier defaults more heavily to `<=50K` on incomplete records.

#### Age binarization threshold sweep

Sweeping `age_threshold` across `[25, 30, 35, 37, 40, 45, 50, 55, 60]` highlights how an F1-driven threshold affects group disparity:


| `age_threshold` | Test Accuracy | Test F1    | TPR gap `["sex", "age_bin"]` | TPR gap (`age_bin` only) |
| --------------- | ------------- | ---------- | ---------------------------- | ------------------------ |
| 25              | 0.8715        | 0.7094     | 0.3609                       | 0.2569                   |
| 30              | 0.8713        | 0.7081     | 0.2926                       | 0.2387                   |
| 35              | 0.8735        | 0.7139     | 0.1527                       | 0.1240                   |
| **37 (chosen)** | **0.8732**    | **0.7118** | **0.1518**                   | **0.1149**               |
| 40              | 0.8724        | 0.7082     | 0.1386                       | 0.1066                   |
| 45              | 0.8692        | 0.7024     | 0.1241                       | 0.0542                   |
| 50              | 0.8714        | 0.7068     | 0.1407                       | 0.0024                   |
| 55              | 0.8719        | 0.7078     | 0.1916                       | 0.0402                   |
| 60              | 0.8710        | 0.7051     | 0.2807                       | 0.1174                   |


- `AGE_THRESHOLD = 37` sits near the utility peak (**F1 = 0.7118**, **Accuracy = 0.8732**) while avoiding the severe disparities seen at extreme thresholds (`25` gives a **0.3609** gap; `60` gives **0.2807**).
- Moving the cutoff slightly higher to **45** or **50** lowers the `age_bin`-only TPR gap to **0.0542** and **0.0024** (and the `["sex", "age_bin"]` gap to **0.1241** at threshold 45) for less than 0.01 F1 loss, showing that threshold selection itself acts as a fairness–utility lever.

### 3. Privacy–fairness–explainability interaction across $\varepsilon$

Finally, we evaluated how varying the LDP budget $\varepsilon$ affects real-test performance, true-group fairness (audited using the ground-truth `sex` and `age_bin` values), confident errors ($\text{confidence} \ge 0.90$), and TreeSHAP attributions for proxy features (`marital-status` + `relationship`) versus sensitive features (`sex` + `age_bin`):

| $\varepsilon$ | Private Acc (real) | Private F1 (real) | Private TPR gap (real) | Private+Fair Acc | Private+Fair F1 | Private+Fair TPR gap (real) | Wrong & conf. ($\ge 0.9$) | Top-25 fixed by real sens. | Mean |SHAP| proxies | Mean |SHAP| sensitive |
| ------------- | ------------------ | ----------------- | ---------------------- | ---------------- | --------------- | --------------------------- | ------------------------- | -------------------------- | ------------------- | --------------------- |
| 0.5           | 0.8709             | 0.7056            | 0.1484                 | 0.8707           | 0.7041          | 0.1318                      | 115                       | 0.0%                       | 1.4086              | 0.1544                |
| 1.0           | 0.8705             | 0.7034            | 0.1484                 | 0.8693           | 0.7035          | 0.1318                      | 116                       | 0.0%                       | 1.4234              | 0.1350                |
| 2.0           | 0.8720             | 0.7097            | 0.1250                 | 0.8706           | 0.7034          | 0.1235                      | 110                       | 0.0%                       | 1.3863              | 0.1750                |
| 5.0           | 0.8747             | 0.7156            | 0.1449                 | 0.8681           | 0.6959          | 0.1293                      | 107                       | 0.0%                       | 1.6472              | 0.1013                |

- **Stability of utility and fairness across $\varepsilon$:** Real-test accuracy rises gradually from **0.8709** ($\varepsilon = 0.5$) to **0.8747** ($\varepsilon = 5.0$), while adding fairness mitigation (`Private+Fair`) consistently reduces the audited TPR gap across all privacy levels (e.g., from **0.1484** to **0.1318** at $\varepsilon = 1.0$, and from **0.1449** to **0.1293** at $\varepsilon = 5.0$).
- **Proxy dominance over noisy sensitive attributes:** Across every $\varepsilon$ value, **0.0%** of the top-25 confident errors ($\text{confidence} \ge 0.90$) flip to the true label when restoring the original `sex` and `age_bin` values. Exact TreeSHAP attributions confirm why: on these high-confidence errors, proxy features (`marital-status` and `relationship`) carry **7.9x to 16.3x** more attribution weight (**1.3863–1.6472**) than `sex` and `age_bin` (**0.1013–0.1750**). Even when sensitive attributes are randomized for privacy, correlated household/marital features continue to drive the model's confident predictions.


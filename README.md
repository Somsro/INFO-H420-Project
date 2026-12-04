# INFO-H420-Project
Data found at : https://archive.ics.uci.edu/dataset/2/adult

The age threshold was found by running the function seek_best_age_threshold() in pipeline.py. It returns 37, which will be used during all the project. (it was found by testing thresholds from 20 to 70 and selecting the one that gave the highest F1 score on the validation set)

The classifier was trained using XGBoost. The results are : accuracy = 0.865, F1 score = 0.684.


Fairness metric chosen : Equal opportunity. Was done so the model aims to have equal true positive rates for both (age, sex) groups. Demographic parity was not chosen because it would hide the inequalities in the society between men and women. 
Chosing equal opportunity might reduce the accuracy and f1 scores of the model since there is not a lot of data for the minority groups (female and age >= 37) so the TPR can be unstable. However, on the contrary of demographic parity, choosing equal opportunity does not affect the accuracy of the model concerning predictions for an income of less than 50K. 
The fair classifier was trained using the ExponentiatedGradient algorithm. Then, the evaluation of the classifier and the fair classifier was done using the MetricFrame class from the fairlearn library. 

The results are shown below. We can see a notable difference (60%) in the fairness metric (equal opportunity) between the classifier and the fair classifier. The accuracy descreased by 0.7% and the F1 score decreased by 3%. This shows the trade-off between fairness and accuracy.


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
| 0.1 | Female | 5841 | 8095.1 | 4930 | 8066.3 |
| 0.1 | Male | 9982 | 8233.2 | 11808 | 8166.4 |
| 0.5 | Female | 5841 | 7753.2 | 4930 | 7813.4 |
| 0.5 | Male | 9982 | 8516.9 | 11808 | 8477.5 |
| 1.0 | Female | 5841 | 7429.0 | 4930 | 7469.5 |
| 1.0 | Male | 9982 | 8716.6 | 11808 | 8945.9 |
| 2.0 | Female | 5841 | 6877.2 | 4930 | 6842.5 |
| 2.0 | Male | 9982 | 9176.7 | 11808 | 9664.6 |

### Average difference between the original and private crosstabs

| ε | Sex | age_bin 0 | age_bin 1 |
|---:|---|---:|---:|
| 0.1 | Female | 2254.1 | 3136.3 |
| 0.1 | Male | 1748.8 | 3641.6 |
| 0.5 | Female | 1912.2 | 2883.4 |
| 0.5 | Male | 1465.1 | 3330.5 |
| 1.0 | Female | 1588.0 | 2539.5 |
| 1.0 | Male | 1265.4 | 2862.1 |
| 2.0 | Female | 1036.2 | 1912.5 |
| 2.0 | Male | 805.3 | 2143.4 |

### Average estimation error

| ε | Sex | age_bin 0 | age_bin 1 |
|---:|---|---:|---:|
| 0.1 | Female | 54520.934328 | 55941.101006 |
| 0.1 | Male | 54024.701856 | 55577.025176 |
| 0.5 | Female | 2223.249762 | 1998.794078 |
| 0.5 | Male | 2597.116879 | 2365.701985 |
| 1.0 | Female | 335.610136 | 392.902035 |
| 1.0 | Male | 550.365807 | 656.213706 |
| 2.0 | Female | 184.299377 | 174.994377 |
| 2.0 | Male | 173.844756 | 188.108943 |

### Private classifier results
As arbitrary choice, we will use the epsilon value of 1.0 for the rest of the project.

The private classifier was evaluated on the private test set and achieved an accuracy of 86,00% and a F1 score of 0.668 on the private test set (split 60/20/20 on the private dataset). Compared with 86.46% and 0.684 for the original classifier, we can see that the accuracy decreased by 0.46% and the F1 score decreased by 0.016 so the privacy had a very small impact on the performance of the model.

The private classifier was also evaluated on the original test set and achieved an accuracy of 85.89% and a F1 score of 0.666. A decrease of 0.57% for the accuracy and 0.018 for the F1 score compared with the original classifier. This allows us to conclude that the private classifier is very close to the original classifier in terms of accuracy and F1 score. 
Overall, the privacy had a very small impact on the performance of the model.

For the rest of the project, the private dataset will be used for the evaluation.

## Comparaison of the private+fair classifier with the fair classifier

| Classifier | Female, age_bin = 0 | Female, age_bin = 1 | Male, age_bin = 0 | Male, age_bin = 1 | Biggest gap |
|---|---:|---:|---:|---:|---:|
| Fair classifier | 0.514 | 0.546 | 0.597 | 0.592 | **0.084** |
| Private+fair classifier | 0.514 | 0.485 | 0.597 | 0.599 | **0.115** |

The class that got the most affected by the privacy is the female, age_bin = 1 class (woman above the age threshold specified at the beginning). The fair classifier had a TPR of 54.6% meanwhile the private+fair classifier had a TPR of 48.5%. This makes sense since this class is the one with the least number of samples (~4900 individuals) in the dataset. So bringing noice to theses samples has a bigger impact on the model. On the contrary, the TPR of male, age_bin = 0 stayed at 59.7%.  
The biggest gap between the 4 TPR's increased from 8.4% to 11.5% which shows that the privacy had a negative impact on the fairness of the model.

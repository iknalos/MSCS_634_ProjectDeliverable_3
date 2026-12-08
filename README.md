# MSCS 634 Project Deliverable 3: Classification, Clustering, and Pattern Mining

Rahul Solanki | MSCS-634-B01: Advanced Big Data and Data Mining | Professor Satish Penmatsa

Notebook: [`MSCS_634_ProjectDeliverable_3.ipynb`](MSCS_634_ProjectDeliverable_3.ipynb)

## Dataset and goal

**Diabetes 130-US Hospitals for Years 1999-2008** (Strack et al., 2014), [UCI Machine Learning Repository, ID 296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), license CC BY 4.0. The starting point is the cleaned file from [Project Deliverable 1](https://github.com/iknalos/MSCS_634_ProjectDeliverable_1): **69,970 first hospital stays** of diabetic patients, 47 columns.

**Target:** `readmit_30` = 1 if the patient was readmitted within 30 days of discharge (6,277 patients, **9.0%**). The prediction is made at discharge, so information recorded during the stay is allowed; the `readmitted` column (the source of the target) and the IDs are excluded.

| File | Contents |
|---|---|
| `data/diabetic_data_clean.csv` | cleaned data from Deliverable 1 (69,970 rows x 47 columns) |
| `MSCS_634_ProjectDeliverable_3.ipynb` | all code, outputs, charts and written analysis |
| `requirements.txt` | Python packages needed to run the notebook |

## Methods

1. **Features:** the engineered features from Deliverable 2 (prior-visit totals, medications in use and changed, diagnosis summaries, `log1p` of skewed counts, rare categories merged). 13 numeric + 15 categorical columns, 102 after scaling and one-hot encoding inside each pipeline.
2. **Classification:** Gaussian Naive Bayes, k-NN (k = 250, chosen by 5-fold CV from 25 to 400) and a decision tree. Stratified 80/20 split (55,976 / 13,994 patients) and stratified 5-fold CV on the training set.
3. **Hyperparameter tuning:** `GridSearchCV` on the decision tree with 5-fold CV and **ROC AUC** scoring: `max_depth` (3 to 12 and None) x `min_samples_leaf` (1 to 400) x `class_weight` (None, balanced) = 96 combinations, 480 fits.
4. **Decision threshold:** with 9% positives a 0.5 cut-off predicts almost nobody as readmitted, so each model uses the threshold that maximizes F1 on its out-of-fold training predictions, applied unchanged to the test set.
5. **Evaluation:** ROC AUC, accuracy, precision, recall and F1, ROC curves, confusion matrices, and tree feature importance.
6. **Clustering:** K-Means on 9 care-utilization features (stay length, lab tests, procedures, medications, diagnoses, prior outpatient/emergency/inpatient visits, age; skewed counts log-transformed, all standardized). k from 2 to 8 compared by elbow, silhouette and the spread of readmission rates; clusters shown with PCA, a profile heatmap and discharge destinations.
7. **Association rules:** each patient becomes a basket of 38 yes/no items (age band, sex, admission type, discharge destination, primary diagnosis, HbA1c result, medications, stay length, prior visits, and the outcome). **FP-Growth** with minimum support 0.5% and up to 4 items, rules with lift > 1, then a "distinct" filter that keeps a rule only if its lift is at least 5% above every shorter rule it extends.

## Results

| Model | CV ROC AUC | Test ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Naive Bayes | 0.619 | 0.619 | 0.689 | 0.135 | 0.457 | 0.209 |
| k-NN (k = 250) | 0.625 | 0.608 | 0.665 | 0.126 | 0.463 | 0.199 |
| Decision tree (default) | 0.527 | 0.533 | 0.830 | 0.138 | 0.170 | 0.152 |
| **Decision tree (tuned)** | **0.632** | **0.633** | 0.817 | **0.186** | 0.308 | **0.231** |
| Always "not readmitted" | | 0.500 | 0.910 | 0 | 0 | 0 |

Best tuned parameters: `max_depth = 6`, `min_samples_leaf = 400`, `class_weight = "balanced"` (31 leaves). Metrics use each model's F1-maximizing threshold.

| Cluster (K-Means, k = 5) | Patients | Profile | Readmitted |
|---|---|---|---|
| Long, intensive stays | 17,615 | 6.7-day stays, most labs, procedures, medications | 9.6% |
| Frequent outpatient users | 6,418 | 2.6 outpatient visits in the prior year | 9.3% |
| Younger, short stays | 17,558 | age 54, 2.4-day stays, fewest medications and diagnoses | 5.9% |
| Repeat inpatients | 7,055 | 1.6 inpatient stays in the prior year | 16.0% |
| Older, many diagnoses | 21,324 | age 73, 8.1 diagnoses, few procedures | 8.6% |

FP-Growth found 9,152 frequent itemsets and 62,146 rules in under 4 seconds; 52 distinct rules predict readmission and 63 distinct rules describe care patterns.

## Key insights

**Classification**
- **Tuning mattered more than the algorithm.** The fully grown default tree memorizes the training data (test AUC 0.533). Limiting depth and leaf size lifted it to **0.633**, the best of the four models, and its test AUC matches the CV estimate. The top 8 grid settings are within 0.003 of each other: any tree of depth 5 to 8 with leaves of 100+ patients works.
- **Accuracy is misleading here.** Always answering "no" scores 91.0%, and k-NN at the default 0.5 threshold does exactly that (F1 = 0). Every useful model has lower accuracy because it flags some patients.
- **Trade-off between models:** the tuned tree flags 2,080 of 13,994 test patients and catches 386 of 1,255 readmissions (precision 18.6%, twice the base rate); Naive Bayes and k-NN catch about 46% but flag more than twice as many patients.
- **Two features dominate:** discharge destination (0.518 of the tree's importance) and prior inpatient stays (0.246).
- **The signal is moderate** (AUC 0.61 to 0.63). Much of what drives readmission (support at home, follow-up care) is not in the record.

**Clustering**
- Silhouette scores are low for every k (0.14 to 0.16), so patients form a continuum and the clusters are soft segments. k = 5 was chosen because it is the first k where a distinct high-risk group appears; more clusters do not widen the spread.
- **Repeat inpatients** (10% of patients) are readmitted at **16.0%**, 1.8 times the average; **younger, short-stay** patients at **5.9%**. The intensity of the current stay barely changes the risk (9.6%).

**Association rules**
- **Readmission rules** confirm the same two signals: discharged to another facility (18.2% readmitted, lift 2.03), prior inpatient stay (15.4%, lift 1.72; up to 17.3% with 20+ medications), discharged to a SNF (13.4%, lift 1.49). No rule reaches 21% confidence, which explains the classifiers' low precision.
- **Care-pattern rules:** age 80+ + female + on insulin → discharged to SNF (40.6%, lift 3.24); musculoskeletal primary diagnosis → elective admission (58.7%, lift 2.98); 9+ diagnoses + HbA1c above 7% + on insulin → insulin dose changed (57.5%, lift 2.85), even though only 18.4% of patients had an HbA1c test.

## Practical relevance and real-world applications

- **Discharge risk list:** the tuned tree can score patients at discharge and send the top 15% to a transitional-care team for follow-up calls, early appointments or medication review. As a depth-6 tree, every flag can be explained in a few conditions, and the threshold can be set to the team's capacity.
- **Care-management segments:** repeat inpatients are the natural target for case management; older patients with many diagnoses need medication reconciliation and nursing-facility coordination; the younger, short-stay group needs only standard discharge instructions.
- **Checklists from rules:** discharges to another facility or a SNF (13% to 20% readmitted) deserve a careful hand-off; the HbA1c rule supports testing more diabetic inpatients, since a high result is usually followed by an insulin change.
- **Limits:** data from 1999 to 2008, associations rather than causes, and a moderate AUC. A real deployment would need validation on current local data, calibrated probabilities and fairness checks across age, sex and race.

## Challenges and how they were addressed

- **Class imbalance (9% positive) and the accuracy paradox.** Models were compared on ROC AUC and F1 instead of accuracy, the grid search was scored by ROC AUC, `class_weight = "balanced"` was included in the grid, and an "always no" baseline row shows what accuracy alone would reward.
- **Choosing a decision threshold.** The F1-maximizing threshold is found on out-of-fold training predictions, never on the test set. A plain maximization picked "flag everyone" for the default tree (its scores are mostly 0 or 1), so the lowest score is excluded as a candidate.
- **Grid search crashed with parallel processes.** With `n_jobs = 4`, the process-based workers each loaded their own copy of the data, and one crashed (Windows access violation, `BrokenProcessPool`). Running the same search with the threading backend shares one copy of the data and finished the 480 fits in about 6 minutes.
- **k-NN scores were too coarse at small k.** A k-NN score is the share of readmitted neighbors, so k = 25 allows only 26 possible scores and ranks patients poorly (CV AUC 0.582). A small CV check over k = 25 to 400 picked k = 250 (0.625).
- **Weak cluster structure.** Low silhouette scores were reported honestly, and k was chosen using the readmission spread as an external check, without using the outcome to build the clusters.
- **Too many and redundant rules.** 62,146 rules were cut down with a "distinct" filter (a rule must beat every shorter version by 5% lift) and clear support, confidence and lift thresholds. Definitional rules ("insulin dose changed → on insulin", and the general "medication changed" flag) were removed.
- **A rare outcome needs low support.** The outcome is in only 9% of baskets, so minimum support had to be 0.5% (at least 350 patients) and itemsets were capped at 4 items to keep FP-Growth fast.

## How to run

Python 3.11 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
jupyter notebook MSCS_634_ProjectDeliverable_3.ipynb
```

The notebook reads `data/diabetic_data_clean.csv` with a relative path. A full run takes about 9 minutes on a laptop (most of it is the grid search).

## Reference

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International, 2014*, Article 781670. https://doi.org/10.1155/2014/781670

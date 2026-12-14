<a id="readme-top"></a>

# Injury prediction for competitive runners

This project predicts running injuries from training logs with machine learning, and identifies which training indicators are associated with a subsequent injury. It uses 74 Dutch middle- and long-distance runners recorded over seven years. The full analysis is in the Jupyter notebook `CO2_Project_Injury_Prediction_Margomenos_Heim.ipynb`.

## Contents

| File / folder | Description |
|---|---|
| `CO2_Project_Injury_Prediction_Margomenos_Heim.ipynb` | Main notebook: data analysis, preparation, feature selection, modelling, evaluation, and nested cross-validation |
| `CO2_Project_Injury_Prediction_Margomenos_Heim.html` | HTML export of the notebook, with code |
| `CO2_Project_Injury_Prediction_Margomenos_Heim_no_code.html` | HTML export of the notebook, without code |
| `environment.yml` | Conda environment with the package versions used for the reported results |
| `data/week_approach_maskedID_timeseries.csv` | Input data, week approach (see [Data](#data)) |
| `CO2_Project_Injury_Prediction_Margomenos_Heim_Presentation.pptx` | Project presentation, PPTX version |
| `CO2_Project_Injury_Prediction_Margomenos_Heim_Presentation.pdf` | Project presentation, PDF version |
| `README.md` | This file |

[Back to top](#readme-top)

## Data

The data is the *week approach* file from the replication data of Lövdal et al. (2021). Each row is one selected event day of one athlete. It summarises the training of the three preceding weeks: 22 features per week, plus 3 mileage ratios. The target is `injury` (1 = injury, 0 = healthy).

**Sources:**
- Original: Lövdal S, den Hartigh R, Azzopardi G. *Replication data for: Injury prediction in competitive runners with machine learning.* DataverseNL, v2.0, 2021. CC0 1.0. https://doi.org/10.34894/UWU9PV
- Mirror: Kaggle, https://www.kaggle.com/datasets/shashwatwork/injury-prediction-for-competitive-runners
- Study: Lövdal S, den Hartigh R, Azzopardi G. Injury prediction in competitive runners with machine learning. *Int J Sports Physiol Perform.* 2021;16(10):1522–1531. https://doi.org/10.1123/ijspp.2020-0518

**Setup:** the notebook reads `data/week_approach_maskedID_timeseries.csv`. If the file is missing, download it from one of the sources above and place it in a `data/` folder next to the notebook.

**Notes on the data:**
- Events were selected with exclusion windows of three weeks around each injury, so the data is not a continuous daily series.
- The injury rate is 1.34 % (575 of 42,798 events). This is a property of the selection, not the daily injury risk of a runner.
- In the source file, the mileage ratios divide by (km + 10⁻⁶). This produces values up to 2·10⁸ when the reference week has no running. The notebook recodes these values (section 2.2).

[Back to top](#readme-top)

## Setup

```bash
conda env create -f environment.yml
conda activate co2-injury-prediction
python -m ipykernel install --user --name co2-injury-prediction
jupyter lab
```

In Jupyter, select the kernel **co2-injury-prediction**. If you run the notebook in another kernel, packages such as `xgboost`, `imbalanced-learn` or `statsmodels` may be missing. Either switch kernels, or install the missing packages into the active kernel from a notebook cell with `%pip install <package>`.

**Package versions.** The reported results were produced with Python 3.15.2, scikit-learn 1.10.0, XGBoost 3.4.2, imbalanced-learn 0.14.2, pandas 3.1.2 and NumPy 2.5.5. `environment.yml` pins these versions. The cross-validation folds depend on the scikit-learn version: `StratifiedGroupKFold(shuffle=True)` assigns folds differently since scikit-learn 1.8. With other versions the numbers can differ from those reported in the notebook.

[Back to top](#readme-top)

## Running

Run all cells from top to bottom (*Kernel → Restart Kernel and Run All Cells*). Approximate run times on a laptop:
- sections 1–7: about 10 minutes, mostly the random-forest hyperparameter search;
- section 8: about 31 minutes for the nested cross-validation, plus the permutation test and the mixed-effects model.

To get a quicker result, you can stop after section 7. Section 8 also needs `statsmodels`, which is included in the environment file.

[Back to top](#readme-top)

## Method

1. **Data analysis:** data quality, class imbalance, heterogeneity between athletes, feature distributions, correlations and outliers.
2. **Preparation:**
   - remove redundant zone features;
   - recode the mileage-ratio artefacts;
   - add per-athlete z-scores that measure the deviation from the athlete's own past level (past rows only, so no future leakage).
3. **Split:** by athlete (`GroupShuffleSplit`): 51 athletes for training, 15 for validation and 8 for testing. All cross-validation is grouped by athlete.
4. **Feature selection:** Minimum-Redundancy-Maximum-Relevance (MRMR) inside the pipelines.
5. **Models:**
   - logistic regression with class weights;
   - random forest;
   - XGBoost.

   Each is tuned with grouped 5-fold cross-validation for PR-AUC (average precision). Imbalance strategies (class weights, undersampling, SMOTE, balanced random forest) are compared in section 5.
6. **Evaluation:**
   - ROC-AUC and PR-AUC;
   - decision thresholds chosen to maximise F2 on the validation set;
   - a single test evaluation with athlete-level bootstrap confidence intervals.
7. **Robustness:**
   - nested grouped cross-validation over all 74 athletes;
   - athlete-level bootstrap CIs and paired model comparisons;
   - a permutation test with labels permuted within athletes;
   - a mixed-effects logistic regression with a random intercept per athlete.

[Back to top](#readme-top)

## Results

Results of the nested cross-validation over all 74 athletes, as mean ± SD over 5 outer folds. The injury rate is 0.013.

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression | 0.650 ± 0.031 | 0.030 ± 0.010 |
| Random forest | 0.666 ± 0.009 | 0.051 ± 0.016 |
| XGBoost | 0.657 ± 0.028 | 0.033 ± 0.007 |
| Mixed-effects logistic regression | 0.661 ± 0.026 | 0.037 ± 0.015 |

**Findings:**
- **Weak but real signal.** All models predict injuries in new athletes better than chance. All athlete-level bootstrap intervals exclude chance, and the permutation test gives p = 0.005.
- **Random forest is best.** It is modestly better than logistic regression: the paired bootstrap intervals of the differences exclude zero. This lead depends on the fold assignment and was not significant in a run with other folds. XGBoost does not differ from logistic regression.
- **Not an early-warning system.** No model is good enough, because most alarms would be false (precision of a few percent).
- **Main indicator.** Both logistic regression and random forest point to exertion and training load above the athlete's usual level.
- **Athletes differ strongly.** The between-athlete standard deviation is about 0.6 on the log-odds scale.
- **Small test set.** The single test set of 8 athletes was too small to distinguish the models. This is why the nested cross-validation was added.

[Back to top](#readme-top)

## Limitations

- Few injuries, and strongly overlapping consecutive rows.
- Event selection with three-week exclusion windows. The results do not transfer directly to day-by-day monitoring, and 7-day-ahead prediction is not possible with this data.
- The results depend on library versions (see [Setup](#setup)).
- Important risk factors are missing, such as injury history, sleep and biomechanics.
- The indicators found are associations, not causes.

[Back to top](#readme-top)

## AI usage

AI assistance was used for evaluation, extended analysis, text revision and formatting. The details are in the **AI Usage** section at the end of the notebook.

[Back to top](#readme-top)

## License

Distributed under [The Unlicense](https://unlicense.org).

[Back to top](#readme-top)


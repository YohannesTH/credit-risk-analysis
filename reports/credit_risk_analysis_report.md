# Credit Risk Analysis and Default Prediction

**Author:** Yohannes T.  
**Project:** Credit Risk Analysis  
**Field:** Data Science and Machine Learning  
**Dataset:** Default of Credit Card Clients — UCI Machine Learning Repository

---

# 1. Executive Summary

This project investigates credit card default risk using historical customer information from the UCI Default of Credit Card Clients dataset. The primary objective was to identify patterns associated with customer default and develop a machine learning model capable of estimating the probability of defaulting on the following month's payment.

The project follows an end-to-end analytical workflow covering data preparation, exploratory data analysis, SQL-based business analysis, feature engineering, machine learning, model interpretation, probability calibration, and error analysis.

The dataset contains 30,000 observations and 25 original columns. The overall default rate is 22.12%, with 6,636 customers classified as defaulters.

Four classification approaches were evaluated: a Dummy Classifier, Logistic Regression, Decision Tree, and Random Forest. A tuned Random Forest achieved the best validation performance based on Precision-Recall AUC (PR-AUC).

The final Random Forest achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 79.04% |
| Precision | 52.42% |
| Recall | 56.58% |
| F1-score | 54.42% |
| ROC-AUC | 78.12% |
| PR-AUC | 56.23% |
| Brier Score | 0.1319 |
| Log Loss | 0.4238 |

Permutation Feature Importance and SHAP analysis consistently identified repayment behaviour as the most influential source of predictive information. In particular, the most influential features included recent repayment status (`pay_0`), maximum historical payment delay (`max_payment_delay`), and the number of delayed months (`num_delayed_months`).

The calibration analysis indicated that predicted probabilities were generally close to observed default frequencies across most probability groups. Error analysis further revealed that the model successfully identified 563 of the 995 actual defaulters in the test dataset, while missing 432.

Overall, the project demonstrates how statistical analysis, SQL, and machine learning can be combined to investigate credit risk. However, the resulting model should be regarded as an analytical prototype rather than a production-ready lending decision system.

# 2. Introduction and Business Problem

## 2.1 Background

Credit risk is the possibility that a borrower will fail to meet their financial obligations. For financial institutions, accurately assessing this risk is important because defaults can result in financial losses, while overly conservative assessments can exclude customers who would otherwise repay their obligations.

Traditional credit risk assessment relies on information such as repayment history, outstanding balances, credit limits, and customer characteristics.

Machine learning provides additional opportunities to identify complex relationships within historical customer data and estimate the probability of future default.

## 2.2 Business Problem

Financial institutions need to distinguish between customers who are likely to meet their future payment obligations and those who may default.

The central problem addressed in this project is:

**Can historical credit card customer information be used to identify patterns associated with future default and develop a model that estimates default risk?**

## 2.3 Project Objectives

The project has the following objectives:

1. Examine customer characteristics and historical repayment behaviour.
2. Identify relationships between customer attributes and default rates.
3. Use SQL to answer relevant business questions.
4. Engineer additional features that summarize customer financial behaviour.
5. Develop and compare multiple classification models.
6. Optimize model hyperparameters using cross-validation.
7. Interpret the model's predictions using feature importance and SHAP.
8. Evaluate the reliability of predicted default probabilities.
9. Investigate false positive and false negative predictions.
10. Communicate analytical findings and limitations.

# 3. Dataset Description

## 3.1 Data Source

The dataset was obtained from the UCI Machine Learning Repository:

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

It contains historical information about credit card customers, including demographic characteristics, credit limits, repayment status, bill amounts, and payment amounts.

## 3.2 Dataset Structure

| Characteristic | Description |
|---|---|
| Observations | 30,000 |
| Original columns | 25 |
| Target variable | `default_payment_next_month` |
| Numerical and categorical predictors | 24 numerical, 3 categorical after feature engineering |
| Missing values | 0 |
| Duplicate rows | 0 |

The original dataset contains an identifier column, which was excluded from model predictors.

## 3.3 Target Variable

The target variable is:

`default_payment_next_month`

| Value | Interpretation |
|---|---|
| 0 | Did not default |
| 1 | Defaulted |

The target distribution is:

| Customer Outcome | Number of Customers | Percentage |
|---|---:|---:|
| Did not default | 23,364 | 77.88% |
| Defaulted | 6,636 | 22.12% |
| Total | 30,000 | 100% |

The dataset is imbalanced because non-defaulters substantially outnumber defaulters. Therefore, accuracy alone is insufficient for evaluating model performance.

## 3.4 Predictor Categories

The original variables include:

**Demographic information**
- `sex`
- `education`
- `marriage`
- `age`

**Credit information**
- `limit_bal`

**Repayment status**
- `pay_0`, `pay_2`, `pay_3`, `pay_4`, `pay_5`, `pay_6`

**Bill amounts**
- `bill_amt1` through `bill_amt6`

**Payment amounts**
- `pay_amt1` through `pay_amt6`

The repayment-status variables represent historical repayment categories. Positive codes indicate repayment delays, while non-positive codes represent other repayment-status categories.

The target concerns default in the following month, while the predictors describe historical customer behaviour. This temporal structure is important when interpreting the modelling results.

# 4. Data Cleaning and Preparation

The initial data preparation process focused on ensuring that the dataset was structurally consistent and suitable for analysis.

The following steps were performed:

1. Loaded the original Excel dataset using Pandas.
2. Standardized column names by removing surrounding whitespace, converting names to lowercase, and replacing spaces with underscores.
3. Checked the dataset dimensions and data types.
4. Examined missing values.
5. Checked duplicate observations.
6. Validated the target variable.
7. Reviewed categorical and numerical variables.

The dataset contained no missing values or duplicate rows.

The target variable was also checked to ensure that it contained only binary values (0 and 1).

The original identifier column, `id`, was excluded from machine learning because it does not represent a meaningful customer risk characteristic.

# 5. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was conducted to understand the dataset, examine customer characteristics, and investigate patterns associated with default.

## 5.1 Overall Default Distribution

The overall default rate was 22.12%.

This indicates that approximately one in five customers in the dataset defaulted on their next payment.

The class imbalance informed the choice of evaluation metrics and model selection strategy.

## 5.2 Default by Gender

| Gender | Default Rate |
|---|---:|
| Male | 24.17% |
| Female | 20.78% |

The observed default rate was higher among male customers in this dataset.

This is a descriptive relationship and should not be interpreted as evidence that gender causes default.

## 5.3 Default by Education

| Education Category | Default Rate |
|---|---:|
| High School | 25.16% |
| University | 23.73% |
| Graduate School | 19.23% |

The observed default rates differed across education categories.

The analysis also retained separate unknown and unspecified categories where present in the original data.

## 5.4 Default by Marital Status

| Marital Status | Default Rate |
|---|---:|
| Others | 26.01% |
| Married | 23.47% |
| Single | 20.93% |
| Unspecified | 9.26% |

The observed default rates varied across marital-status categories.

The unspecified category should be interpreted cautiously because its small or distinct composition may not represent a meaningful customer segment.

## 5.5 Default by Recent Repayment Status

The most recent repayment-status variable, `pay_0`, showed substantial variation in default rates.

| `pay_0` | Default Rate |
|---:|---:|
| -2 | 13.23% |
| -1 | 16.78% |
| 0 | 12.81% |
| 1 | 33.95% |
| 2 | 69.14% |
| 3 | 75.78% |
| 4 | 68.42% |
| 5 | 50.00% |
| 6 | 54.55% |
| 7 | 77.78% |
| 8 | 57.89% |

Positive repayment-status codes were generally associated with higher default rates.

The relationship supports the importance of historical repayment behaviour in credit risk analysis. However, the observed rates for individual categories can be affected by their sample sizes.

## 5.6 Default by Credit Limit

Customers were grouped into credit-limit bands.

| Credit Limit Band | Default Rate |
|---|---:|
| 50,000 or below | 31.79% |
| 50,000–100,000 | 25.80% |
| 100,000–200,000 | 19.48% |
| 200,000–300,000 | 16.05% |
| 300,000–500,000 | 13.36% |
| Above 500,000 | 11.17% |

The observed default rate generally decreased as credit-limit bands increased.

This is an association in the dataset, not evidence that increasing a customer's credit limit reduces default risk.

## 5.7 Default by Delayed Months

The engineered variable `num_delayed_months` was also examined.

| Delayed Months | Default Rate |
|---:|---:|
| 0 | 11.71% |
| 1 | 29.82% |
| 2 | 38.76% |
| 3 | 50.87% |
| 4 | 57.31% |
| 5 | 57.38% |
| 6 | 70.32% |

Customers with more months of delayed repayment generally exhibited higher observed default rates.

This was one of the strongest descriptive patterns identified during EDA.

## 5.8 Bill Amounts and Payment Amounts

The analysis compared average bill amounts and payment amounts between defaulters and non-defaulters.

| Customer Group | Average Bill Amount | Average Payment Amount |
|---|---:|---:|
| Did not default | 45,404.82 | 5,828.24 |
| Defaulted | 43,470.49 | 3,328.22 |

Customers who defaulted had a lower average payment amount than those who did not default.

Average bill amounts were relatively similar between the two groups.

## 5.9 Credit Limit by Default Status

| Customer Group | Average Credit Limit |
|---|---:|
| Did not default | 178,099.73 |
| Defaulted | 130,109.66 |

The average credit limit was lower among customers who defaulted.

This descriptive result is consistent with the credit-limit segmentation analysis.

# 6. SQL Business Analysis

SQLite was used to store the prepared dataset and perform structured business analysis.

The database contained 30,000 customer observations and 32 columns, including the original variables and engineered features.

Ten SQL analyses were implemented to answer relevant business questions.

## 6.1 Business Questions

The SQL analysis addressed:

1. What is the overall default rate?
2. How does default vary by gender?
3. How does default vary by education?
4. How does default vary by marital status?
5. How does default vary by repayment status?
6. How does default vary across credit-limit bands?
7. How does default vary by the number of delayed months?
8. How does default vary by maximum payment delay?
9. How do average bill and payment amounts differ by default status?
10. How does average credit limit differ by default status?

The results were exported into CSV files for further analysis and potential dashboard integration.

## 6.2 Main SQL Findings

The SQL results reinforced several findings from EDA:

- The overall default rate was 22.12%.
- Male customers had a higher observed default rate than female customers.
- High School and University categories had higher observed default rates than Graduate School.
- Customers with more delayed months generally exhibited higher default rates.
- Lower credit-limit bands generally had higher default rates.
- Customers who defaulted had lower average payment amounts and lower average credit limits.

Using both SQL and Python provided complementary approaches to investigating the same business problem.

# 7. Feature Engineering

Feature engineering was performed to create additional variables that summarize historical customer behaviour.

Four features were introduced.

## 7.1 Average Bill Amount

`avg_bill_amt`

Calculated as the average of the six historical bill amounts:

\[
\text{avg\_bill\_amt}
=
\frac{1}{6}\sum_{j=1}^{6}\text{bill\_amt}_j
\]

This feature summarizes the customer's average bill amount across the observed months.

## 7.2 Average Payment Amount

`avg_pay_amt`

Calculated as:

\[
\text{avg\_pay\_amt}
=
\frac{1}{6}\sum_{j=1}^{6}\text{pay\_amt}_j
\]

This feature provides a summary of historical payment amounts.

## 7.3 Maximum Payment Delay

`max_payment_delay`

Calculated by replacing negative repayment-status codes with zero and finding the maximum value across the six repayment-status variables.

This feature summarizes the highest positive delay code observed during the historical period.

It should be interpreted as a summary of the coded repayment status, rather than an exact measurement of the customer's maximum financial delinquency in every possible sense.

## 7.4 Number of Delayed Months

`num_delayed_months`

Calculated by counting the number of repayment-status variables with positive values.

This feature measures how frequently positive repayment-delay codes occurred during the observed period.

The resulting modelling dataset contained 27 predictors:

- 24 numerical features.
- 3 categorical features.

The three categorical predictors were gender, education, and marital status.

# 8. Machine Learning Methodology

## 8.1 Modelling Objective

The modelling task was formulated as binary classification.

The objective was to estimate whether a customer would default on the next payment.

The positive class represents default:

\[
y =
\begin{cases}
1 & \text{Default}\\
0 & \text{No default}
\end{cases}
\]

## 8.2 Train, Validation, and Test Splitting

The dataset was divided using stratified sampling.

| Partition | Observations | Percentage |
|---|---:|---:|
| Training | 21,000 | 70% |
| Validation | 4,500 | 15% |
| Testing | 4,500 | 15% |
| Total | 30,000 | 100% |

Stratification was used to preserve approximately the same target distribution across the three partitions.

A random state of 42 was used to make the split reproducible.

The training data was used to fit models, the validation data was used for model selection and threshold selection, and the test data was used for final evaluation.

## 8.3 Preprocessing

The preprocessing pipeline handled numerical and categorical variables separately.

**Numerical features**

StandardScaler was used for numerical features in the Logistic Regression pipeline.

**Categorical features**

OneHotEncoder was used to transform categorical variables into numerical representations.

A Scikit-learn Pipeline and ColumnTransformer were used to keep preprocessing and model fitting organized.

## 8.4 Models Evaluated

Four modelling approaches were considered.

### Dummy Classifier

The Dummy Classifier served as a baseline.

It predicted the majority class for every observation, providing a reference point for evaluating whether machine learning models offered meaningful predictive improvement.

### Logistic Regression

Logistic Regression was included as a linear classification baseline.

It estimates the probability of the positive class through a logistic function and provides a relatively interpretable modelling approach.

### Decision Tree

A Decision Tree was used to capture nonlinear relationships and interactions between customer characteristics.

The tree was constrained using maximum depth and minimum sample requirements to limit complexity.

### Random Forest

Random Forest was selected as the primary ensemble modelling approach.

It combines predictions from multiple decision trees and can capture nonlinear relationships in the data.

Hyperparameter tuning was performed using randomized search and stratified five-fold cross-validation.

## 8.5 Hyperparameter Tuning

RandomizedSearchCV was used to search across combinations of Random Forest hyperparameters.

The search included:

| Hyperparameter | Candidate Values |
|---|---|
| `n_estimators` | 200, 300, 500 |
| `max_depth` | 5, 8, 10, 15, None |
| `min_samples_split` | 10, 20, 30 |
| `min_samples_leaf` | 5, 10, 20 |
| `max_features` | sqrt, log2 |

The search evaluated 15 randomly selected combinations using five-fold stratified cross-validation.

Average Precision (PR-AUC) was selected as the scoring metric because the dataset contains fewer defaulters than non-defaulters.

The best parameter combination was:

| Parameter | Selected Value |
|---|---|
| `n_estimators` | 500 |
| `max_depth` | 10 |
| `min_samples_split` | 30 |
| `min_samples_leaf` | 5 |
| `max_features` | sqrt |

The best cross-validation PR-AUC was 0.5582.

# 9. Model Comparison and Evaluation

## 9.1 Evaluation Metrics

The following metrics were used:

**Accuracy**

Measures the proportion of all predictions that were correct.

**Precision**

Measures the proportion of predicted defaulters who actually defaulted.

**Recall**

Measures the proportion of actual defaulters correctly identified.

**F1-score**

The harmonic mean of precision and recall.

**ROC-AUC**

Measures the model's ability to rank positive cases above negative cases across classification thresholds.

**PR-AUC**

Measures the relationship between precision and recall across different thresholds.

PR-AUC was particularly important because of the class imbalance.

## 9.2 Validation Results

The following results were obtained using the validation dataset.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy Classifier | 77.89% | 0.00% | 0.00% | 0.00% | 0.5000 | 0.2211 |
| Logistic Regression | 81.33% | 67.90% | 29.55% | 41.18% | 0.7674 | 0.5370 |
| Decision Tree | 82.62% | 74.60% | 32.46% | 45.24% | 0.7611 | 0.5313 |
| Tuned Random Forest | 82.98% | 73.23% | 36.28% | 48.52% | 0.7817 | 0.5701 |

The Dummy Classifier achieved 77.89% accuracy by predicting every customer as a non-defaulter.

However, it failed to identify any actual defaulters.

This demonstrates why accuracy alone can be misleading in imbalanced classification problems.

The tuned Random Forest achieved the highest validation PR-AUC among the evaluated models and was selected for final evaluation.

## 9.3 Classification Threshold Selection

The default classification threshold of 0.5 was not assumed to be optimal.

Instead, the validation precision-recall curve was used to identify a threshold that maximized F1-score.

The selected threshold was:

\[
\text{Threshold}=0.2785
\]

At this threshold, the validation F1-score was 0.5602.

Lowering the threshold increased the number of customers classified as potential defaulters, improving recall while reducing precision.

The selected threshold represents an F1-based trade-off rather than a financially optimized lending decision threshold.

## 9.4 Final Test Results

The selected Random Forest was evaluated on the test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 79.04% |
| Precision | 52.42% |
| Recall | 56.58% |
| F1-score | 54.42% |
| ROC-AUC | 78.12% |
| PR-AUC | 56.23% |

The model achieved a test ROC-AUC of 0.7812 and PR-AUC of 0.5623.

These results indicate that the model learned useful predictive patterns, although its classification performance leaves room for improvement.

## 9.5 Confusion Matrix

At the selected threshold, the test confusion matrix was:

| | Predicted No Default | Predicted Default |
|---|---:|---:|
| Actual No Default | 2,994 | 511 |
| Actual Default | 432 | 563 |

The results correspond to:

- True Negatives: 2,994.
- False Positives: 511.
- False Negatives: 432.
- True Positives: 563.

The model correctly identified 563 of the 995 actual defaulters.

Its recall was therefore 56.58%.

The model also achieved a specificity of approximately 85.42%, meaning that it correctly identified a substantial proportion of customers who did not default.

# 10. Model Interpretation

Model interpretation was conducted using two complementary techniques: permutation feature importance and SHAP.

## 10.1 Permutation Feature Importance

Permutation importance measures how much model performance deteriorates when the values of a feature are randomly shuffled.

The analysis used average precision as the scoring metric.

The most influential features were:

| Feature | Mean Importance |
|---|---:|
| `pay_0` | 0.09335 |
| `max_payment_delay` | 0.01571 |
| `num_delayed_months` | 0.01252 |
| `avg_pay_amt` | 0.00525 |
| `limit_bal` | 0.00493 |
| `pay_5` | 0.00296 |
| `pay_2` | 0.00237 |
| `age` | 0.00217 |
| `pay_4` | 0.00209 |
| `pay_6` | 0.00204 |

The most influential feature was `pay_0`, the most recent repayment-status variable.

Its importance was substantially higher than that of the other predictors.

This indicates that the model relies heavily on recent repayment behaviour when distinguishing between customers with different default risks.

## 10.2 SHAP Analysis

SHAP was used to examine the contribution of individual features to model predictions.

The analysis was performed using a sample of 1,000 validation observations.

The preprocessing pipeline transformed the original 27 predictors into 37 features through one-hot encoding of categorical variables.

The most influential features based on mean absolute SHAP values included:

| Feature | Mean Absolute SHAP Value |
|---|---:|
| `numeric__pay_0` | 0.04378 |
| `numeric__max_payment_delay` | 0.03640 |
| `numeric__num_delayed_months` | 0.02764 |
| `numeric__pay_2` | 0.01644 |
| `numeric__limit_bal` | 0.01251 |
| `numeric__avg_pay_amt` | 0.01211 |
| `numeric__pay_3` | 0.00979 |
| `numeric__pay_amt1` | 0.00825 |
| `numeric__pay_4` | 0.00778 |
| `numeric__pay_amt2` | 0.00645 |

The results were broadly consistent with permutation importance.

Both approaches identified recent repayment status and historical repayment delays as particularly influential.

The SHAP summary plot also indicated general directional patterns:

- Higher repayment-delay codes tended to push predictions toward default.
- Greater historical repayment delays tended to increase predicted default risk.
- Higher credit limits generally tended to push predictions away from default.
- Higher average payment amounts generally tended to push predictions away from default.

These are general patterns across the evaluated sample and do not represent universal rules for every customer.

## 10.3 Interpretation Limitations

The engineered repayment variables are derived from the original repayment-status features.

Consequently, `pay_0`, `max_payment_delay`, and `num_delayed_months` contain overlapping information.

Their importance values should not be interpreted as completely independent contributions.

Furthermore, feature importance and SHAP describe model behaviour. They do not establish causal relationships.

# 11. Probability Calibration

A classification model can rank customers effectively while still producing poorly calibrated probabilities.

Calibration analysis was therefore conducted to examine whether predicted default probabilities corresponded to observed default frequencies.

## 11.1 Brier Score

The Brier score measures the mean squared difference between predicted probabilities and actual outcomes.

The model achieved:

\[
\text{Brier Score}=0.1319
\]

Lower values indicate better probability predictions.

## 11.2 Log Loss

Log loss evaluates the quality of predicted probabilities while penalizing confident incorrect predictions.

The model achieved:

\[
\text{Log Loss}=0.4238
\]

Lower values indicate better performance.

## 11.3 Calibration Curve

A calibration curve was generated using ten quantile-based bins.

The curve compared mean predicted default probabilities with observed default rates.

The resulting curve remained generally close to the perfect-calibration reference line across most probability groups.

Some deviations were observed:

- Certain lower-probability groups showed slight overestimation.
- The higher-probability group showed some underestimation.

The Brier score and log loss were also compared against a constant-probability baseline using the validation-set default prevalence.

| Metric | Constant-Probability Baseline | Random Forest |
|---|---:|---:|
| Brier Score | Approximately 0.1722 | 0.1319 |
| Log Loss | Approximately 0.5283 | 0.4238 |

The Random Forest achieved lower values on both metrics.

Based on these results, no additional probability calibration method was applied.

However, the analysis does not establish that the probabilities will remain calibrated on future populations or different lending environments.

# 12. Error Analysis

Error analysis was conducted to investigate the model's correct and incorrect predictions on the test dataset.

The objective was to understand the characteristics of customers who were misclassified.

## 12.1 Prediction Outcomes

| Prediction Outcome | Number of Customers |
|---|---:|
| True Negative | 2,994 |
| False Positive | 511 |
| False Negative | 432 |
| True Positive | 563 |

There were 943 misclassified observations.

## 12.2 False Positives

False positives are customers predicted to default who did not actually default.

Their average characteristics were:

| Feature | Average |
|---|---:|
| `pay_0` | 0.81 |
| `max_payment_delay` | 2.01 |
| `num_delayed_months` | 2.59 |
| `limit_bal` | 114,951.08 |
| `avg_pay_amt` | 2,271.11 |
| `age` | 35.04 |

These customers generally exhibited more repayment difficulties than correctly identified non-defaulters.

Their historical repayment patterns may have contributed to higher predicted default probabilities, even though they did not default in the observed target period.

## 12.3 False Negatives

False negatives are customers predicted not to default who actually defaulted.

Their average characteristics were:

| Feature | Average |
|---|---:|
| `pay_0` | -0.39 |
| `max_payment_delay` | 0.29 |
| `num_delayed_months` | 0.20 |
| `limit_bal` | 163,518.52 |
| `avg_pay_amt` | 4,079.52 |
| `age` | 36.17 |

An important observation is that these customers had relatively low average repayment-delay indicators.

Their historical behaviour resembled that of many customers who did not default.

This suggests that the model struggles to identify some customers whose historical repayment behaviour does not resemble the typical defaulter profile.

## 12.4 True Negatives

Customers correctly classified as non-defaulters had the following average characteristics:

| Feature | Average |
|---|---:|
| `pay_0` | -0.40 |
| `max_payment_delay` | 0.19 |
| `num_delayed_months` | 0.13 |
| `limit_bal` | 185,561.12 |
| `avg_pay_amt` | 6,567.27 |
| `age` | 35.70 |

These customers generally exhibited healthier repayment patterns than the correctly identified defaulters.

## 12.5 True Positives

Customers correctly classified as defaulters had the following average characteristics:

| Feature | Average |
|---|---:|
| `pay_0` | 1.44 |
| `max_payment_delay` | 2.26 |
| `num_delayed_months` | 3.32 |
| `limit_bal` | 119,165.19 |
| `avg_pay_amt` | 2,423.30 |
| `age` | 36.19 |

These characteristics are consistent with the patterns identified during EDA and model interpretation.

## 12.6 Main Error Analysis Findings

Three important observations emerged:

1. Customers with more repayment difficulties were generally easier for the model to identify as potential defaulters.
2. Some customers with repayment difficulties did not default, producing false positive predictions.
3. Some customers with relatively healthy historical repayment behaviour still defaulted, producing false negatives.

These findings demonstrate that historical repayment patterns are informative but cannot fully explain future default behaviour.

False positives and false negatives may also have different financial consequences.

For example, a false negative could expose a lender to an unexpected default, while a false positive could result in a potentially reliable customer being treated as high-risk.

A real lending application would therefore require a decision threshold based on the institution's financial costs, risk appetite, regulatory obligations, and customer impact.

# 13. Project Limitations

Several limitations should be considered when interpreting the findings.

## 13.1 Historical Dataset

The dataset represents a historical customer population and may not reflect current economic conditions, customer behaviour, or lending practices.

## 13.2 Random Data Splitting

The project used stratified random splitting rather than a time-based validation design.

Although this preserves class proportions, it does not fully simulate the process of predicting default for future customers using only information available at an earlier point in time.

A time-based evaluation would be valuable in future work.

## 13.3 Feature Limitations

The dataset does not contain every factor that may influence default.

Additional information such as income, employment stability, economic conditions, and changes in financial circumstances could provide further predictive value.

## 13.4 Class Imbalance

Defaulters represent only 22.12% of the dataset.

Although PR-AUC, recall, precision, and F1-score were used, the model still misses a substantial proportion of actual defaulters.

## 13.5 Threshold Selection

The classification threshold was selected by maximizing F1-score.

This does not necessarily minimize financial losses or maximize business value.

A lending institution would need to evaluate the relative costs of false positives and false negatives before selecting an operational threshold.

## 13.6 Model Generalization

The model was evaluated on a single random test partition.

The dataset had also been explored during earlier analytical stages. Therefore, the final test results should be interpreted as an evaluation within this project rather than definitive evidence of future generalization.

The test results were used for final performance assessment and error analysis, not for subsequent model tuning.

## 13.7 Interpretability and Fairness

Feature importance and SHAP help explain model behaviour but do not establish that the model is fair or suitable for lending decisions.

Further fairness, stability, and regulatory assessments would be necessary before any real-world deployment.

# 14. Recommendations and Future Improvements

The project provides a foundation for further credit risk analysis.

The following improvements are recommended.

## 14.1 Cost-Sensitive Threshold Selection

Investigate classification thresholds using explicit financial cost assumptions.

This would allow the model to balance missed defaults against incorrectly flagged customers based on business requirements.

## 14.2 Time-Based Validation

Evaluate the model using chronological training and testing periods.

This would provide a more realistic assessment of its ability to predict future default events.

## 14.3 Additional Models

Explore additional algorithms such as:

- Gradient Boosting.
- XGBoost.
- LightGBM.
- HistGradientBoostingClassifier.

These approaches could provide alternative predictive performance and modelling trade-offs.

## 14.4 Fairness Analysis

Evaluate model performance across relevant customer groups.

This should include investigation of potential disparities in false positive rates, false negative rates, and probability calibration.

## 14.5 Model Monitoring

A production-oriented system would require monitoring for:

- Changes in customer behaviour.
- Changes in feature distributions.
- Changes in default rates.
- Predictive performance deterioration.
- Probability calibration drift.

## 14.6 Interactive Dashboard

Develop a Power BI dashboard to communicate the findings to non-technical stakeholders.

The dashboard should present:

1. Portfolio Overview.
2. Customer Risk Segmentation.
3. Repayment Behaviour.
4. Model Performance and Risk Analysis.

This would make the analytical results more accessible and support business-oriented exploration.

# 15. Conclusion

This project demonstrated an end-to-end approach to credit risk analysis using Python, SQL, and machine learning.

The analysis began with data preparation and exploratory investigation of 30,000 credit card customers. SQL was then used to answer business questions about customer demographics, credit limits, and repayment behaviour.

Feature engineering introduced additional measures of historical repayment patterns, which were subsequently used to develop and compare classification models.

The tuned Random Forest achieved the strongest validation PR-AUC and produced the following final test results:

- Accuracy: 79.04%.
- Precision: 52.42%.
- Recall: 56.58%.
- F1-score: 54.42%.
- ROC-AUC: 78.12%.
- PR-AUC: 56.23%.

Permutation importance and SHAP analysis consistently highlighted repayment history as a major source of predictive information.

Calibration analysis indicated that the model's predicted probabilities were generally close to observed default frequencies across most probability groups.

Error analysis revealed that the model could identify many customers with clear repayment difficulties but struggled with some customers who defaulted despite relatively healthy historical repayment patterns.

The main conclusion is that historical repayment behaviour provides valuable information for credit risk assessment, but it is not sufficient to explain every future default.

The resulting model is a useful analytical prototype and a foundation for further work in credit risk modelling. Additional temporal validation, cost-sensitive decision analysis, fairness evaluation, and monitoring would be necessary before considering real-world deployment.

---

# Appendix A: Project Technologies

| Technology | Application |
|---|---|
| Python | Data analysis and modelling |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Seaborn | Exploratory visualization |
| Scikit-learn | Machine learning and evaluation |
| SHAP | Model interpretation |
| SQLite | Database storage |
| SQL | Business analysis |
| Git | Version control |
| GitHub | Project hosting |

# Appendix B: Reproducibility

The project can be reproduced by cloning the repository and installing the required dependencies.

```bash
git clone https://github.com/YohannesTH/credit-risk-analysis.git

cd credit-risk-analysis

python -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

Place the original dataset in:

```text
data/raw/default of credit card clients.xls
```

Run the analytical modules:

```bash
python -m src.analysis
python -m src.database
python -m src.sql_analysis
python -m src.modeling
python -m src.interpretation
python -m src.calibration
python -m src.error_analysis
```

The analysis outputs are stored in the `reports/` directory, while the selected model is saved in `models/`.

---

**Dataset Reference**

Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2), 2473–2480.

UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

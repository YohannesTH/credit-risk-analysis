# Credit Risk Analysis and Default Prediction

## Project Overview

This project investigates credit card default risk using the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository.

The objective is to analyze historical customer information, identify patterns associated with credit default, and develop a machine learning model that estimates the probability of a customer defaulting on their next payment.

The project combines data analysis, SQL, feature engineering, machine learning, and model interpretation to demonstrate an end-to-end credit risk analysis workflow.

## Business Problem

Financial institutions face the challenge of identifying customers who may fail to meet their future credit obligations.

Poor risk assessment can lead to financial losses when customers default. At the same time, incorrectly identifying reliable customers as high-risk can result in missed lending opportunities.

This project explores how historical repayment behaviour, credit limits, demographic characteristics, and payment information can help assess default risk.

### Key Questions

- What proportion of customers defaulted?
- How does default behaviour vary across demographic groups?
- How are repayment delays associated with default?
- Does credit limit relate to default risk?
- Which customer characteristics are most useful for predicting default?
- How effectively can machine learning distinguish between defaulters and non-defaulters?

## Dataset

**Source:** [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

The dataset contains:

- 30,000 customer observations.
- 25 original columns.
- Customer demographic information.
- Credit limits.
- Monthly repayment statuses.
- Monthly bill amounts.
- Monthly payment amounts.
- A binary target indicating default payment in the following month.

### Target Variable

`default_payment_next_month`

| Value | Meaning |
|---|---|
| 0 | Did not default |
| 1 | Defaulted |

The dataset contains 6,636 defaulters and 23,364 non-defaulters, corresponding to an overall default rate of **22.12%**.

## Project Workflow

### 1. Data Cleaning and Preparation

- Loaded the original Excel dataset.
- Standardized column names.
- Checked missing values and duplicate observations.
- Validated the target variable.
- Reviewed the dataset structure and feature types.

### 2. Exploratory Data Analysis

Investigated customer characteristics and repayment behaviour through statistical summaries and visualizations.

Areas explored included:

- Default distribution.
- Credit limit and age distributions.
- Default rates across demographic groups.
- Repayment status patterns.
- Bill amounts and payment amounts.
- Feature correlations.

### 3. Feature Engineering

Created additional features to summarize customer financial behaviour:

| Feature | Description |
|---|---|
| `avg_bill_amt` | Average bill amount across six months |
| `avg_pay_amt` | Average payment amount across six months |
| `max_payment_delay` | Maximum positive repayment-status code |
| `num_delayed_months` | Number of months with positive repayment-status codes |

The engineered repayment features summarize historical repayment behaviour and are derived from the original repayment-status variables.

### 4. SQL Business Analysis

Loaded the dataset into SQLite and used SQL to investigate business questions.

The analysis covered:

- Overall default rate.
- Default by gender.
- Default by education.
- Default by marital status.
- Default by repayment status.
- Default by credit limit bands.
- Default by number of delayed months.
- Default by maximum payment delay.
- Average bill and payment amounts by default status.
- Average credit limits by default status.

### 5. Machine Learning

Developed and compared the following classification approaches:

- Dummy Classifier baseline.
- Logistic Regression.
- Decision Tree.
- Tuned Random Forest.

The modelling dataset contained 27 predictors: 24 numerical features and 3 categorical features.

A stratified 70/15/15 split was used:

| Dataset | Observations |
|---|---:|
| Training | 21,000 |
| Validation | 4,500 |
| Testing | 4,500 |

Numerical features were standardized for Logistic Regression, while categorical features were one-hot encoded.

Random Forest hyperparameters were tuned using randomized search and stratified five-fold cross-validation, with average precision (PR-AUC) as the selection metric.

### 6. Model Evaluation

The tuned Random Forest achieved the best validation PR-AUC among the evaluated models.

Its classification threshold was selected using the validation set by maximizing F1-score.

The selected threshold was **0.2785**.

Final test-set results:

| Metric | Test Result |
|---|---:|
| Accuracy | 79.04% |
| Precision | 52.42% |
| Recall | 56.58% |
| F1-score | 54.42% |
| ROC-AUC | 78.12% |
| PR-AUC | 56.23% |

The confusion matrix at the selected threshold:

| | Predicted: No Default | Predicted: Default |
|---|---:|---:|
| Actual: No Default | 2,994 | 511 |
| Actual: Default | 432 | 563 |

The model identified 563 of the 995 actual defaulters in the test dataset.

### 7. Model Interpretation

Used two complementary techniques:

**Permutation Feature Importance**

Measured how much predictive performance deteriorated when individual features were randomly shuffled.

**SHAP (SHapley Additive exPlanations)**

Examined the contribution of individual features to model predictions.

Both approaches identified repayment behaviour as particularly important.

The most influential features included:

- `pay_0`
- `max_payment_delay`
- `num_delayed_months`
- `pay_2`
- `limit_bal`
- `avg_pay_amt`

The results suggest that recent repayment status and historical repayment delays are strongly associated with predicted default risk.

### 8. Probability Calibration

Evaluated the quality of predicted default probabilities using:

| Metric | Result |
|---|---:|
| Brier Score | 0.1319 |
| Log Loss | 0.4238 |

The calibration curve showed that predicted probabilities were generally close to observed default frequencies across most probability groups.

### 9. Error Analysis

Investigated the model's correct and incorrect predictions on the test dataset.

| Outcome | Customers |
|---|---:|
| True Negatives | 2,994 |
| False Positives | 511 |
| False Negatives | 432 |
| True Positives | 563 |

The analysis showed that some customers with relatively healthy recent repayment histories still defaulted, while some customers with repayment difficulties did not default.

This highlights the uncertainty involved in predicting future credit behaviour.

## Key Findings

1. The overall default rate was 22.12%.
2. Customers with more repayment delays generally exhibited higher default rates.
3. Lower credit limit groups generally had higher observed default rates.
4. Average payment amounts were lower among customers who defaulted.
5. Recent repayment status was the most influential predictor in both permutation importance and SHAP analysis.
6. The tuned Random Forest achieved a test ROC-AUC of 78.12% and PR-AUC of 56.23%.
7. The model's calibration curve was generally close to the perfect-calibration reference line.

## Project Structure

```text
credit-risk-analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── analysis.py
│   ├── database.py
│   ├── sql_analysis.py
│   ├── modeling.py
│   ├── interpretation.py
│   ├── calibration.py
│   └── error_analysis.py
│
├── sql/
│   ├── 01_create_table.sql
│   └── 02_business_questions.sql
│
├── dashboards/
│
├── reports/
│   ├── figures/
│   └── tables/
│
├── models/
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies Used

- **Python:** Data processing, analysis, and machine learning.
- **Pandas and NumPy:** Data manipulation and numerical operations.
- **Matplotlib and Seaborn:** Data visualization.
- **Scikit-learn:** Model development, evaluation, and hyperparameter tuning.
- **SHAP:** Model interpretation.
- **SQLite:** Database management and SQL analysis.
- **Git and GitHub:** Version control.

## Reproducing the Project

Clone the repository:

```bash
git clone https://github.com/YohannesTH/credit-risk-analysis.git
cd credit-risk-analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the original dataset in:

```text
data/raw/default of credit card clients.xls
```

Run the main analysis modules:

```bash
python -m src.analysis
python -m src.database
python -m src.sql_analysis
python -m src.modeling
python -m src.interpretation
python -m src.calibration
python -m src.error_analysis
```

## Limitations

- The dataset represents historical credit card customers and may not reflect current lending environments.
- The model was evaluated on a random stratified split rather than a time-based validation design.
- Historical associations do not establish causal relationships.
- The selected classification threshold reflects an F1-based optimization, not a complete financial cost-benefit analysis.
- The model does not incorporate all potentially relevant information about customer income, employment, economic conditions, or changing financial circumstances.
- Calibration and predictive performance on this dataset do not guarantee performance on new populations or future periods.

## Future Improvements

- Develop an interactive Power BI dashboard.
- Explore cost-sensitive threshold selection.
- Evaluate model stability across different customer groups.
- Investigate time-based validation.
- Explore additional classification and ensemble methods.
- Assess model fairness and monitoring requirements.

## Author

**Yohannes T.**

BSc Applied Mathematics | Data Science and Machine Learning

GitHub: [YohannesTH](https://github.com/YohannesTH)

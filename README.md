# CrediSense — Credit Card Default Prediction

An end-to-end Machine Learning project that predicts the probability of credit card payment default using customer demographic information, credit limits, repayment history, billing statements, and previous payment amounts.

**Selected Model:** Tuned Random Forest Classifier  
**Application:** Streamlit  
**Problem Type:** Binary Classification

---

## Live Demo

## Live Demo

[Open Credit Card Default Prediction App](https://credit-card-default-prediction-br6fxtbaseafyixm4icryc.streamlit.app/)

## Project Overview

Credit card payment defaults create financial risks for banks and financial institutions. This project explores how machine learning can help identify customers who may be at risk of defaulting on their next month's payment.

The model produces a default probability and classifies customers into:

- **0 — No Default**
- **1 — Default**

This is an academic machine learning project, not a production credit-scoring system.

## Dataset Information

- **Dataset:** Default of Credit Card Clients
- **Source:** UCI Machine Learning Repository
- **Original dataset:** 30,000 records
- **Sample used:** 8,000 records
- **Original columns:** 25
- **Model input features:** 23
- **Target:** `default payment next month`

The dataset represents credit card clients in Taiwan.

### Target Distribution

| Class | Records | Percentage |
|---|---:|---:|
| No Default (0) | 6,230 | 77.875% |
| Default (1) | 1,770 | 22.125% |

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- XGBoost and LightGBM
- Joblib
- Streamlit
- Jupyter Notebook

## Machine Learning Workflow

1. Data Understanding
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Post-Cleaning EDA
5. Data Preprocessing
6. Train-Test Splitting
7. Model Building
8. Hyperparameter Tuning
9. Model Comparison
10. Classification Threshold Analysis
11. Feature Importance Analysis
12. Final Model Evaluation
13. Interactive Streamlit Application

## Data Preprocessing

The following operations were performed:

- Removed customer ID from model input features.
- Consolidated education categories.
- Checked missing values and duplicate records.
- Separated independent variables and target.
- Performed stratified train-test splitting.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used preprocessing pipelines with classification models.

### Train-Test Split

| Dataset | Records |
|---|---:|
| Training | 6,400 |
| Testing | 1,600 |

After one-hot encoding, the feature representation contained 84 columns.

## Model Comparison

A total of 13 classification models were evaluated:

1. Logistic Regression
2. Balanced Logistic Regression
3. Decision Tree
4. Tuned Decision Tree
5. Random Forest
6. Tuned Random Forest
7. Gradient Boosting
8. Tuned Gradient Boosting
9. XGBoost
10. Tuned XGBoost
11. LightGBM
12. Extra Trees Classifier
13. Support Vector Machine (SVM)

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

## Final Model Performance

**Selected Model: Tuned Random Forest Classifier**

The Tuned Random Forest achieved the highest F1-score among the evaluated models at the 0.50 classification threshold.

| Metric | Score |
|---|---:|
| Accuracy | 77.50% |
| Precision | 49.30% |
| Recall | 59.89% |
| F1-score | 54.08% |
| ROC-AUC | 76.73% |
| PR-AUC | 52.27% |

### Confusion Matrix

| | Predicted No Default | Predicted Default |
|---|---:|---:|
| Actual No Default | 1,028 | 218 |
| Actual Default | 142 | 212 |

The model identified 212 out of 354 actual defaulters in the test set.

### Model Evaluation Visualizations

**Confusion Matrix**

![Confusion Matrix](reports/figures/final_confusion_matrix.png)

**ROC Curve**

![ROC Curve](reports/figures/roc_curve.png)

**Precision-Recall Curve**

![Precision Recall Curve](reports/figures/precision_recall_curve.png)

**Feature Importance**

![Feature Importance](reports/figures/feature_importance.png)

## Feature Importance Analysis

Two feature importance techniques were explored:

- **Impurity-Based Feature Importance:** Measures feature contribution to impurity reduction in Random Forest trees.
- **Permutation Feature Importance:** Measures the change in model performance after randomly shuffling individual features.

Key findings:

- `PAY_0` was the most important feature.
- `PAY_2` was another highly influential feature.
- Repayment history features showed strong predictive importance.
- Payment amount features also contributed to predictions.

These are predictive associations, not causal relationships.

## Streamlit Application

The project includes an interactive application called **CrediSense — Credit Risk Intelligence**.

Application functionality:

- Single-customer credit default prediction.
- Customer information input.
- Default probability estimation.
- Low, Medium, and High risk presentation.
- Model information and decision threshold display.
- Input validation.

The application uses the saved model bundle and does not retrain the model during prediction.

## Project Structure

Credit-Card-Default-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── processed/
│       └── credit_card_default_cleaned.csv
│
├── models/
│   ├── credit_card_default_model.pkl
│   ├── logistic_regression_comparison.csv
│   └── model_comparison_results.csv
│
├── notebooks/
│   ├── data_understanding.ipynb
│   ├── data_cleaning.ipynb
│   ├── post_cleaning_eda.ipynb
│   ├── data_preprocessing.ipynb
│   └── model_building.ipynb
│
├── reports/
│   └── figures/
│       ├── feature_importance.png
│       ├── feature_importance_comparison.png
│       ├── final_confusion_matrix.png
│       ├── precision_recall_curve.png
│       └── roc_curve.png
│
├── .gitignore
├── README.md
└── requirements.txt


### 1. Clone the repository

```bash
git clone https://github.com/sathishmadugula/Credit-Card-Default-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Credit-Card-Default-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Streamlit

```bash
python -m streamlit run app/app.py
```

## Model Limitations

- Only 8,000 records from the original 30,000-record dataset were used.
- The dataset represents clients in Taiwan, not Indian customers.
- Positive-class precision and recall indicate scope for improvement.
- The test set was reused during model comparison, threshold analysis, and feature importance evaluation.
- Therefore, reported test metrics are exploratory and not an independent estimate of generalization performance.
- The model has not been validated for real-world financial decision-making.

## Future Improvements

- Evaluate using an untouched holdout dataset.
- Apply nested cross-validation.
- Improve minority-class prediction performance.
- Explore additional feature engineering techniques.
- Perform independent validation on unseen data.
- Investigate model explainability and calibration.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for credit card default prediction, covering data understanding, preprocessing, model comparison, hyperparameter tuning, threshold analysis, feature importance, and interactive application development.

The Tuned Random Forest Classifier was selected based on its F1-score performance in the experiments conducted.

---

**Disclaimer:** This project is developed for academic and demonstration purposes only. Predictions should not be used as the sole basis for real-world lending or financial decisions.
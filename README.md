# Datheon Python Internship: Machine Learning Projects

Four end-to-end machine learning projects built with Python and scikit-learn. Each task is a self-contained Jupyter notebook (run in Google Colab) with preprocessing, model training, evaluation metrics and plots.

## Repository Contents

| Task | Notebook | Topic |
|------|----------|-------|
| 1 | `task1_iris_classification.ipynb` | Multi-class classification (Iris) |
| 2 | `task2_housing_regression.ipynb` | House price regression (OLS, Ridge, Lasso) |
| 3 | `task3_churn_classifier.ipynb` | Customer churn prediction (Random Forest, XGBoost) |
| 4 | `task4_sentiment_tfidf.ipynb` | NLP sentiment analysis (TF-IDF) |

---

## Task 1: Multi-Class Benchmark Classification (Iris)

**Goal:** Classify iris flowers into three species and benchmark two models.

- **Data:** Iris dataset (150 samples, 4 features) loaded from scikit-learn.
- **Steps:** exploratory pairplot, 80/20 stratified split, `StandardScaler` (fitted on training data only), Logistic Regression vs Decision Tree.
- **Outputs:** classification report, confusion matrix heatmaps, 2D decision boundary plots (petal length vs petal width).

| Model | Test Accuracy |
|-------|---------------|
| Logistic Regression | 0.933 |
| Decision Tree | 0.967 |

**Takeaway:** Setosa is separated perfectly; all errors are between versicolor and virginica. With only 30 test samples, one extra mistake changes accuracy by about 3.3%, so the gap between models is small.

---

## Task 2: Real Estate Housing Price Prediction (Ridge & Lasso)

**Goal:** Predict median house value on the California Housing dataset and compare OLS, Ridge (L2) and Lasso (L1).

- **Data:** California Housing CSV (20,640 districts, includes missing `total_bedrooms` and the categorical `ocean_proximity`).
- **Feature engineering:** per-household ratios (rooms, bedrooms, population) and mean-centred interaction terms (income x rooms, income x age, latitude x longitude).
- **Multicollinearity:** correlation heatmap and VIF analysis; raw count columns replaced by ratios, interaction terms centred (max VIF about 10).
- **Preprocessing:** median imputation, `StandardScaler`, one-hot encoding, all inside a `Pipeline`.
- **Tuning:** 5-fold `GridSearchCV` over alpha values for Ridge and Lasso.
- **Outputs:** predicted vs actual plots, residual distributions, coefficient comparison.

| Model | RMSE ($) | MAE ($) | R² |
|-------|----------|---------|-----|
| OLS | 71,326 | 51,105 | 0.612 |
| Ridge (L2) | 71,328 | 51,107 | 0.612 |
| Lasso (L1) | 71,327 | 51,106 | 0.612 |

**Takeaway:** With 16k training rows and about 15 features, regularisation gives almost no gain over OLS. Residuals widen at higher prices and the target is capped at $500k, so a non-linear model (e.g. gradient boosting) would likely do better.

---

## Task 3: Predictive Customer Churn Classifier (Random Forest & XGBoost)

**Goal:** Predict telecom customer churn with a ROC-AUC above 0.80, despite class imbalance (about 27% churn).

- **Data:** Telco Customer Churn (7,043 customers, 21 columns).
- **Cleaning:** `TotalCharges` converted to numeric, 11 blank values imputed with the median.
- **Preprocessing:** `OneHotEncoder` for categorical features, scaling for numeric features.
- **Imbalance handling:** SMOTE for Random Forest (applied inside the pipeline so it only touches training folds); `scale_pos_weight` class weighting for XGBoost.
- **Evaluation:** 5-fold stratified cross-validation, then hold-out test set.
- **Outputs:** ROC curves, confusion matrices, top 10 feature importances.

| Model | Imbalance method | Test ROC-AUC | Churn Recall |
|-------|------------------|--------------|--------------|
| Random Forest | SMOTE | 0.835 | 0.66 |
| XGBoost | Class weighting | 0.841 | 0.77 |

**Takeaway:** Both models pass the 0.80 target. XGBoost catches more churners (higher recall) at the cost of more false alarms. Key drivers include contract type, tenure, fibre-optic internet and payment method.

---

## Task 4: NLP Sentiment Classification (TF-IDF)

**Goal:** Classify movie reviews as positive or negative.

- **Data:** IMDB reviews dataset (about 50,000 reviews, balanced classes).
- **Text cleaning:** lowercasing, HTML tag removal, punctuation removal, stopword removal (negations like "not" are kept), tokenization and lemmatization with NLTK.
- **Features:** `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))`, fitted on training data only.
- **Models:** Multinomial Naive Bayes and Logistic Regression.
- **Outputs:** accuracy benchmarks, confusion matrices, most influential positive and negative words, and a `predict_sentiment()` helper with an optional interactive tester.

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Multinomial Naive Bayes | 86.1% | 0.852 | 0.875 | 0.863 |
| Logistic Regression | 89.5% | 0.889 | 0.904 | 0.896 |

**Example:**
```python
predict_sentiment("It was not good at all.")
# ('Negative', 0.978)
```

**Takeaway:** Logistic Regression beats Naive Bayes by about 3.4 points, since Naive Bayes treats words as independent.

---

## How to Run

1. Open a notebook in [Google Colab](https://colab.research.google.com) (**File > Upload notebook**).
2. Install extra libraries where needed:
   - Task 3: `!pip install -q xgboost imbalanced-learn`
3. Run all cells (**Runtime > Run all**).

Datasets are either loaded from scikit-learn or downloaded automatically from public sources when no local file is found. To use your own copy, upload the CSV through Colab's file panel.

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, NLTK, Matplotlib, Seaborn.

## Author

Jesmon Dias

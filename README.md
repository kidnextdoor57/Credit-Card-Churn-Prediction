# Credit Card Customer Churn Prediction

A machine learning project that predicts which credit card customers are likely to leave (churn) a bank. Five classifiers are compared with cross-validation, and the best performer, a **CatBoost** classifier, is trained inside a scikit-learn pipeline and evaluated on a held-out test set with a focus on how well it catches churners.

Because only about 16% of customers churn, the project goes beyond accuracy and reports churn-class precision, recall, F1, a confusion matrix, and the Matthews correlation coefficient (MCC). The notebook also checks for disguised missing values and data leakage, and uses permutation importance to show which customer behaviors drive the predictions.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Possible Improvements](#possible-improvements)
- [Acknowledgements](#acknowledgements)

## Overview

| | |
|---|---|
| **Task** | Binary classification: will a customer churn (`is_churn = 1`) or stay (`0`)? |
| **Challenge** | Imbalanced classes (about 16% churn) and `Unknown` labels that hide missing values in three columns |
| **Models compared** | XGBoost, Decision Tree, Random Forest, Histogram Gradient Boosting, CatBoost |
| **Final model** | `CatBoostClassifier` inside a scikit-learn `Pipeline` |
| **Evaluation** | Cross-validated precision and ROC-AUC; test-set accuracy, churn precision, recall and F1, confusion matrix, MCC; permutation importance |
| **Notebook** | `notebooks/credit_card_churn.ipynb` |
| **Reusable code** | `src/features/preprocessing.py` (preprocessing pipeline) |

Losing customers is expensive for a bank, and it is much cheaper to keep an existing customer than to win a new one. A model that flags customers at risk of churning lets the bank step in early with offers or outreach.

## Dataset

**Source:** [Credit Card Customers on Kaggle](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) (file: `BankChurners.csv`)

- **Customers:** 10,127
- **Churn rate:** about 16% (roughly 1,627 churned vs. 8,500 existing customers)
- **Target:** `is_churn`, built from `Attrition_Flag` (`1` = `Attrited Customer`, `0` = `Existing Customer`)
- **Features used:** 19

### Features

| Group | Columns |
|---|---|
| **Demographics** | `Customer_Age`, `Gender`, `Dependent_count`, `Education_Level`, `Marital_Status`, `Income_Category` |
| **Account details** | `Card_Category`, `Months_on_book`, `Total_Relationship_Count`, `Months_Inactive_12_mon`, `Contacts_Count_12_mon` |
| **Credit and spending behavior** | `Credit_Limit`, `Total_Revolving_Bal`, `Avg_Open_To_Buy`, `Total_Amt_Chng_Q4_Q1`, `Total_Trans_Amt`, `Total_Trans_Ct`, `Total_Ct_Chng_Q4_Q1`, `Avg_Utilization_Ratio` |

> The raw Kaggle file also contains `CLIENTNUM` (a customer ID, not a predictive feature) and two pre-computed `Naive_Bayes_Classifier_...` columns. They are not real features, so they are excluded from modeling.

### Disguised missing values

The data has no true null values, but three categorical columns use the label `Unknown` to hide missing information:

| Column | `Unknown` rows | Share of data | Churn rate when `Unknown` | Churn rate when known |
|---|---:|---:|---:|---:|
| `Education_Level` | 1,519 | 15.0% | 16.9% | 15.9% |
| `Income_Category` | 1,112 | 11.0% | 16.8% | 16.0% |
| `Marital_Status` | 749 | 7.4% | 17.2% | 16.0% |

Customers with an `Unknown` label churn only slightly more often than customers with a known value, so the missing labels do not carry a strong churn signal on their own.

To run the notebook, download `BankChurners.csv` from the Kaggle link above and place it in the `data/` folder. Please check the dataset's page on Kaggle for its license and attribution terms.

## Approach

1. **Load the data** from `BankChurners.csv` with pandas and work on a copy of the original dataframe.
2. **Prepare the columns.** Drop the identifier and the two `Naive_Bayes_Classifier_...` columns, and turn `Attrition_Flag` into the binary target `is_churn`.
3. **Look for disguised missing values.** Count `Unknown` labels in the categorical columns and compare the churn rate of unknown and known rows.
4. **Check for data leakage.** Each column is tested on its own with a shallow decision tree (`max_depth=3`) using 5-fold stratified cross-validation, and any column whose single-feature ROC-AUC is suspiciously high (above 0.86) is flagged. Column names are also searched for target-like words (`attrition`, `label`, `outcome`, `target`).
5. **Preprocess the features** with a scikit-learn `ColumnTransformer` inside a `Pipeline`. This logic lives in `src/features/preprocessing.py` (the `create_preprocessing` function), so it is kept separate from the notebook and can be reused:
   - columns are split by type: numeric (`int` / `float`) and categorical (`object`)
   - the customer ID and the two `Naive_Bayes_Classifier_...` columns are excluded
   - `Card_Category` is handled on its own, using the fixed order Blue, Silver, Gold, Platinum
   - missing values handled with `SimpleImputer`
   - numeric features scaled with `StandardScaler`
   - the other categorical features encoded with `OneHotEncoder`
   - a small custom `Dropper` transformer (a scikit-learn `BaseEstimator` / `TransformerMixin`) removes a given list of columns
6. **Split the data** into training and test sets, holding out 20% (2,026 customers, 325 of them churners) for testing.
7. **Compare five classifiers** (XGBoost, Decision Tree, Random Forest, Histogram Gradient Boosting, CatBoost) with cross-validation, scoring each on mean precision and ROC-AUC.
8. **Train the final model**, a CatBoost classifier, as the last step of the pipeline.
9. **Evaluate on the test set** with a classification report, confusion matrix, and MCC.
10. **Explain the model** with permutation importance, measured as the drop in ROC-AUC when a feature is shuffled.

```python
cat = CatBoostClassifier(random_state=43, verbose=100)
piper = Pipeline(steps=[('prep', preprocessed),
                        ('modelz', cat)])
```

## Results

### Model comparison

Mean cross-validation scores on the training data, sorted by precision (churn class):

| Model | Mean CV precision | Mean CV ROC-AUC |
|---|---:|---:|
| **CatBoost** | **0.975** | **0.994** |
| Histogram Gradient Boosting | 0.971 | 0.993 |
| XGBoost | 0.967 | 0.992 |
| Random Forest | 0.943 | 0.987 |
| Decision Tree | 0.667 | 0.873 |

CatBoost scored highest on both metrics and was chosen as the final model. The three boosting models are close to each other, and the single Decision Tree is far behind, as expected, since the ensemble models combine many trees.

### Final model (CatBoost) on the test set

Test set: 2,026 customers (1,701 existing, 325 churned).

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Existing customer (0) | 0.976 | 0.990 | 0.983 | 1,701 |
| **Churned customer (1)** | **0.944** | **0.874** | **0.907** | 325 |
| Accuracy | | | 0.971 | 2,026 |
| Macro average | 0.960 | 0.932 | 0.945 | 2,026 |
| Weighted average | 0.971 | 0.971 | 0.971 | 2,026 |

**Matthews correlation coefficient (MCC): 0.891**

Confusion matrix:

| | Predicted: stays | Predicted: churns |
|---|---:|---:|
| **Actual: stays** | 1,684 | 17 |
| **Actual: churns** | 41 | 284 |

How to read the results:

- The model catches **284 of the 325 churners** (87.4% recall), and about **94.4% of the customers it flags** really do churn (precision).
- It raises only **17 false alarms** among 1,701 loyal customers, and misses 41 churners.
- Overall accuracy is 97.1%, but accuracy alone can be misleading here: a model that predicted "existing customer" for everyone would already be right about 84% of the time. That is why the churn class is evaluated separately, and MCC (0.891) gives a single balanced score that accounts for both classes.

### Feature importance

Permutation importance shows how much the model's ROC-AUC drops when a single feature is shuffled.

![Permutation importance](images/permutation_importance.png)

- **`Total_Trans_Ct`** (roughly 0.22) and **`Total_Trans_Amt`** (roughly 0.09) dominate. How often and how much a customer uses the card matters far more than anything else.
- Every other feature, including `Total_Relationship_Count`, `Total_Amt_Chng_Q4_Q1`, `Total_Revolving_Bal` and `Total_Ct_Chng_Q4_Q1`, is below about 0.01.
- Demographic features such as `Customer_Age` and marital status contribute very little.

## Project Structure

```
Credit-Card-Churn-Prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── notebooks/
│   └── credit_card_churn.ipynb    # main notebook
├── src/
│   └── features/
│       └── preprocessing.py       # preprocessing pipeline (create_preprocessing)
├── data/
│   └── BankChurners.csv           # dataset (download from Kaggle)
├── catboost_info/                 # CatBoost training logs (auto-generated)
└── images/
    └── permutation_importance.png
```

| Folder / file | What it holds |
|---|---|
| `notebooks/` | The analysis notebook: data checks, model comparison, final model and evaluation |
| `src/features/` | Reusable preprocessing code, kept out of the notebook |
| `data/` | The raw dataset (not redistributed here, see the Dataset section) |
| `catboost_info/` | Files CatBoost writes while training (loss curves, logs). Safe to delete; they are regenerated on each run |
| `images/` | Figures used in this README |

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/kidnextdoor57/Credit-Card-Churn-Prediction.git
   cd Credit-Card-Churn-Prediction
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download `BankChurners.csv` from [Kaggle](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) and place it in the `data/` folder. The notebook sits in `notebooks/`, so it loads the file with a relative path that goes up one level:

   ```python
   df_train = pd.read_csv('../data/BankChurners.csv')
   ```

4. Launch Jupyter and run all cells from top to bottom:

   ```bash
   jupyter notebook notebooks/credit_card_churn.ipynb
   ```

## Requirements

- Python 3.9+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- scipy
- catboost
- xgboost
- jupyter

Install everything with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy catboost xgboost jupyter
```

## Possible Improvements

- Choose the **decision threshold** from business costs. For example, accept lower precision to catch more churners if a retention offer is cheap, then report how precision and recall change at that threshold.
- Tune the hyperparameters of CatBoost and the other boosting models, or handle the imbalance with class weights.
- Add SHAP plots to show not only which features matter, but in which direction they push the churn prediction.
- Check probability calibration if the predicted probabilities will be used to rank customers by risk.
- Try feature engineering, such as ratios between spending and credit limit.
- Test the model on newer data, since customer behavior can change over time.

## Acknowledgements

- Dataset: [Credit Card Customers](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) on Kaggle by Sakshi Goyal.
- Models from [scikit-learn](https://scikit-learn.org/), [CatBoost](https://catboost.ai/), and [XGBoost](https://xgboost.ai/).

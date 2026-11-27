# Rain in Australia — Binary Classification with Machine Learning

## Problem Statement

The objective of this project is to build, evaluate, and compare five supervised machine learning classification models to predict whether it will rain the next day (`RainTomorrow`: `Yes` / `No`) across various weather stations in Australia, using historical daily meteorological observations.

## Dataset Description

* **Dataset Name & Source:** Rain in Australia (`weatherAUS.csv`) — Kaggle (originally sourced from the Australian Bureau of Meteorology).

* **Why Selected:** It is a realistic, large-scale binary classification dataset that satisfies all assignment criteria: it exceeds the 12-feature and 1,000-instance minimums, contains substantial missing values across both numerical and categorical attributes, exhibits notable class imbalance, and requires structured preprocessing.

* **Dimensions:** 145,460 raw instances and 23 columns (22 features + 1 target). After dropping 3,267 rows with missing target values (`RainTomorrow`), **142,193 instances** remain. No duplicate rows were found (`0` duplicates).

* **Target Variable:** `RainTomorrow` — Binary (`No` = 0, `Yes` = 1).

* **Feature Types (24 features after extracting `Year`, `Month`, `Day` from `Date`):**

  * **Numerical (19):** `MinTemp`, `MaxTemp`, `Rainfall`, `Evaporation`, `Sunshine`, `WindGustSpeed`, `WindSpeed9am`, `WindSpeed3pm`, `Humidity9am`, `Humidity3pm`, `Pressure9am`, `Pressure3pm`, `Cloud9am`, `Cloud3pm`, `Temp9am`, `Temp3pm`, `Year`, `Month`, `Day`.

  * **Categorical (5):** `Location`, `WindGustDir`, `WindDir9am`, `WindDir3pm`, `RainToday`.

* **Missing Values:** Significant missingness exists across multiple columns (e.g., `Sunshine`: 69,835; `Evaporation`: 62,790; `Cloud3pm`: 59,358; `Cloud9am`: 55,888; `Pressure9am`: 15,065).

* **Class Distribution (Imbalance):**

  * `No` (Class 0): **110,316** instances (**77.58%**)

  * `Yes` (Class 1): **31,877** instances (**22.42%**)

  * Because of this \~3.46:1 imbalance, accuracy alone is insufficient; AUC, Precision, Recall, F1-Score, and MCC are evaluated alongside Accuracy.

## Data Preprocessing & Experimental Setup

* **Train-Test Split:** 80:20 stratified split (`113,754` training rows, `28,439` test rows) using `random_state=42` to preserve the 77.58% / 22.42% class distribution.

* **Leakage Prevention:** All imputers, scalers, and encoders were wrapped in a `ColumnTransformer` and fitted **exclusively on `X_train`**, then applied to `X_test`.

* **Numerical Pipeline:** Median imputation (`SimpleImputer(strategy='median')`) followed by `StandardScaler()`.

* **Categorical Pipeline:** Mode imputation (`SimpleImputer(strategy='most_frequent')`) followed by `OneHotEncoder(handle_unknown='ignore')`, producing 118 final encoded features.

## Repository Structure

```
rupayan_2026ct05125/
├── requirements.txt
├── README.md
├── test_data.csv
├── model_comparison.png
└── model/
    ├── 2026CT05125.ipynb
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    └── random_forest.pkl


```

## Execution Instructions

1. Clone the repository and navigate to the project directory:

   ```
   git clone https://github.com/2026CT05125/rupayan_2026ct05125.git
   cd rupayan_2026ct05125
   
   
   ```

2. Install the required dependencies:

   ```
   pip install -r requirements.txt
   
   
   ```

3. Run the training and evaluation pipeline (ensure `weatherAUS.csv` is in the project root directory):

   ```
   python model/2026CT05125.ipynb
   
   
   ```

## GitHub Repository Link

`https://github.com/2026CT05125/rupayan_2026ct05125`

## Models Used & Evaluation Metrics Comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Logistic Regression** | 0.8493 | 0.8721 | 0.7340 | 0.5137 | 0.6044 | 0.5274 | 
| **Decision Tree** | 0.8404 | 0.8458 | 0.7190 | 0.4728 | 0.5705 | 0.4934 | 
| **kNN** | 0.8499 | 0.8633 | 0.7566 | 0.4872 | 0.5927 | 0.5244 | 
| **Naive Bayes** | 0.6612 | 0.7523 | 0.3688 | 0.7186 | 0.4874 | 0.3054 | 
| **Random Forest (Ensemble)** | 0.8515 | 0.8773 | 0.7968 | 0.4533 | 0.5779 | 0.5250 | 

## Visualization (Graph Representation)

## Observations on Model Performance

| ML Model Name | Observation about model performance | 
| ----- | ----- | 
| **Logistic Regression** | Delivered the strongest overall balance on the imbalanced minority class (`RainTomorrow = Yes`), achieving the highest **F1-Score (0.6044)** and **MCC (0.5274)** alongside strong Accuracy (0.8493) and AUC (0.8721). Its linear decision boundary generalizes well across the 118 standardized and one-hot encoded features with fast training time (\~3.2s). | 
| **Decision Tree** | Achieved solid baseline performance (Accuracy: 0.8404, AUC: 0.8458), though capping `max_depth=10` to control overfitting resulted in slightly lower Recall (0.4728) and MCC (0.4934) compared to ensemble and linear models. | 
| **kNN** | Performed competitively (Accuracy: 0.8499, Precision: 0.7566, F1: 0.5927) because `StandardScaler` normalized distance calculations. However, inference over 113k training points in 118 dimensions was the slowest (\~41s), limiting scalability. | 
| **Naive Bayes** | Achieved the highest **Recall (0.7186)**, catching the most rainy days, but suffered from very low Precision (0.3688) and Accuracy (0.6612). This is expected because Gaussian Naive Bayes assumes feature independence and Gaussian distributions, which are violated by correlated weather variables (e.g., `Temp9am`/`Temp3pm`, `Humidity`, `Pressure`) and sparse one-hot encoded categoricals. | 
| **Random Forest (Ensemble)** | Achieved the highest **Accuracy (0.8515)**, **AUC (0.8773)**, and **Precision (0.7968)** by aggregating 100 trees to reduce variance. However, at the default 0.50 probability threshold under class imbalance, it was conservative in predicting rain (Recall: 0.4533), slightly lowering its F1 (0.5779) relative to Logistic Regression. | 
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** for overall ranking and discrimination (**highest AUC: 0.8773 and Accuracy: 0.8515**), closely followed by **Logistic Regression** if prioritizing default-threshold minority-class balance (**highest F1: 0.6044 and MCC: 0.5274**). Tuning Random Forest's classification threshold (e.g., from 0.50 to \~0.35) would further improve its Recall and F1 given its superior AUC. | 

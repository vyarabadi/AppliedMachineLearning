# Disease Prediction Using Machine Learning
ITCS 5154 — Applied Machine Learning | UNC Charlotte

## Overview
Reproduces and extends the ML pipeline from Alanazi (2022) to predict 41 chronic diseases from binary symptom data. Trains and compares Logistic Regression, Random Forest, SVM, and XGBoost on a perfectly balanced Kaggle dataset.

## Dataset

Source: Kaggle — Disease Prediction Using Machine Learning
4,920 training rows | 42 test rows
132 binary symptom features → 41 disease classes
Perfectly balanced (120 samples/class)


## Pipeline

EDA — class distribution, symptom frequency, co-occurrence heatmap
Feature selection — chi-squared test (132 → 80 features)
Model training — LR, Random Forest, SVM (RBF), XGBoost
Cross-validation — 5-fold stratified CV
Evaluation — accuracy, precision, recall, macro F1

## How to Run
bashpip install numpy pandas matplotlib seaborn scikit-learn xgboost
Place Training.csv and Testing.csv in the same directory, then run all cells in disease_prediction_final.ipynb.

## References

Alanazi, R. (2022). Healthcare (MDPI). https://www.mdpi.com/2227-9032/10/11/2169
Jindal et al. (2021). IOP Conference Series.
Roopa et al. (2023). IEEE ICTACS.

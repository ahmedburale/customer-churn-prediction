# Customer Churn Prediction with Python

## Project Overview

This project builds an end to end customer churn prediction pipeline using Python and machine learning. The goal is to predict which telecom customers are most likely to churn and turn the model output into a business ready customer risk scoring system.

## Dataset

The project uses the IBM Telco Customer Churn dataset loaded from a public GitHub URL.

The dataset contains 7,043 customer records and 21 original columns. Each row includes customer demographics, service information, billing details, contract type, and churn status.

## Tools and Libraries

Python  
pandas  
NumPy  
matplotlib  
seaborn  
scikit learn  
XGBoost  
Jupyter Notebook  
PyCharm  

## Project Steps

1. Loaded the IBM Telco Customer Churn dataset
2. Cleaned the TotalCharges column by converting it to numeric values
3. Converted Churn from Yes and No labels into numeric values
4. Removed customerID because it has no predictive value
5. Explored churn patterns using charts and summary statistics
6. Created new features including tenure_group and avg_monthly_spend
7. One hot encoded categorical columns
8. Split the data into training and test sets
9. Scaled features using StandardScaler
10. Trained Logistic Regression and Random Forest models
11. Added XGBoost as an advanced model
12. Built a customer risk scoring system using churn probabilities

## Model Results

### Logistic Regression

Accuracy: 0.80  
Churn F1 score: 0.59  
ROC AUC: 0.8600  

### Random Forest

Accuracy: 0.80  
Churn F1 score: 0.55  
ROC AUC: 0.8374  

Logistic Regression performed slightly better than Random Forest for identifying churners because it had the higher Churn F1 score and ROC AUC.

## Risk Scoring System

The final system scored all 7,043 customers and grouped them into three risk tiers.

| Risk Tier | Customer Count | Average Churn Probability | Average Monthly Charges |
|---|---:|---:|---:|
| Low Risk | 4,403 | 0.092 | 58.268 |
| Medium Risk | 2,041 | 0.486 | 74.259 |
| High Risk | 599 | 0.802 | 80.136 |

## Business Recommendation

The retention team should prioritize High Risk customers first because they have the highest predicted churn probability and the highest average monthly charges. Targeted outreach, loyalty discounts, contract upgrades, or service support could help reduce churn and protect recurring revenue.

## Files

churn_analysis.ipynb contains the full notebook for data loading, cleaning, EDA, feature engineering, model training, evaluation, and customer risk scoring.
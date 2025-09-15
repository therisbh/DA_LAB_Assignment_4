# DA5401 Assignment 4: GMM-Based Synthetic Sampling for Imbalanced Data

## Student Details
- **Name**: RISHABH GUPTA
- **Roll Number**: DA25M024

## Project Overview

This assignment implements a Gaussian Mixture Model (GMM) based approach to address class imbalance in credit card fraud detection. The project compares traditional methods with advanced GMM-based synthetic sampling techniques to improve fraud detection capabilities.

## Dataset

The Credit Card Fraud Detection dataset from Kaggle was used for this analysis:
- **Source**: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Characteristics**: Highly imbalanced (492 frauds out of 284,807 transactions)
- **Pre-processing**: Features V1-V28 are PCA-transformed; Time and Amount are raw features

## Essential Files for Evaluation

1. **DA_LAB_A4.ipynb** - The complete implementation containing:
   - Data loading and exploratory analysis
   - Baseline model implementation
   - GMM-based synthetic sampling implementation
   - Comparative performance analysis
   - Visualizations and conclusions

2. **README.md** - This documentation file

## Implementation Summary

### Part A: Baseline Model and Data Analysis
- Data loading and class distribution analysis
- Targeted feature scaling (only Time and Amount features)
- Baseline logistic regression model training
- Performance evaluation on imbalanced test set

### Part B: GMM-Based Synthetic Sampling
- Theoretical comparison of GMM vs SMOTE approaches
- Optimal component selection using Bayesian Information Criterion (BIC)
- Synthetic data generation using fitted GMM
- Combined CBU + GMM approach for balanced sampling

### Part C: Performance Evaluation
- Model training on GMM-balanced data
- Evaluation on original imbalanced test set
- Comparative analysis of all approaches
- Final recommendations and business implications

## Key Techniques Implemented

1. **Gaussian Mixture Models (GMM)** for probabilistic synthetic data generation
2. **Bayesian Information Criterion (BIC)** for optimal component selection
3. **Clustering-Based Undersampling (CBU)** for majority class reduction
4. **Targeted Feature Scaling** respecting original PCA transformation
5. **Stratified Sampling** to maintain original class distribution in test set


## How to Run the Code

1. Ensure you have the required libraries installed.

2. Download the dataset from Kaggle and place it in the same directory as the notebook:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

3. Open the Jupyter notebook and run all cells sequentially.

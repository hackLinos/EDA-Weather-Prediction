# 🌦️ Weather Prediction: RainTomorrow Classification Pipeline

This repository contains a complete machine learning workflow designed to predict whether it will rain tomorrow based on a suite of meteorological observations. The project transitions from raw data preprocessing and baseline benchmarking to advanced hyperparameter optimization, culminating in a high-performing Multi-Layer Perceptron (MLP) model.

## 🚀 Project Overview
The objective was to build a robust classifier capable of handling noisy weather data. The pipeline handles:
* **Automated Data Preprocessing:** Custom `ColumnTransformer` for median imputation, feature scaling, and one-hot encoding.
* **Model Benchmarking:** Comparative analysis of 7 algorithms (Naive Bayes, k-NN, Logistic Regression, MLP, SVC, Decision Tree, and Random Forest).
* **Optimization:** Systematic `GridSearchCV` with 5-fold cross-validation.
* **Strategic Selection:** A deep-dive into why the MLP was selected over the SVC for final deployment based on generalization potential.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Libraries:** Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
* **Environment:** Google Colab / Jupyter Notebook

## 📊 Key Findings & Results
During the local validation phase, the **Support Vector Classifier (SVC)** provided the most stable results ($F1: 0.6496$, $Accuracy: 0.8626$). However, for the official competition submission, a strategically tuned **Multi-Layer Perceptron (MLP)** was chosen due to its superior ability to capture non-linear patterns.

### **The "Champion" Model Configuration (MLP)**
* **Architecture:** 3 hidden layers (30, 30, 30)
* **Activation Function:** `logistic`
* **Solver:** `lbfgs`
* **Regularization (Alpha):** 0.001

## 📈 Workflow Structure
1. **Data Cleaning:** Handling missing values and removing non-predictive features.
2. **Feature Engineering:** Implementing standard scaling and categorical encoding.
3. **Baseline Training:** Evaluating models with default hyperparameters.
4. **Hyperparameter Tuning:** Fine-tuning the top performers to mitigate False Negatives and Overfitting.
5. **Final Submission:** Exporting predictions for the Kaggle test set.

## 📝 Conclusion
This project demonstrates that while local metrics (like those of the SVC) are vital for benchmarking, understanding model architecture and regularization is key to successful generalization on unseen data.

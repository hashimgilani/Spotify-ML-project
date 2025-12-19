# Spotify Song Popularity Prediction — Ensemble Machine Learning

This project uses Python and ensemble machine learning models to predict **song popularity** on Spotify using track-level audio features. The goal is to identify which song characteristics matter most and to build a model that generalizes well to new, unseen songs.

---

## 🔍 Project Overview
This analysis focuses on predicting Spotify song popularity using three ensemble models:

- **Bagging Regressor**
- **Random Forest Regressor**
- **XGBoost Regressor**

The dataset includes numeric musical features such as danceability, energy, loudness, tempo, duration, valence, etc. After cleaning, filtering, and engineering features, multiple models were trained and evaluated on a validation split.

A small personalization step is included where the final model predicts popularity for a few selected songs.

---

## 📂 Dataset
Includes columns such as:

- `popularity` (target)
- `danceability`, `energy`, `loudness`
- `speechiness`, `acousticness`, `instrumentalness`
- `liveness`, `valence`, `tempo`
- `duration_ms`, `year`, `mode`
- Other numeric audio and track properties

Only numeric fields were used for modeling.

---

## 🧱 Feature Engineering
Key steps:

- Dropped duplicates and irrelevant columns  
- Ensured all features were numeric  
- Created a custom feature:  
  **`energy_dance_ratio` = energy ÷ danceability**
- Train/validation split:
  - **60% training**
  - **40% validation**
  - `random_state = 1`  

---

## 🤖 Models Trained
The following models were trained and compared:

### **1. Bagging Regressor**
Ensemble of decision trees on bootstrapped samples.

### **2. Random Forest Regressor**
Multiple trees with feature randomness and bootstrapping.

### **3. XGBoost Regressor**
Gradient-boosted trees with regularization; designed to reduce overfitting.

---

## 📊 Brief Model Comparison

All three ensemble models—Bagging, Random Forest, and XGBoost—performed well, but each behaved differently:

- **Bagging and Random Forest** had very high **training R² (~0.97)** but dropped to **~0.80 on validation**, showing strong accuracy but mild overfitting.
- **XGBoost** had lower **training R² (~0.86)** but matched the same **validation R² (~0.80)**, meaning it generalized better to unseen data.
- **Interpretability:** Random Forest and XGBoost provided clear feature importance rankings, with **year** being the strongest predictor, followed by loudness, speechiness, and danceability.
- **Training Time:** Bagging was fastest, Random Forest took slightly longer, and XGBoost was the slowest due to sequential boosting — but all trained quickly overall.
- **Overfitting:** XGBoost showed the smallest gap between training and validation scores, making it the most stable model.

### 🥇 Final Model Choice: XGBoost
XGBoost offered the best balance of **accuracy, generalization, interpretability, and reliability**.  
It handled overfitting better than Bagging and Random Forest and is the most dependable model for predicting Spotify song popularity.

---

## 🎧 Personal Song Predictions
The final XGBoost model was used to predict popularity for a small set of songs, demonstrating how the model performs on new inputs.

---

## 🛠 Tools & Libraries
- Python (`pandas`, `numpy`)
- `scikit-learn` (Bagging, Random Forest, metrics)
- `xgboost` (XGBRegressor)
- `dmba` (regression summary)
- Jupyter Notebook / Google Colab

---

## 🧠 What I Learned
- Ensemble modeling and comparison  
- Handling numeric-only datasets  
- Feature engineering for audio analysis  
- Preventing overfitting using boosting methods  
- Evaluating regression models using RMSE, MAE, and R²  
- Applying trained models to real-world data (personal songs)

---

## 🔗 Connect With Me
- **Portfolio:** https://hashimgilani.github.io  
- **LinkedIn:** https://linkedin.com/in/syedhashimgilani  
- **Email:** hashimgilani331@gmail.com  

⭐ *Thanks for checking out this Spotify ML project!*

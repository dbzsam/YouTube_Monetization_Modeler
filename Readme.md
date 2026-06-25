# YouTube Monetization Modeler

## Project Overview

This project develops and deploys a machine learning system for predicting YouTube advertising revenue using video performance, engagement, audience, and content-related features.

Rather than focusing solely on model accuracy, the project follows a structured data science workflow designed to understand the factors that drive revenue generation and evaluate how different machine learning models respond to the underlying data structure.

The final solution includes:

* Dataset auditing and validation
* Data cleaning and preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering
* Model benchmarking
* Model interpretation
* Streamlit deployment

---

## Business Objective

The objective is to predict YouTube advertising revenue (`ad_revenue_usd`) from video and channel characteristics such as:

* Views
* Likes
* Comments
* Watch Time
* Subscribers
* Video Length
* Category
* Device
* Country

The project also investigates which variables contribute most strongly to revenue generation.

---

## Dataset

### Records

* Original Dataset: 122,400 records
* Final Dataset: 120,000 records after cleaning

### Target Variable

* `ad_revenue_usd`

### Feature Categories

**Performance Metrics**

* Views
* Likes
* Comments
* Watch Time

**Channel Metrics**

* Subscribers

**Content Attributes**

* Video Length
* Category

**Audience Information**

* Device
* Country

**Engineered Features**

* Engagement Rate
* Comment Rate
* Watch Depth
* Subscriber Efficiency

---

## Workflow

### 1. Dataset Audit & Initial Findings

Initial auditing focused on:

* Missing value analysis
* Duplicate detection
* Distribution assessment
* Correlation analysis
* Multicollinearity checks

Key observation:

Watch Time exhibited an extremely strong relationship with advertising revenue.

---

### 2. Data Cleaning

Cleaning procedures included:

* Duplicate removal
* Missing value treatment using median imputation
* Data type validation
* Dataset consistency checks

---

### 3. Exploratory Data Analysis (EDA)

EDA was used to investigate:

* Feature distributions
* Revenue relationships
* Correlation structure
* Category distributions
* Temporal patterns

Key finding:

Watch Time was identified as the dominant predictor of revenue.

---

### 4. Feature Engineering

Several domain-inspired features were created:

* Engagement Rate
* Comment Rate
* Watch Depth
* Subscriber Efficiency

Feature evaluation revealed that Watch Depth was almost perfectly correlated with Watch Time and therefore introduced redundant information.

---

### 5. Model Benchmarking

Two benchmarking strategies were performed.

#### Benchmark A: Full Feature Set

Models:

* Linear Regression
* Lasso Regression
* Decision Tree Regressor
* Random Forest Regressor
* XGBoost Regressor

#### Benchmark B: Without Watch Time

The strongest predictor (`watch_time_minutes`) was removed to evaluate model robustness and identify dependence on a single feature.

---

## Results

### Benchmark A (Full Features)

| Model             |    R² |
| ----------------- | ----: |
| Linear Regression | 0.953 |
| Lasso Regression  | 0.953 |
| XGBoost           | 0.952 |
| Random Forest     | 0.950 |
| Decision Tree     | 0.896 |

### Benchmark B (Without Watch Time)

| Model             |     R² |
| ----------------- | -----: |
| Lasso Regression  |  0.022 |
| Linear Regression |  0.022 |
| XGBoost           |  0.016 |
| Random Forest     | -0.015 |
| Decision Tree     | -1.019 |

---

## Key Findings

### Watch Time Dominates Revenue Prediction

Across every stage of analysis, Watch Time emerged as the primary driver of advertising revenue.

### Feature Engineering Added Limited New Signal

Engineered features provided minimal additional predictive value beyond existing information.

### Simple Models Performed Extremely Well

Linear Regression and Lasso Regression matched or outperformed more complex ensemble methods.

### Model Performance Collapsed Without Watch Time

Removing Watch Time caused severe performance degradation across all model families, demonstrating that most predictive information originates from a single feature.

### Synthetic Dataset Characteristics

The dataset exhibits several characteristics commonly associated with synthetic data generation:

* Controlled feature distributions
* Stable revenue-per-watch-minute ratios
* Minimal multicollinearity
* Strong dependence on a dominant predictor

---

## Final Model

The deployed model is a:

**Scaled Lasso Regression Pipeline**

Components:

* StandardScaler
* Lasso Regression

The model was retrained on the complete cleaned dataset prior to deployment.

---

## Streamlit Application

The deployed application includes:

### About Project

* Project overview
* Dataset summary
* Model performance metrics

### Revenue Prediction

* User input interface
* Revenue prediction generation

### Key Findings

* Summary of investigation outcomes
* Model interpretation highlights

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* XGBoost
* Statsmodels
* Joblib
* Streamlit

---

## Project Structure

```text
├── notebook.ipynb
├── Youtube_model.py
├── youtube_revenue_model.pkl
├── feature_columns.pkl
├── requirements.txt
├── README.md
```

---

## Future Improvements

Potential future enhancements include:

* Using real-world YouTube analytics data
* Incorporating additional monetization variables
* Adding SHAP-based explainability
* Expanding dashboard visualizations
* Comparing performance across content categories

---

## Author

Samuel Clinton

Machine Learning & Data Science Project
YouTube Revenue Prediction and Model Interpretation
"""

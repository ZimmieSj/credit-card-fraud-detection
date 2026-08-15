# Credit Card Fraud Detection

## Overview

This project implements an end-to-end machine learning system for detecting fraudulent credit card transactions.

The project covers the complete machine learning lifecycle, from exploratory data analysis and data preprocessing to model development, hyperparameter tuning, decision-threshold optimization, model explainability, and production-style model serving.

The trained XGBoost model is integrated into a prediction pipeline and exposed through a REST API using FastAPI. The application is containerized with Docker, allowing the fraud detection service to run in a reproducible environment.

## Business Problem

Credit card fraud detection is a highly imbalanced classification problem where fraudulent transactions represent a very small proportion of total transactions.

A fraud detection system must identify fraudulent transactions while minimizing false positives that could unnecessarily disrupt legitimate customers.

For this project, the primary focus is on building a classification system that can effectively distinguish fraudulent transactions from legitimate transactions while evaluating metrics that are appropriate for imbalanced data.

Because fraud detection is a high-cost classification problem, precision, recall, F1-score, ROC-AUC, and PR-AUC are considered when evaluating model performance rather than relying on accuracy alone.

## Project Objectives

The main objectives of this project are to:

- Perform exploratory data analysis on credit card transaction data.
- Build a reusable data preprocessing pipeline.
- Establish baseline machine learning models for comparison.
- Train and evaluate an XGBoost fraud detection model.
- Perform hyperparameter tuning using RandomizedSearchCV.
- Optimize the classification threshold based on a minimum precision requirement.
- Apply SHAP to improve model interpretability.
- Build a reusable prediction pipeline for inference.
- Expose the model through a FastAPI REST API.
- Containerize the application using Docker.
- Validate the deployed API using both legitimate and fraudulent transactions.
  
## Dataset

The project uses a publicly available credit card transaction dataset sourced from Kaggle.

The dataset contains:

- **284,807 transactions**
- **31 columns**
- **30 input features**
- **1 target variable (`Class`)**

The target variable is binary:

- `0` — legitimate transaction
- `1` — fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing a very small proportion of the observations. This makes fraud detection a challenging classification problem and motivates the use of precision, recall, F1-score, ROC-AUC, and PR-AUC during model evaluation.

### Data Split

The dataset was divided into training and testing sets:

- **Training set:** 227,845 transactions
- **Testing set:** 56,962 transactions

The test set was kept separate from model training and tuning to provide an independent evaluation of the final model.

## Project Architecture

The project follows a modular machine learning pipeline designed to separate data ingestion, preprocessing, model development, explainability, and inference.

```text
Raw Transaction Data
        │
        ▼
Data Ingestion
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Data Transformation
        │
        ▼
Baseline Model Comparison
        │
        ▼
XGBoost Hyperparameter Tuning
        │
        ▼
Threshold Optimization
        │
        ▼
SHAP Explainability
        │
        ▼
Final Model + Preprocessor + Threshold
        │
        ▼
Prediction Pipeline
        │
        ▼
FastAPI REST API
        │
        ▼
Docker Container

## Exploratory Data Analysis

Exploratory data analysis was performed to understand the structure, quality, distributions, and class imbalance within the transaction dataset.

The EDA pipeline generated reusable outputs that were saved under the `artifacts/eda/` directory.

### EDA Activities

The analysis included:

- Dataset shape and structure analysis.
- Summary statistics for numerical features.
- Missing-value analysis.
- Fraud versus legitimate transaction class distribution.
- Transaction amount distribution analysis.
- Feature correlation analysis using a correlation heatmap.

### Generated EDA Artifacts

The following outputs were generated automatically by the EDA pipeline:

```text
artifacts/
└── eda/
    ├── summary_statistics.csv
    ├── missing_values.csv
    └── class_distribution.csv
## Data Preprocessing

A reusable preprocessing pipeline was implemented using scikit-learn's `ColumnTransformer` and `Pipeline`.

The `Amount` feature was scaled using `RobustScaler` to reduce the influence of extreme transaction amounts while preserving the relative structure of the data.

The remaining features were passed through using the `ColumnTransformer` remainder mechanism.

### Preprocessing Pipeline

```text
Transaction Features
        │
        ▼
ColumnTransformer
        │
        ├── Amount
        │     │
        │     ▼
        │  RobustScaler
        │
        └── Remaining Features
              │
              ▼
          Passthrough

## Model Development

Multiple classification algorithms were evaluated to establish baseline performance and identify a suitable model for the fraud detection problem.

The following models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The models were evaluated using metrics suitable for an imbalanced classification problem, including:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

The model comparison results were saved as:

```text
artifacts/model_comparison.csv

## Model Comparison

The baseline models were evaluated on the held-out test set.

The model comparison demonstrated that XGBoost provided the strongest overall discrimination performance, achieving a ROC-AUC of approximately **0.975** and a PR-AUC of approximately **0.857**.

XGBoost was therefore selected as the candidate model for further optimization.

| Model | Selection Outcome |
|---|---|
| Logistic Regression | Baseline |
| Decision Tree | Baseline |
| Random Forest | Baseline |
| XGBoost | Selected for further optimization |

The complete comparison results are available in:

```text
artifacts/model_comparison.csv

## XGBoost Hyperparameter Tuning

After the baseline comparison, XGBoost was selected for further optimization.

Hyperparameter tuning was performed using `RandomizedSearchCV` rather than an exhaustive grid search. This approach reduces the computational cost of exploring the hyperparameter space while still evaluating a diverse set of parameter combinations.

The tuning process used cross-validation with PR-AUC as the primary scoring metric because precision-recall performance is particularly informative for highly imbalanced fraud detection problems.

The tuned XGBoost model was then evaluated on the held-out test set.

### Tuned XGBoost Performance

The tuned XGBoost model achieved the following performance on the held-out test set:

| Metric | Score |
|---|---:|
| Precision | 0.9146 |
| Recall | 0.7653 |
| F1-score | 0.8333 |
| ROC-AUC | 0.9753 |
| PR-AUC | 0.8574 |

These results demonstrate strong discrimination between legitimate and fraudulent transactions, with ROC-AUC and PR-AUC providing complementary views of model performance.

## Threshold Optimization

The default classification threshold of 0.50 was not assumed to be optimal for the fraud detection problem.

Because fraud detection involves an imbalance between the cost of missing fraudulent transactions and the cost of incorrectly flagging legitimate transactions, the classification threshold was optimized separately from model training.

A custom threshold optimization process was implemented with a minimum precision requirement of **0.80** and **3-fold cross-validation**.

The final optimized threshold was:

```text
0.1341331154

fraud_probability >= 0.1341331154
        │
        ├── True  → Fraud (1)
        │
        └── False → Legitimate (0)

artifacts/final_threshold.txt

### Why this section is important

This is **much stronger than simply saying "I trained XGBoost."**

You're demonstrating that you understand the difference between:

**model probability** → **business decision**

The XGBoost model produces a probability, but **you decided how that probability should translate into a fraud decision**.

That's a very relevant ML engineering/data science concept for a banking project.

---

## Step 7.14 — SHAP Explainability

Now add this under:

## Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) was used to analyze the contribution of individual features to the XGBoost model's predictions.

The explainability stage was included to improve transparency and provide insight into which transaction features influence fraud predictions.

SHAP analysis was performed on the training data and integrated into the training pipeline.

This provides an additional interpretability layer alongside the model's predictive performance, which is particularly relevant for financial applications where understanding model behavior is important.

## Prediction Pipeline

A reusable `PredictPipeline` was implemented to handle model inference independently from the training pipeline.

The prediction pipeline loads three persisted artifacts:

- The fitted preprocessing object
- The trained XGBoost model
- The optimized fraud classification threshold

These artifacts are loaded at inference time and applied consistently to incoming transaction data.

### Inference Flow

```text
Incoming Transaction
        │
        ▼
Load Preprocessor
        │
        ▼
Transform Input Features
        │
        ▼
Load XGBoost Model
        │
        ▼
Generate Fraud Probability
        │
        ▼
Load Optimized Threshold
        │
        ▼
Compare Probability with Threshold
        │
        ├── Probability >= 0.1341331154 → Fraud (1)
        │
        └── Probability < 0.1341331154  → Legitimate (0)
        │
        ▼
Return Prediction + Probability + Threshold

{
  "prediction": 0,
  "fraud_probability": 0.00001872128268587403,
  "threshold": 0.1341331154
}

## FastAPI

The trained fraud detection model was exposed through a REST API using FastAPI.

The API provides an endpoint for submitting transaction features and receiving a fraud prediction.

### API Endpoint

```text
POST /predict

## Docker

The FastAPI application was containerized using Docker to provide a reproducible runtime environment.

The Docker image contains the application code, production dependencies, trained model artifacts, preprocessing object, and optimized classification threshold.

### Docker Build

The application can be built using:

```bash
docker build -t credit-card-fraud-api .

## API Usage

The fraud detection service exposes a `POST /predict` endpoint for real-time transaction classification.

### Request

The endpoint accepts the transaction features required by the trained model.

Example request:

```json
{
  "Time": 406,
  "V1": -2.312227,
  "V2": 1.951992,
  "V3": -1.609851,
  "V4": 3.997906,
  "V5": -0.522188,
  "V6": -1.426545,
  "V7": -2.537387,
  "V8": 1.391657,
  "V9": -2.770089,
  "V10": -2.772272,
  "V11": 3.202033,
  "V12": -2.899907,
  "V13": -0.595222,
  "V14": -4.289254,
  "V15": 0.389724,
  "V16": -1.140747,
  "V17": -2.830056,
  "V18": -0.016822,
  "V19": 0.416956,
  "V20": 0.126911,
  "V21": 0.517232,
  "V22": -0.035049,
  "V23": -0.465211,
  "V24": 0.320198,
  "V25": 0.044519,
  "V26": 0.177839,
  "V27": 0.261145,
  "V28": -0.143276,
  "Amount": 2.69
}
## Results

The final tuned XGBoost model achieved strong performance on the held-out test set.

| Metric | Score |
|---|---:|
| Precision | 0.9146 |
| Recall | 0.7653 |
| F1-score | 0.8333 |
| ROC-AUC | 0.9753 |
| PR-AUC | 0.8574 |

The model achieved a ROC-AUC of **0.9753**, indicating strong discrimination between legitimate and fraudulent transactions.

The PR-AUC of **0.8574** is particularly relevant because the dataset is highly imbalanced. Precision-recall performance therefore provides an important measure of the model's ability to identify fraudulent transactions while controlling false positives.

The classification threshold was optimized separately from model training using a minimum precision requirement of **0.80** and 3-fold cross-validation.

The final optimized threshold was:

```text
0.1341331154

A legitimate transaction was correctly classified as legitimate:

{
  "prediction": 0,
  "fraud_probability": 0.00001872128268587403,
  "threshold": 0.1341331154
}

A fraudulent transaction was correctly classified as fraudulent:

{
  "prediction": 1,
  "fraud_probability": 0.9988389611244202,
  "threshold": 0.1341331154
}

## How to Run

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Credit-card-fraud-detection
### 2. Install dependencies

This project uses `uv` for dependency management.

```bash
uv sync
uv run uvicorn src.app:app --reload
The API documentation will be available at:
http://127.0.0.1:8000/docs

docker build -t credit-card-fraud-api .
docker run --name credit-card-fraud-api-container -p 8000:8000 credit-card-fraud-api
http://127.0.0.1:8000/docs


## Project Structure

```text
credit-card-fraud-detection/
│
├── app/                  # FastAPI application
├── artifacts/            # Models, metrics, EDA and SHAP artifacts
│   ├── eda/              # EDA outputs and visualizations
│   └── shap/             # SHAP explainability outputs
├── config/               # Configuration
├── dashboard/            # Streamlit dashboard
├── data/                 # Dataset files
├── logs/                 # Application and pipeline logs
├── models/               # Trained model artifacts
├── notebooks/            # Exploratory notebooks
│
├── src/
│   ├── components/       # Data, EDA, validation, tuning and explainability
│   ├── config/           # Configuration management
│   ├── pipeline/         # Training and prediction pipelines
│   └── utils/            # Utility functions
│
├── tests/                # Automated tests
├── Dockerfile            # Container image definition
├── docker-compose.yml    # Container orchestration
├── pyproject.toml        # Project dependencies and configuration
├── uv.lock               # Locked dependencies
└── README.md

## Technologies Used

Programming and Data
Python 3.11
NumPy
Pandas
Scikit-learn
Machine Learning
Logistic Regression
Decision Tree
Random Forest
XGBoost
RandomizedSearchCV
SHAP

ML Engineering
Scikit-learn Pipelines
ColumnTransformer
Joblib
Modular Python architecture
Model artifact persistence
Reusable prediction pipeline

API and Deployment
FastAPI
Uvicorn
Docker
Swagger UI

Development Tools
Git
GitHub
VS Code
uv
Pytest
Ruff

## Future Improvements
Potential future improvements include:

Deploy the Dockerized API to a cloud platform.
Add automated unit and integration tests for the prediction pipeline and API.
Add CI/CD using GitHub Actions.
Add API authentication and authorization.
Add request logging and monitoring.
Add model performance monitoring and data drift detection.
Implement automated model retraining.
Add automated API health checks.
Improve Docker image size and startup performance.
Add model versioning and experiment tracking.
Add a production monitoring dashboard.
Evaluate additional fraud detection algorithms and ensemble approaches.
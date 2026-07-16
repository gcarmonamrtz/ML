# Machine Learning Coursework

A collection of four end-to-end Machine Learning projects covering **binary classification with imbalanced data**, **multi-label classification**, and **multivariate time series forecasting**. Each notebook follows a complete ML workflow — problem framing, EDA, preprocessing, model selection, hyperparameter tuning, and rigorous evaluation — documented in detail from data intake to final results.

## Contents

| Notebook | Task | Dataset | Core Challenge |
|---|---|---|---|
| [`ML-P1.ipynb`](ML-P1.ipynb) | Binary classification | `Bullying1.csv` (2,000 instances, 17 attributes) | Class imbalance, outlier handling, model benchmarking |
| [`ML-P1-2.ipynb`](ML-P1-2.ipynb) | Binary classification | `Bullying2.csv` | Extended benchmarking with gradient boosting & ensembling |
| [`ML-P2.ipynb`](ML-P2.ipynb) | Multi-label classification | `Proteinas.csv` (103 protein attributes → 14 disease labels) | Label correlation, multi-label train/test splitting, class imbalance |
| [`TimeSeriesForecasting.ipynb`](TimeSeriesForecasting.ipynb) | Time series forecasting | Hourly energy + weather data (`Datos_Energia.csv`, `Datos_Climaticos.csv`) | Missing-data imputation, seasonality, univariate & multivariate forecasting |

All notebooks are self-contained and structured with clear methodology sections explaining not just *what* was done but *why* — including the reasoning behind every modeling and preprocessing decision.

---

## Project Summaries

### 1–2. Bullying Risk Prediction (Binary Classification)
Two-part study predicting whether a student experiences bullying from 16 behavioral, academic, and demographic features. Covers:
- Full EDA: distributions, outlier detection, missing values, correlation analysis
- Feature engineering: scaling (`StandardScaler`, `MinMaxScaler`, `PowerTransformer`), `KNNImputer`, feature selection (`SelectKBest`, `RFE`)
- **Class imbalance handling**: `SMOTE`, `BorderlineSMOTE`, `SVMSMOTE`, `RandomUnderSampler`, `RUSBoostClassifier`, `BalancedBaggingClassifier` (imbalanced-learn), integrated via `imblearn` pipelines
- **Model benchmarking**: Logistic Regression, SVM, Decision Tree, Random Forest, AdaBoost, XGBoost, LightGBM, CatBoost, MLP, plus `StackingClassifier`/`VotingClassifier` ensembles
- Systematic hyperparameter search and cross-validated evaluation with reproducibility (fixed random seeds throughout)

### 3. Multi-Label Disease Prediction from Protein Expression
Predicts the simultaneous presence of 14 diseases from 103 continuous protein-expression features.
- Distribution/skewness analysis and normalization strategy
- **Multi-label-aware train/test splitting** (`iterative_train_test_split`) to preserve label correlations
- **Multi-label modeling strategies**: `ClassifierChain`, `LabelPowerset`, `MultiOutputClassifier` (scikit-multilearn) wrapping Logistic Regression, Random Forest, MLP, and XGBoost base estimators
- Per-label and aggregate evaluation metrics for multi-label output

### 4. Energy Consumption Forecasting (Time Series)
Forecasting total daily energy consumption 7 days ahead from ~9 years of hourly energy and weather data.
- Merging and aligning two independent hourly datasets on a constructed timestamp
- Deep null-value and outlier diagnostics (isolated errors vs. long gaps), with **seasonality-aware imputation** (linear interpolation for short gaps, lagged seasonal means for long gaps, mode-based imputation for categoricals)
- Stationarity testing (Augmented Dickey-Fuller), seasonal decomposition, and correlation/multicollinearity analysis (VIF)
- Downsampling from hourly to daily granularity with variable-specific aggregation rules (`sum`, `mean`, `max`, `mode`)
- **Forecasting with [skforecast](https://skforecast.org/)**: recursive and direct multi-step strategies, univariate and multivariate (multi-series) forecasters, backtesting with expanding-window `TimeSeriesFold`, grid/random search over lag and hyperparameter grids
- Models: XGBoost, Random Forest, MLP regressors, evaluated per forecast horizon (t+1 … t+7) with MAE, RMSE, and RMSSE (scaled error vs. a naive baseline)

---

## Technologies & Libraries

**Language:** Python 3

**Data handling & analysis**
- `pandas`, `numpy`

**Visualization**
- `matplotlib`, `seaborn`

**Classical ML / preprocessing**
- `scikit-learn` — classifiers, regressors, pipelines, scalers, imputers, feature selection, model selection

**Gradient boosting**
- `XGBoost`, `LightGBM`, `CatBoost`

**Imbalanced learning**
- `imbalanced-learn` (SMOTE family, under-sampling, `RUSBoostClassifier`, `BalancedBaggingClassifier`)

**Multi-label learning**
- `scikit-multilearn`

**Time series**
- `skforecast` (recursive & direct forecasting, backtesting, multi-series forecasting)
- `statsmodels` (ADF stationarity test, seasonal decomposition, VIF)
- `scipy.stats`

**Other**
- `graphviz` (decision tree / pipeline visualization), `jinja2`

---

## Skills Demonstrated

- End-to-end ML pipeline design (ingestion → EDA → preprocessing → modeling → evaluation)
- Handling real-world data quality issues: missing values, outliers, physically implausible readings
- Class imbalance mitigation strategies and their trade-offs
- Multi-label classification techniques and correlation-aware validation splitting
- Time series-specific practices: stationarity, seasonality, leakage-free backtesting, multi-horizon evaluation
- Hyperparameter tuning via grid/random search with proper cross-validation
- Comparative model evaluation across linear, tree-based, boosting, and neural network approaches
- Clear technical writing: every decision is justified with domain reasoning, not just code output
- Reproducibility discipline (fixed seeds, documented environments)

---

## Repository Structure

```
Entrega_ML/
├── ML-P1.ipynb   # Bullying prediction — Part 1
├── ML-P1-2.ipynb   # Bullying prediction — Part 2 (extended models)
├── ML-P2.ipynb            # Multi-label disease classification
├── TimeSeriesForecasting.ipynb                # Energy consumption time series forecasting
└── README.md
```
# 📉 Telco Customer Churn Prediction

Predicting which telecom customers are likely to leave, so the company can act early and keep them.

This project covers the full data science workflow — data cleaning, exploratory data analysis, feature selection, training and tuning five machine learning models, and an interactive **Streamlit** web app that predicts churn for a new customer.

---

## 📌 Problem Statement

Customer churn means a customer leaving the company. Keeping an existing customer is cheaper than winning a new one, so a telecom company wants to know **which customers are at risk** before they leave.

**Goal:** build a classification model that predicts whether a customer will churn (**Yes / No**) from their account and service details.

---

## 📂 Dataset

- **Source:** [Telco Customer Churn — Kaggle (BlastChar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes = left, No = stayed)
- **Features:** customer details (senior citizen, partner, dependents), account details (tenure, contract, payment method, billing, charges) and services (internet, online security, tech support, streaming, etc.)
- **Class balance:** ~73% stayed, ~27% left (imbalanced)

---

## 🧹 Data Cleaning

| Problem found | Action taken |
|---|---|
| `TotalCharges` stored as text, with 11 hidden blank spaces | Converted to numeric; the 11 blanks all had `tenure = 0` (brand-new customers), so they were filled with **0** |
| `customerID` is a unique label with no predictive value | Dropped |
| `SeniorCitizen` used 0/1 while similar columns used Yes/No | Converted to Yes/No for consistency |
| Duplicate rows | None found |
| Outliers | Checked with boxplots and the IQR rule — **none found**, so no rows were removed |

---

## 📊 Key EDA Findings

1. **Imbalanced target** — ~73% stayed vs ~27% left, so accuracy alone is misleading. Recall and F1-score were used instead.
2. **Contract type is the strongest signal** — month-to-month customers churn at ~43%, compared with ~11% (one year) and ~3% (two year).
3. **New customers are the highest risk** — most churn happens in the first few months.
4. **Higher bills lead to more churn** — customers paying 70–105 per month leave more. Fiber optic customers churn the most (~42%).
5. **Payment method and support matter** — electronic check users churn the most (~45%), and customers without tech support churn almost 3x more.
6. **TotalCharges is redundant** — strongly correlated with tenure (0.83).

**Typical high-risk customer:** a new customer on a month-to-month contract, with fiber optic internet, a high monthly bill, no tech support, paying by electronic check.

---

## 🎯 Feature Selection

Three methods were used: churn-rate comparison per category, correlation analysis, and Random Forest feature importance.

| Dropped column | Reason |
|---|---|
| `gender` | Same churn rate for male and female (~26%) |
| `PhoneService` | Same churn rate for Yes and No (~25–27%) |
| `TotalCharges` | Strongly correlated with tenure (0.83); its information is already in tenure and MonthlyCharges |

**Final features:** 16 columns (2 numeric, 14 categorical).

---

## 🤖 Model Development

**Preprocessing**
- Text columns → 0/1 columns with `pd.get_dummies`
- `tenure` and `MonthlyCharges` scaled with `StandardScaler` (fitted on training data only, to avoid data leakage)
- 80/20 train-test split with `stratify` to keep the 73/27 class ratio
- `class_weight="balanced"` used where available, to handle the class imbalance

**Models compared** (all from the course syllabus): Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, AdaBoost

### Baseline results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.743 | 0.511 | 0.778 | 0.617 | 0.839 |
| Decision Tree | 0.724 | 0.487 | 0.775 | 0.599 | 0.828 |
| Random Forest | 0.763 | 0.547 | 0.618 | 0.580 | 0.815 |
| KNN | 0.767 | 0.565 | 0.521 | 0.542 | 0.782 |
| AdaBoost | 0.803 | 0.669 | 0.513 | 0.581 | 0.842 |

AdaBoost had the highest accuracy but caught only about half of the customers who left — a clear example of why accuracy is misleading on imbalanced data.

### Cross-validation (5-fold, F1)

| Model | CV F1 Mean | CV F1 Std |
|---|---|---|
| Logistic Regression | 0.632 | 0.025 |
| Decision Tree | 0.606 | 0.016 |
| Random Forest | 0.598 | 0.023 |
| AdaBoost | 0.578 | 0.038 |
| KNN | 0.551 | 0.031 |

CV scores were close to the test scores and the spread was small, so the models are stable.

### Hyperparameter tuning

| Model | Method | Best parameters |
|---|---|---|
| Logistic Regression | GridSearchCV | `C=0.1` (CV F1 0.633) |
| Decision Tree | GridSearchCV | `criterion="gini"`, `max_depth=4`, `min_samples_split=2` |
| Random Forest | RandomizedSearchCV | `n_estimators=200`, `max_depth=10`, `min_samples_split=2`, `max_features="sqrt"` |

### Tuned results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (tuned)** | **0.761** | **0.534** | 0.770 | **0.631** | **0.840** |
| Decision Tree (tuned) | 0.746 | 0.514 | 0.783 | 0.621 | 0.818 |
| Logistic Regression (tuned) | 0.744 | 0.511 | 0.783 | 0.619 | 0.840 |

---

## 🏆 Final Model: Random Forest (tuned)

Chosen because it had the best F1 on both cross-validation (0.636) and the test set (0.631), with the highest accuracy and precision. Tuning raised its recall from 0.62 to 0.77 by limiting `max_depth`, which stopped the trees from overfitting.

**Confusion matrix (test set):**

| | Predicted: Stayed | Predicted: Left |
|---|---|---|
| **Actually stayed** | 784 | 251 |
| **Actually left** | 86 | 288 |

The model caught **288 of 374 customers who left (77%)**. False alarms (251) cost little — for example a retention offer — while a missed leaver costs a lost customer.

**Most important features:** tenure, MonthlyCharges, contract type, fiber optic internet and electronic check payment — the same patterns found in the EDA.

---

## 🌐 Streamlit Web App

The app runs on **localhost** (as required by the task) and is also deployed on **Streamlit Community Cloud**.

**Live app:** https://telco-customerchurn-pred.streamlit.app/

The app lets a user enter a customer's details and returns:
- a **Stay / Leave** prediction
- the **churn probability** with a progress bar
- a suggested action for high-risk customers
- the top 10 most important features

Screenshots of the app are included in the project report (`documentation/Documentation.pdf`).

---

## 🗂️ Project Structure

```
├── app.py                                    # Streamlit web app
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Original dataset
│   └── telco_clean.csv                       # Cleaned dataset (output of notebook 1)
├── notebooks/
│   ├── data_exploration.ipynb                # Loading, cleaning, EDA, key findings
│   └── model_training.ipynb                  # Feature selection, models, CV, tuning, final model
├── models/
│   ├── model.pkl                             # Trained Random Forest model
│   ├── scaler.pkl                            # Fitted StandardScaler
│   └── columns.pkl                           # Training column names (used by the app)
├── documentation/
│   └── Documentation.pdf                     # Project report
├── .streamlit/config.toml                    # App colour theme
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Craniax01/Data-Science-Final-Project-.git
cd Data-Science-Final-Project-
```

**2. Create and activate a virtual environment** (Python 3.11 or newer)
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac / Linux
source .venv/bin/activate
```

**3. Install the libraries**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
streamlit run app.py
```
The app opens at **http://localhost:8501**.

To re-run the analysis, open the notebooks in the `notebooks` folder in order: `data_exploration.ipynb`, then `model_training.ipynb`.

---

## 🛠️ Tools Used

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib · Streamlit · Jupyter · Git & GitHub

---

## 🔮 Future Work

- Adjust the decision threshold to trade precision against recall for different business budgets
- Add a Flask REST API for predictions
- Containerize the app with Docker

---

## 👤 Author

**Milan Thapa** — Final-year Computing student, Informatics College Pokhara
GitHub: [Craniax01](https://github.com/Craniax01)

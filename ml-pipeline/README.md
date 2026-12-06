# Assignment 2: Automated ML Pipelines & Model Serving

Alec Ramoski · AI Driven App Development

## Business problem and dataset

The goal is to predict which telecom customers are likely to cancel their service (churn). The company could use these predictions to focus retention offers on customers who may leave.

**Dataset:** IBM Telco Customer Churn dataset, shared on Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn. A local copy is in `data/telco_churn.csv` (7,043 rows, 19 features, target `Churn`).

**Columns dropped:** `customerID`. It's an ID column that is unique to every customer, so it has no predictive value. No other columns were dropped, because every remaining feature describes the customer's current account and is known at prediction time. `TotalCharges` is converted to numeric, and its 11 blank values (brand-new customers) are imputed by the preprocessing pipeline. `Churn` is the target, not an input feature.

## How to run

From the `ml-pipeline` folder:

```bash
uv sync
uv run discovery.py          # compares the workflows and saves model.joblib
uv run fastapi dev main.py   # then open http://127.0.0.1:8000/docs
```

## Comparing the workflows

PyCaret `compare_models()` table (top three: Logistic Regression, Gradient Boosting, Ridge Classifier):

![PyCaret comparison table](images/pycaret_compare_models.png)

Confusion matrix for the best model (Logistic Regression):

![Confusion matrix](images/pycaret_confusion_matrix.png)

scikit-learn classification report (30% held-out test set):

```
              precision    recall  f1-score   support
  Stayed (0)      0.850     0.898     0.873      1552
 Churned (1)      0.666     0.561     0.609       561
    accuracy                          0.809      2113
```

**Which workflow was more efficient?** The PyCaret workflow is shorter because `setup()` and `compare_models()` handle preprocessing, training, and cross-validation in 16 lines of code, versus 30 lines for the scikit-learn workflow, where I build the preprocessing and model pipeline manually. In run time scikit-learn was much faster: the PyCaret section took 119.4 seconds because it cross-validates 14 different models, while the scikit-learn section took 0.04 seconds to fit and score one model.

**Why scores differ:** PyCaret reports the average score across cross-validation folds on the training data. The scikit-learn report evaluates one separate 30% test set. The models are being evaluated on different splits and methods, so the scores will not match exactly. PyCaret: accuracy 0.802, recall 0.547, precision 0.653, F1 0.595. scikit-learn: accuracy 0.809, recall 0.561, precision 0.666, F1 0.609.

**Most important metric:** Recall matters most because the goal is to find customers who may churn. A false negative means the model misses a customer who is about to leave, so the company loses a chance to offer help or an incentive. Precision and F1 are also useful because too many false alarms waste retention resources.

## Serving the model

Successful prediction in `/docs`:

![Successful prediction in /docs](images/docs_prediction_month_to_month.png)

**Sample input:**

```json
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 4, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
  "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 380.0
}
```

**Output:**

```json
{"churn": "Yes", "churn_probability": 0.753}
```

## Explaining a prediction

I sent the example above, then changed one field, `Contract`, from Month-to-month to Two year.

| Input | Contract | Prediction | Churn probability |
|---|---|---|---|
| 1 | Month-to-month | Yes | 0.753 |
| 2 | Two year | No | 0.448 |

![Prediction after changing the contract](images/docs_prediction_two_year.png)

This makes sense for the business. A longer contract would generally be expected to reduce churn risk, and the probability dropped from 75% to 45%, flipping the prediction to No. The customer is still fairly risky because the other features didn't change (new customer, high monthly bill, no tech support).

## AI use


1. Which parts did you write yourself, and which did you have an AI write? Why did you split it that way? : I used Claude to write the code for this assignment: the data cleaning, both workflows in discovery.py, and the FastAPI app in main.py. I focused on reviewing and understanding the results, then wrote up the analysis: the business problem, the comparison answers, the metric choice, and the prediction experiment. I split it this way because the code is mostly standard boilerplate from the class examples, while the decisions about which metric matters and whether predictions make business sense are the part that needed my judgment.
2. Name one thing the AI got wrong, left out, or that you had to change. If nothing, how did you check its work? : One thing that had to be fixed: on the first run, PyCaret's Recall column was identical to Accuracy for every model. That happened because Churn was stored as "Yes"/"No" text, so PyCaret averaged recall across both classes instead of reporting it for churners. Encoding Churn as 1/0 fixed it, and real churn recall turned out to be about 0.55, not 0.80, which changed the answer about which metric matters most.

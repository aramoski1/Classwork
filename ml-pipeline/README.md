# Assignment 2: Automated ML Pipelines & Model Serving

Alec Ramoski · AI Driven App Development

## Business problem and dataset

A subscription telecom company loses revenue every time a customer cancels. **The goal is to predict which current customers are likely to churn, so the retention team can reach them with an offer before they leave.**

**Dataset:** [Telco Customer Churn (Kaggle, IBM sample data)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), saved as `data/telco_churn.csv`. I downloaded the same file from IBM's public copy on GitHub ([IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)).

- 7,043 customers (rows), 19 features, target `Churn` (Yes/No, 26.5% Yes)
- Categorical features include `Contract`, `InternetService`, `PaymentMethod`, `gender` and the add-on services; numeric features are `tenure`, `MonthlyCharges`, `TotalCharges` and `SeniorCitizen`

**Columns dropped:**
- `customerID`: an ID column, unique to each row, with no predictive meaning.

No other columns were dropped. Every remaining feature describes the customer's account *as it stands today* (plan, services, billing, tenure and charges so far), so all of it is known at prediction time. `TotalCharges` is blank for 11 brand-new customers (tenure 0). It's converted to a number and the blanks are imputed in the pipeline rather than dropped.

## How to run

Requires [uv](https://docs.astral.sh/uv/). The project is pinned to Python 3.11 because PyCaret doesn't support newer versions.

```bash
git clone https://github.com/aramoski1/Classwork.git
cd Classwork/ml-pipeline

uv run discovery.py           # PyCaret + scikit-learn workflows; writes model.joblib and images/
uv run fastapi dev main.py    # serves the model; open http://127.0.0.1:8000/docs
```

## Part 2: Comparing the workflows (`discovery.py`)

**PyCaret** ran `setup(session_id=42)` and `compare_models(n_select=3)`. The top three were Logistic Regression, Gradient Boosting and Ridge Classifier.

![PyCaret compare_models table](images/pycaret_compare_models.png)

Confusion matrix for the best model (Logistic Regression) on PyCaret's 30% holdout:

![Confusion matrix](images/pycaret_confusion_matrix.png)

**scikit-learn** rebuilt Logistic Regression by hand: stratified 70/30 split (`random_state=42`), a `ColumnTransformer` (median-impute and scale numeric columns, most-frequent-impute and one-hot encode categorical columns), and the preprocessing plus model in one `Pipeline`, saved as `model.joblib`:

```
              precision    recall  f1-score   support
  Stayed (0)      0.850     0.898     0.873      1552
 Churned (1)      0.666     0.561     0.609       561
    accuracy                          0.809      2113
```

### Comparison

**Which workflow was more efficient?** It depends what you measure. In *lines of code I wrote*, PyCaret won: 16 lines to cross-validate and rank 14 different models and save a confusion matrix, versus 30 lines for scikit-learn to build and evaluate just one model. In *run time*, scikit-learn won by a mile: the PyCaret section took 80–119 seconds across my three runs (119.4 s on the final run), while the scikit-learn section trained and scored in 0.04 seconds. That gap makes sense. PyCaret trains each of 14 models 10 times for cross-validation, while my pipeline fits one model once. The two workflows work best together: PyCaret to *find* the model, scikit-learn to build a lean, transparent version to *ship*.

**Why don't the scores match exactly?** They measure different things. PyCaret reports the *average across 10 cross-validation folds of its training data*: accuracy 0.8020, churn recall 0.5466, precision 0.6531, F1 0.5945. My classification report scores *one held-out test set* of 2,113 customers: accuracy 0.809, recall 0.561, precision 0.666, F1 0.609. A single test split carries random luck in which customers land in it, while CV averages that noise out. PyCaret's preprocessing defaults (imputation, encoding) also aren't identical to mine. The numbers are within about 1.5 points of each other, which is what you'd expect from the same model.

**Which metric matters most?** **Recall on the churn class.** A missed churner (false negative) costs the company that customer's entire future revenue. A false alarm (false positive) only costs a discount or a retention call to someone who would have stayed anyway. So catching as many real churners as possible matters more than being precise. Right now the model catches only 56% of churners (247 of 561 missed in the confusion matrix). In practice I'd lower the decision threshold below 0.5 to trade some precision for higher recall. Accuracy is especially misleading here: a model that predicts "No" for everyone already scores 73.5% (the Dummy Classifier row).

## Part 3: Serving the model (`main.py`)

`main.py` loads `model.joblib` once at startup, defines a Pydantic `Customer` class with one field per feature (categorical fields are restricted to their valid values, so `/docs` shows exactly what the API expects), and exposes `POST /predict`. The endpoint turns the JSON into a one-row DataFrame, runs the pipeline, and returns the prediction and churn probability.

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

![Successful prediction in /docs](images/docs_prediction_month_to_month.png)

### Explaining a prediction

| | Contract | Prediction | Churn probability |
|---|---|---|---|
| Input 1 (above) | Month-to-month | **Yes** | 0.753 |
| Input 2 (only `Contract` changed) | Two year | **No** | 0.448 |

![Prediction after changing contract to two year](images/docs_prediction_two_year.png)

**Does it make sense?** Yes. Changing only the contract from month-to-month to two-year cut the churn probability from 75% to 45% and flipped the prediction. A month-to-month customer can leave any time with no penalty, while a two-year contract locks the customer in and signals commitment, so they're much less likely to cancel. It also suggests a concrete retention play: offer high-risk month-to-month customers a discount to move to a longer contract. The customer is still at meaningful risk (45%) because the other risk factors haven't changed: four months of tenure, high fiber-optic bills, no tech support or online security, and paying by electronic check.

## AI use

This assignment was built with Claude, an AI assistant. Claude wrote the code in `discovery.py` and `main.py` and drafted this README; I reviewed the results.

**Something the AI had to fix:** On the first run, PyCaret's Recall column came out identical to Accuracy (0.8020) for every model. That happened because the target was the text labels "Yes"/"No", so PyCaret was reporting recall *averaged over both classes* rather than recall for churners, which made every model look far better at catching churn than it was. The fix was to encode `Churn` as 1/0 so PyCaret reports recall for the churn class. Real churn recall turned out to be 0.55, not 0.80, and that changed the metric discussion above.

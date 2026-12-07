# Customer Churn Prediction Using Deep Neural Network (DNN)

A college mini project that predicts whether a telecom customer will leave (churn) or stay,
using a Deep Neural Network built with TensorFlow/Keras and shown in a Streamlit dashboard.
Everything is free and open source. No paid APIs.

## 1. Project structure

```
Customer_Churn_Prediction/
├── app.py                  Streamlit dashboard (5 pages)
├── train_model.py          builds, trains, evaluates, saves the DNN
├── predict.py              loads the saved model and predicts one customer
├── preprocessing.py        loading, cleaning, encoding, scaling
├── visualization.py        all Plotly / Matplotlib charts
├── generate_sample_data.py OPTIONAL: fake data for testing the code only
├── requirements.txt
├── dataset/                put the CSV here
├── models/                 churn_model.keras, preprocessor.pkl, metrics.json (created by training)
└── assets/
```

## 2. Installation

Use Python 3.10 - 3.12 (3.13 works only if your TensorFlow version supports it).

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

## 3. Dataset

1. Download **IBM Telco Customer Churn** from https://www.kaggle.com/datasets/blastchar/telco-customer-churn
   (a free Kaggle login is needed).
2. Unzip and place the file here:
   `dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv`

If the file is missing, the app lets you upload the CSV from the sidebar, and a button saves it into `dataset/`.

> `generate_sample_data.py` creates a **synthetic** file only to check that the code runs without the real
> dataset. Do not report results from it in your project.

## 4. Train the model, then run the app

```bash
python train_model.py
streamlit run app.py
```

Training runs 30 epochs (batch size 32) and prints the real test-set metrics. It saves:

| File | Content |
|------|---------|
| `models/churn_model.keras` | trained network |
| `models/preprocessor.pkl` | fitted imputers, scaler and encoder |
| `models/metrics.json` | accuracy, precision, recall, F1, confusion matrix, training history |

The Predict button only **loads** these files, it never retrains.

## 5. DNN architecture

| Layer | Details | Why |
|-------|---------|-----|
| Input | one value per preprocessed feature (about 40) | numbers + one-hot encoded categories |
| Dense 64, ReLU | learns combinations of features | main feature extraction |
| Dropout 0.2 | randomly switches off 20% of neurons while training | reduces overfitting |
| Dense 32, ReLU | | narrows down to higher-level patterns |
| Dense 16, ReLU | | |
| Dense 1, Sigmoid | outputs a probability between 0 and 1 | binary classification |

Optimizer Adam, loss binary cross-entropy, metric accuracy, 30 epochs, batch size 32.
A probability of 0.5 or more means "Churn".
Risk level: below 30% = Low, 30-60% = Medium, 60% and above = High.

## 6. Preprocessing (and how data leakage is avoided)

1. `TotalCharges` is text in the CSV (blank for new customers); it is converted to numbers.
2. The data is split 80:20 (stratified, seed 42) **before** any fitting.
3. The preprocessor is fitted on the **training rows only**:
   - numbers: median for missing values, then standard scaling
   - categories: most frequent for missing values, then one-hot encoding
4. The test rows are only transformed, never fitted.
5. 10% of the training rows are used as validation data during training, so the validation curves never see the test set.

The model uses the 16 features in the prediction form. Columns not in the form
(`customerID`, `MultipleLines`, `StreamingTV`, `StreamingMovies`) are not used, so the prediction page and training use
exactly the same inputs.

## 7. Pages

| Page | What it shows |
|------|---------------|
| Dashboard | total / churned / retained / churn rate, distribution, pie chart, churn analysis |
| Customer Prediction | 16-field form, churn result, probability, risk level, gauge |
| Data Analysis | gender, contract, tenure, monthly charges, internet service (Plotly) |
| Model Performance | accuracy, precision, recall, F1, confusion matrix, accuracy and loss curves |
| Dataset | preview, record and column counts, churn distribution, CSV download |

## 8. How to test every feature

1. **Dashboard / Analysis / Dataset**: open each page; numbers should match the CSV (7,043 rows, 21 columns, about 26.5% churn for the real file).
2. **Prediction**: try these two customers.
   - High-risk profile: Month-to-month, Fiber optic, tenure 2, Electronic check, no add-ons, monthly 85. You should see a high churn probability.
   - Low-risk profile: Two year contract, DSL, tenure 60, credit card (automatic), all add-ons Yes, monthly 65. You should see a low churn probability.
   The exact percentages depend on your trained model, so use your own run for the report.
3. **Model Performance**: needs `python train_model.py` first; values come from `models/metrics.json`.
4. **Error handling**: delete `models/` and press Predict (a friendly message appears); upload a wrong CSV (a message lists missing columns).

## 9. Troubleshooting

- `TensorFlow is not installed`: run `pip install -r requirements.txt` inside the activated venv.
- `Trained model not found`: run `python train_model.py` first.
- `Dataset not found`: check the file name and the `dataset/` folder, or upload it in the sidebar.

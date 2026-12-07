"""
generate_sample_data.py
-----------------------
FOR PIPELINE TESTING ONLY.

Creates a SYNTHETIC (made-up) file with the same columns as the IBM Telco
dataset so you can check that the code runs when you do not have the real
CSV yet. It is written to dataset/sample_synthetic_telco.csv and is NOT the
real data. Never report metrics trained on it as your project results.

Run:  python generate_sample_data.py
Then: python train_model.py --data dataset/sample_synthetic_telco.csv
"""

import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
N = 3000

internet = rng.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
contract = rng.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24])
tenure = rng.integers(0, 73, N)
has_net = internet != "No"


def addon():
    return np.where(has_net, rng.choice(["Yes", "No"], N), "No internet service")


monthly = np.where(
    internet == "Fiber optic", rng.normal(90, 12, N),
    np.where(internet == "DSL", rng.normal(55, 10, N), rng.normal(22, 4, N)),
).clip(18, 120).round(2)
total = (monthly * tenure).round(2).astype(object)
total[tenure == 0] = " "          # the real file has blank TotalCharges for new customers

# churn probability driven by contract, tenure, fibre, charges
logit = (-0.6
         + np.where(contract == "Month-to-month", 1.2, np.where(contract == "One year", -0.4, -1.4))
         - 0.03 * tenure
         + np.where(internet == "Fiber optic", 0.6, 0)
         + 0.01 * (monthly - 65))
churn = rng.random(N) < 1 / (1 + np.exp(-logit))

df = pd.DataFrame({
    "customerID": [f"SYN-{i:05d}" for i in range(N)],
    "gender": rng.choice(["Female", "Male"], N),
    "SeniorCitizen": rng.choice([0, 1], N, p=[0.84, 0.16]),
    "Partner": rng.choice(["Yes", "No"], N),
    "Dependents": rng.choice(["Yes", "No"], N, p=[0.3, 0.7]),
    "tenure": tenure,
    "PhoneService": rng.choice(["Yes", "No"], N, p=[0.9, 0.1]),
    "MultipleLines": rng.choice(["Yes", "No", "No phone service"], N),
    "InternetService": internet,
    "OnlineSecurity": addon(),
    "OnlineBackup": addon(),
    "DeviceProtection": addon(),
    "TechSupport": addon(),
    "StreamingTV": addon(),
    "StreamingMovies": addon(),
    "Contract": contract,
    "PaperlessBilling": rng.choice(["Yes", "No"], N, p=[0.6, 0.4]),
    "PaymentMethod": rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], N),
    "MonthlyCharges": monthly,
    "TotalCharges": total,
    "Churn": np.where(churn, "Yes", "No"),
})

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "sample_synthetic_telco.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df)} SYNTHETIC rows to {out}")

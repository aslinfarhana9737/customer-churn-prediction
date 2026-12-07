"""
app.py  -  Streamlit dashboard for "Customer Churn Prediction Using DNN"

Run:  streamlit run app.py
"""

import io
import json
import os

import pandas as pd
import streamlit as st

import visualization as viz
from predict import load_artifacts, predict_churn
from preprocessing import (
    CATEGORY_OPTIONS,
    DATASET_PATH,
    METRICS_PATH,
    clean_data,
    load_dataset,
)

st.set_page_config(page_title="Churn Prediction DNN", page_icon="📉", layout="wide")

# --------------------------------------------------------------------------
# Styling (blue / white / purple theme)
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1250px;}
    [data-testid="stSidebar"] {background: linear-gradient(180deg, #1E1B4B 0%, #3730A3 60%, #5B21B6 100%);}
    [data-testid="stSidebar"] * {color: #F5F3FF !important;}
    h1, h2, h3 {color: #1E1B4B;}
    .page-title {font-size: 2rem; font-weight: 800; color: #1E1B4B; margin-bottom: 0;}
    .page-sub {color: #6B7280; margin-bottom: 1.2rem;}
    .card {background: #FFFFFF; border-radius: 16px; padding: 18px 20px;
           box-shadow: 0 4px 16px rgba(76, 29, 149, 0.10); border-left: 6px solid #2563EB;}
    .card.purple {border-left-color: #7C3AED;}
    .card .label {color: #6B7280; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;}
    .card .value {color: #1E1B4B; font-size: 2rem; font-weight: 800;}
    .result {border-radius: 16px; padding: 22px; color: white; text-align: center;}
    .result.churn {background: linear-gradient(135deg, #7C3AED, #4C1D95);}
    .result.stay {background: linear-gradient(135deg, #2563EB, #1E40AF);}
    .result h2 {color: white; margin: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


def card(label, value, purple=False):
    css = "card purple" if purple else "card"
    st.markdown(
        f'<div class="{css}"><div class="label">{label}</div><div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data + model loading (cached so they are not reloaded on every click)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_local_csv(path, modified_time):
    return load_dataset(path)


@st.cache_data(show_spinner=False)
def read_uploaded_csv(content):
    return load_dataset(io.BytesIO(content))


@st.cache_resource(show_spinner="Loading trained model...")
def get_artifacts():
    return load_artifacts()


def get_raw_data():
    """Uploaded file first, otherwise the local dataset/ file. None if neither."""
    uploaded = st.session_state.get("uploaded_bytes")
    try:
        if uploaded is not None:
            return read_uploaded_csv(uploaded)
        if os.path.exists(DATASET_PATH):
            return read_local_csv(DATASET_PATH, os.path.getmtime(DATASET_PATH))
    except (ValueError, FileNotFoundError) as err:
        st.error(str(err))
    return None


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.markdown("## 📉 Churn Predictor")
st.sidebar.caption("Deep Neural Network · TensorFlow / Keras")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Dashboard", "🔮 Customer Prediction", "📊 Data Analysis",
     "🎯 Model Performance", "🗂️ Dataset"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
upload = st.sidebar.file_uploader("Upload Telco CSV (optional)", type=["csv"])
if upload is not None:
    st.session_state["uploaded_bytes"] = upload.getvalue()
    if st.sidebar.button("Save upload to dataset/ folder"):
        try:
            os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
            with open(DATASET_PATH, "wb") as f:
                f.write(st.session_state["uploaded_bytes"])
            st.sidebar.success("Saved. You can now run: python train_model.py")
        except OSError as err:
            st.sidebar.error(f"Could not save the file: {err}")

raw = get_raw_data()
df = None
if raw is not None:
    try:
        df = clean_data(raw)
    except (KeyError, ValueError) as err:
        st.error(f"The dataset could not be cleaned: {err}")

no_data_msg = (
    "No dataset found. Download **WA_Fn-UseC_-Telco-Customer-Churn.csv** from Kaggle "
    "(blastchar/telco-customer-churn), put it in the `dataset/` folder, "
    "or upload it using the sidebar."
)

# --------------------------------------------------------------------------
# Page 1: Dashboard
# --------------------------------------------------------------------------
if page.endswith("Dashboard"):
    page_header("Customer Churn Dashboard", "Overview of the customer base")
    if df is None:
        st.warning(no_data_msg)
    else:
        s = viz.churn_summary(df)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            card("Total Customers", f"{s['total']:,}")
        with c2:
            card("Churned Customers", f"{s['churned']:,}", purple=True)
        with c3:
            card("Retained Customers", f"{s['retained']:,}")
        with c4:
            card("Churn Rate", f"{s['rate']:.1f}%", purple=True)

        st.write("")
        left, right = st.columns(2)
        left.plotly_chart(viz.customer_distribution(df, "Contract"), use_container_width=True)
        right.plotly_chart(viz.churn_pie(df), use_container_width=True)

        st.subheader("Customer Churn Analysis")
        left, right = st.columns(2)
        left.plotly_chart(viz.churn_rate_by(df, "Contract", "Churn Rate (%) by Contract"),
                          use_container_width=True)
        right.plotly_chart(viz.churn_rate_by(df, "PaymentMethod", "Churn Rate (%) by Payment Method"),
                           use_container_width=True)

# --------------------------------------------------------------------------
# Page 2: Customer Prediction
# --------------------------------------------------------------------------
elif page.endswith("Customer Prediction"):
    page_header("Customer Prediction", "Enter customer details and predict whether they will leave")

    opt = CATEGORY_OPTIONS
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", opt["gender"])
        senior = st.selectbox("Senior Citizen", opt["SeniorCitizen"])
        partner = st.selectbox("Partner", opt["Partner"])
        dependents = st.selectbox("Dependents", opt["Dependents"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
        phone = st.selectbox("Phone Service", opt["PhoneService"])
    with col2:
        internet = st.selectbox("Internet Service", opt["InternetService"])
        # Add-on services only exist if the customer has internet service
        if internet == "No":
            addon_options = ["No internet service"]
        else:
            addon_options = ["Yes", "No"]
        security = st.selectbox("Online Security", addon_options, key=f"sec_{internet}")
        backup = st.selectbox("Online Backup", addon_options, key=f"bak_{internet}")
        protection = st.selectbox("Device Protection", addon_options, key=f"dev_{internet}")
        support = st.selectbox("Tech Support", addon_options, key=f"sup_{internet}")
    with col3:
        contract = st.selectbox("Contract Type", opt["Contract"])
        paperless = st.selectbox("Paperless Billing", opt["PaperlessBilling"])
        payment = st.selectbox("Payment Method", opt["PaymentMethod"])
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0,
                                  value=70.0, step=0.5)
        auto_total = st.checkbox("Calculate Total Charges as tenure × monthly", value=True)
        if auto_total:
            total = round(tenure * monthly, 2)
            st.caption(f"Total Charges: ${total:,.2f}")
        else:
            total = st.number_input("Total Charges ($)", min_value=0.0, value=800.0, step=10.0)

    if st.button("🔮 Predict Churn", type="primary"):
        customer = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": support, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }
        try:
            model, preprocessor = get_artifacts()
            result = predict_churn(customer, model, preprocessor)
        except FileNotFoundError as err:
            st.error(f"{err}")
            result = None
        except ValueError as err:
            st.error(f"Invalid input: {err}")
            result = None
        except Exception as err:  # unexpected problem (e.g. corrupted model file)
            st.error(f"Prediction failed: {err}")
            result = None

        if result:
            churn = result["prediction"] == "Churn"
            css = "churn" if churn else "stay"
            icon = "⚠️" if churn else "✅"
            st.markdown(
                f'<div class="result {css}"><h2>{icon} {result["prediction"]}</h2>'
                f'<p>Risk level: <b>{result["risk"]}</b></p></div>',
                unsafe_allow_html=True,
            )
            a, b = st.columns([1, 1])
            a.plotly_chart(viz.probability_gauge(result["probability_percent"]),
                           use_container_width=True)
            with b:
                st.metric("Churn probability", f"{result['probability_percent']:.2f}%")
                st.metric("Risk level", result["risk"])
                st.caption("Low: below 30% · Medium: 30–60% · High: 60% and above")

# --------------------------------------------------------------------------
# Page 3: Data Analysis
# --------------------------------------------------------------------------
elif page.endswith("Data Analysis"):
    page_header("Data Analysis", "Which customers leave, and why might they?")
    if df is None:
        st.warning(no_data_msg)
    else:
        st.plotly_chart(viz.churn_pie(df), use_container_width=True)
        l, r = st.columns(2)
        l.plotly_chart(viz.churn_count_by(df, "gender", "Gender-wise Churn"), use_container_width=True)
        r.plotly_chart(viz.churn_count_by(df, "Contract", "Contract-wise Churn"), use_container_width=True)
        l, r = st.columns(2)
        l.plotly_chart(viz.tenure_churn(df), use_container_width=True)
        r.plotly_chart(viz.churn_count_by(df, "InternetService", "Internet Service Analysis"),
                       use_container_width=True)
        l, r = st.columns(2)
        l.plotly_chart(viz.monthly_charges_hist(df), use_container_width=True)
        r.plotly_chart(viz.monthly_charges_box(df), use_container_width=True)

# --------------------------------------------------------------------------
# Page 4: Model Performance
# --------------------------------------------------------------------------
elif page.endswith("Model Performance"):
    page_header("Model Performance", "Metrics calculated on the 20% test set")
    metrics = load_metrics()
    if metrics is None:
        st.info("No metrics yet. Run `python train_model.py` to train the model first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            card("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        with c2:
            card("Precision", f"{metrics['precision'] * 100:.2f}%", purple=True)
        with c3:
            card("Recall", f"{metrics['recall'] * 100:.2f}%")
        with c4:
            card("F1-Score", f"{metrics['f1_score'] * 100:.2f}%", purple=True)

        st.write("")
        l, r = st.columns([1, 2])
        with l:
            st.pyplot(viz.confusion_matrix_figure(metrics["confusion_matrix"]))
        with r:
            st.plotly_chart(
                viz.training_curve(metrics["history"], "accuracy", "val_accuracy",
                                   "Training vs Validation Accuracy", "Accuracy"),
                use_container_width=True)
        st.plotly_chart(
            viz.training_curve(metrics["history"], "loss", "val_loss",
                               "Training vs Validation Loss", "Loss"),
            use_container_width=True)
        st.caption(f"Trained for {metrics.get('epochs', '?')} epochs, batch size "
                   f"{metrics.get('batch_size', '?')}, on {metrics.get('dataset_rows', '?')} records.")

# --------------------------------------------------------------------------
# Page 5: Dataset
# --------------------------------------------------------------------------
else:
    page_header("Dataset", "IBM Telco Customer Churn data")
    if raw is None or df is None:
        st.warning(no_data_msg)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            card("Total Records", f"{len(raw):,}")
        with c2:
            card("Columns", f"{raw.shape[1]}", purple=True)
        with c3:
            card("Churn Rate", f"{viz.churn_summary(df)['rate']:.1f}%")

        st.write("")
        rows = st.slider("Rows to preview", 5, 100, 10)
        st.dataframe(raw.head(rows), use_container_width=True)

        l, r = st.columns(2)
        l.plotly_chart(viz.churn_pie(df), use_container_width=True)
        r.plotly_chart(viz.customer_distribution(df, "InternetService"), use_container_width=True)

        st.download_button(
            "⬇️ Download dataset (CSV)",
            data=raw.to_csv(index=False).encode("utf-8"),
            file_name="telco_customer_churn.csv",
            mime="text/csv",
        )

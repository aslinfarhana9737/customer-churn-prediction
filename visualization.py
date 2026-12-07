"""
visualization.py
----------------
All charts used by the Streamlit app (Plotly for interactive charts,
Matplotlib for the confusion matrix).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BLUE = "#2563EB"
PURPLE = "#7C3AED"
LIGHT = "#EEF2FF"
DARK = "#1E1B4B"
CHURN_COLORS = {"No": BLUE, "Yes": PURPLE}


def _style(fig, height=380):
    """Shared look for every Plotly chart."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13),
        margin=dict(l=20, r=20, t=60, b=20),
        legend_title_text="",
        title_font=dict(size=17, color=DARK),
    )
    return fig


# --------------------------------------------------------------------------
# Summary numbers
# --------------------------------------------------------------------------
def churn_summary(df):
    total = len(df)
    churned = int(df["ChurnFlag"].sum())
    retained = total - churned
    rate = (churned / total * 100) if total else 0.0
    return {"total": total, "churned": churned, "retained": retained, "rate": rate}


# --------------------------------------------------------------------------
# Dashboard / analysis charts
# --------------------------------------------------------------------------
def churn_pie(df):
    counts = df["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0).reset_index()
    counts.columns = ["Churn", "Customers"]
    counts["Status"] = counts["Churn"].map({"No": "Retained", "Yes": "Churned"})
    fig = px.pie(
        counts, names="Status", values="Customers", hole=0.45,
        color="Status", color_discrete_map={"Retained": BLUE, "Churned": PURPLE},
        title="Churn vs Non-Churn",
    )
    fig.update_traces(textinfo="percent+label")
    return _style(fig)


def customer_distribution(df, column="Contract"):
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "Customers"]
    fig = px.bar(
        counts, x=column, y="Customers", text="Customers",
        title=f"Customer Distribution by {column}",
        color_discrete_sequence=[BLUE],
    )
    fig.update_traces(textposition="outside")
    return _style(fig)


def churn_count_by(df, column, title=None):
    """Grouped bar: number of churned / retained customers per category."""
    counts = df.groupby([column, "Churn"]).size().reset_index(name="Customers")
    fig = px.bar(
        counts, x=column, y="Customers", color="Churn", barmode="group",
        color_discrete_map=CHURN_COLORS, text="Customers",
        title=title or f"Churn by {column}",
    )
    return _style(fig)


def churn_rate_by(df, column, title=None):
    """Bar: churn rate (%) per category."""
    rate = (df.groupby(column)["ChurnFlag"].mean() * 100).reset_index(name="Churn Rate (%)")
    rate["Churn Rate (%)"] = rate["Churn Rate (%)"].round(1)
    fig = px.bar(
        rate, x=column, y="Churn Rate (%)", text="Churn Rate (%)",
        title=title or f"Churn Rate (%) by {column}",
        color_discrete_sequence=[PURPLE],
    )
    fig.update_traces(textposition="outside")
    return _style(fig)


def tenure_churn(df):
    """Churn rate for tenure groups (months)."""
    bins = [-1, 12, 24, 48, 72, np.inf]
    labels = ["0-12", "13-24", "25-48", "49-72", "72+"]
    data = df.copy()
    data["Tenure Group"] = pd.cut(data["tenure"], bins=bins, labels=labels)
    rate = (
        data.groupby("Tenure Group", observed=True)["ChurnFlag"].mean() * 100
    ).reset_index(name="Churn Rate (%)")
    rate["Churn Rate (%)"] = rate["Churn Rate (%)"].round(1)
    fig = px.bar(
        rate, x="Tenure Group", y="Churn Rate (%)", text="Churn Rate (%)",
        title="Churn Rate (%) by Tenure (months)",
        color_discrete_sequence=[BLUE],
    )
    fig.update_traces(textposition="outside")
    return _style(fig)


def monthly_charges_hist(df):
    fig = px.histogram(
        df, x="MonthlyCharges", color="Churn", nbins=30, barmode="overlay",
        opacity=0.7, color_discrete_map=CHURN_COLORS,
        title="Monthly Charges Distribution",
    )
    return _style(fig)


def monthly_charges_box(df):
    fig = px.box(
        df, x="Churn", y="MonthlyCharges", color="Churn",
        color_discrete_map=CHURN_COLORS, title="Monthly Charges by Churn",
    )
    return _style(fig)


# --------------------------------------------------------------------------
# Model performance charts
# --------------------------------------------------------------------------
def confusion_matrix_figure(cm):
    """Matplotlib confusion matrix. `cm` = [[TN, FP], [FN, TP]]."""
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Purples")
    labels = ["Not Churn", "Churn"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (test set)")
    threshold = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > threshold else DARK)
    fig.tight_layout()
    return fig


def training_curve(history, train_key, val_key, title, y_title):
    """Line chart of a training metric and its validation version per epoch."""
    fig = go.Figure()
    if train_key in history:
        epochs = list(range(1, len(history[train_key]) + 1))
        fig.add_trace(go.Scatter(x=epochs, y=history[train_key], mode="lines+markers",
                                 name="Training", line=dict(color=BLUE, width=3)))
    if val_key in history:
        epochs = list(range(1, len(history[val_key]) + 1))
        fig.add_trace(go.Scatter(x=epochs, y=history[val_key], mode="lines+markers",
                                 name="Validation", line=dict(color=PURPLE, width=3)))
    fig.update_layout(title=title, xaxis_title="Epoch", yaxis_title=y_title)
    return _style(fig)


# --------------------------------------------------------------------------
# Prediction result
# --------------------------------------------------------------------------
def probability_gauge(probability_percent):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability_percent,
        number={"suffix": "%"},
        title={"text": "Churn Probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": PURPLE},
            "steps": [
                {"range": [0, 30], "color": "#DBEAFE"},
                {"range": [30, 60], "color": "#E9D5FF"},
                {"range": [60, 100], "color": "#C4B5FD"},
            ],
            "threshold": {"line": {"color": DARK, "width": 4}, "value": 50},
        },
    ))
    return _style(fig, height=300)

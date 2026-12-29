
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

# Load trained model and files
model = joblib.load(BASE_DIR / "model" / "kmeans_model.pkl")
scaler = joblib.load(BASE_DIR / "model" / "scaler.pkl")
feature_columns = joblib.load(BASE_DIR / "model" / "feature_columns.pkl")

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "Mall_Customers.csv")

# Predict clusters
df["Cluster"] = model.predict(
    scaler.transform(df[feature_columns])
)

# Dashboard title
st.title("Customer Segmentation Dashboard")
st.write(
    "Discover customer groups using Machine Learning "
    "and K-Means clustering."
)

st.divider()

# Customer Overview
st.subheader("Customer Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(df))
col2.metric("Number of Segments", df["Cluster"].nunique())
col3.metric(
    "Average Spending Score",
    round(df["Spending Score (1-100)"].mean(), 2)
)

st.divider()

# Predict Customer Segment
st.subheader("Predict Customer Segment")

age = st.slider("Customer Age", 18, 70, 30)
income = st.slider("Annual Income (k$)", 15, 140, 60)
spending = st.slider("Spending Score", 1, 100, 50)

if st.button("Predict Customer Segment"):

    customer = pd.DataFrame(
        [[age, income, spending]],
        columns=feature_columns
    )

    customer_scaled = scaler.transform(customer)

    prediction = model.predict(customer_scaled)[0]

    st.success(
        f"This customer belongs to Cluster {prediction}"
    )

st.divider()

# Customer Segments Visualization
st.subheader("Customer Segments Visualization")

fig, ax = plt.subplots(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="viridis",
    s=90,
    ax=ax
)

ax.set_title("Customer Segments")
st.pyplot(fig)
plt.close(fig)

st.divider()

# Cluster Analysis
st.subheader("Cluster Analysis")

cluster_analysis = df.groupby("Cluster").agg({
    "Age": "mean",
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
}).round(2)

cluster_analysis = cluster_analysis.rename(columns={
    "Age": "Average Age",
    "Annual Income (k$)": "Average Income",
    "Spending Score (1-100)": "Average Spending Score",
    "CustomerID": "Number of Customers"
})

st.dataframe(
    cluster_analysis,
    use_container_width=True
)

st.divider()

# Customers per Segment
st.subheader("Customers per Segment")

fig, ax = plt.subplots(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Cluster",
    hue="Cluster",
    palette="viridis",
    legend=False,
    ax=ax
)

ax.set_title("Number of Customers in Each Segment")

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Customer Segmentation Project | Machine Learning"
)

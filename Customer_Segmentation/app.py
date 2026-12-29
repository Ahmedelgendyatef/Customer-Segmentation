import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

model = joblib.load("model/kmeans_model.pkl")
scaler = joblib.load("model/scaler.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

df = pd.read_csv("data/Mall_Customers.csv")

df["Cluster"] = model.predict(
    scaler.transform(df[feature_columns])
)

st.title("Customer Segmentation Dashboard")
st.write("Discover customer groups using Machine Learning and K-Means clustering.")

st.subheader("Customer Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(df))
col2.metric("Number of Segments", df["Cluster"].nunique())
col3.metric("Average Spending Score", round(df["Spending Score (1-100)"].mean(), 2))

st.divider()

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

    st.success(f"This customer belongs to Cluster {prediction}")

st.divider()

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

st.dataframe(cluster_analysis, use_container_width=True)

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

st.caption("Customer Segmentation Project | Machine Learning")
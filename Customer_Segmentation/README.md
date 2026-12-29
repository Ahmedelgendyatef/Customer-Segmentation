# Customer Segmentation

## Project Description

Customer Segmentation is a Machine Learning project that groups customers into different segments based on their age, annual income, and spending score.

The project uses unsupervised learning techniques, particularly K-Means Clustering, to identify groups of customers with similar characteristics and purchasing behavior.

An interactive Streamlit dashboard is also developed to visualize customer segments and predict the segment of a new customer.

## Dataset

- **Dataset Name:** Mall Customer Segmentation Dataset
- **Source:** [Kaggle – Mall Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **Number of Customers:** 200
- **Number of Original Features:** 5

### Dataset Features

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- K-Means Clustering
- DBSCAN
- Streamlit
- Joblib
- Jupyter Notebook

## Project Workflow

1. Data loading and inspection.
2. Exploratory Data Analysis (EDA).
3. Data visualization.
4. Feature selection.
5. Feature scaling using StandardScaler.
6. Finding the optimal number of clusters using Elbow Method.
7. Evaluating clusters using Silhouette Score.
8. Customer segmentation using K-Means.
9. Experimenting with DBSCAN.
10. Cluster analysis and visualization.
11. Saving the trained model.
12. Building an interactive Streamlit dashboard.

## Features

- Customer segmentation using Machine Learning.
- Interactive customer segment prediction.
- Customer cluster visualization.
- Cluster analysis and statistics.
- Customer distribution charts.

## Live Demo

[Open Streamlit App](https://customer-segmentation-ewzgtdhppmyfv83ke83zww.streamlit.app/)

## GitHub Repository

[View Project on GitHub](https://github.com/Ahmedelgendyatef/Customer-Segmentation)

## Run the Project Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Customer_Segmentation
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## Project Structure

```text
Customer_Segmentation/
├── data/
├── model/
├── customer_segmentation.ipynb
├── app.py
├── requirements.txt
├── README.md
├── CONTRIBUTIONS.md
└── .gitignore
```

## Team Members

- Ahmed Atef Elgendy
- Zakaria Yehia Zekry

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for team responsibilities.

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("diabetes.csv")

st.title("Healthcare Predictive Analytics Dashboard")

# -----------------------------
# Sidebar Filters
# -----------------------------

st.sidebar.header("Combination Filters")

# Age Group Filter
age_filter = st.sidebar.selectbox(
    "Select Age Group",
    ["All", "20-30", "30-40", "40-50", "50+"]
)

# BMI Category Filter
bmi_filter = st.sidebar.selectbox(
    "Select BMI Category",
    ["All", "Underweight", "Normal", "Overweight", "Obese"]
)

# Pregnancies Filter
preg_filter = st.sidebar.selectbox(
    "Pregnancy Count",
    ["All", "0-2", "3-5", "6+"]
)

# -----------------------------
# Apply Filters
# -----------------------------

filtered_df = df.copy()

if age_filter == "20-30":
    filtered_df = filtered_df[(filtered_df["Age"] >= 20) & (filtered_df["Age"] <= 30)]

elif age_filter == "30-40":
    filtered_df = filtered_df[(filtered_df["Age"] >= 30) & (filtered_df["Age"] <= 40)]

elif age_filter == "40-50":
    filtered_df = filtered_df[(filtered_df["Age"] >= 40) & (filtered_df["Age"] <= 50)]

elif age_filter == "50+":
    filtered_df = filtered_df[(filtered_df["Age"] >= 50)]


# BMI filter
if bmi_filter == "Underweight":
    filtered_df = filtered_df[filtered_df["BMI"] < 18.5]

elif bmi_filter == "Normal":
    filtered_df = filtered_df[(filtered_df["BMI"] >= 18.5) & (filtered_df["BMI"] < 25)]

elif bmi_filter == "Overweight":
    filtered_df = filtered_df[(filtered_df["BMI"] >= 25) & (filtered_df["BMI"] < 30)]

elif bmi_filter == "Obese":
    filtered_df = filtered_df[filtered_df["BMI"] >= 30]


# Pregnancy filter
if preg_filter == "0-2":
    filtered_df = filtered_df[(filtered_df["Pregnancies"] >= 0) & (filtered_df["Pregnancies"] <= 2)]

elif preg_filter == "3-5":
    filtered_df = filtered_df[(filtered_df["Pregnancies"] >= 3) & (filtered_df["Pregnancies"] <= 5)]

elif preg_filter == "6+":
    filtered_df = filtered_df[filtered_df["Pregnancies"] >= 6]

# -----------------------------
# Metrics
# -----------------------------

col1, col2, col3 = st.columns(3)

col1.metric("Total Patients", len(filtered_df))
col2.metric("Diabetes Cases", filtered_df["Outcome"].sum())
col3.metric("Non-Diabetes Cases", len(filtered_df) - filtered_df["Outcome"].sum())

# -----------------------------
# Dataset Preview
# -----------------------------

st.subheader("Filtered Dataset")
st.dataframe(filtered_df.head())

# -----------------------------
# Diabetes Distribution
# -----------------------------

st.subheader("Diabetes Distribution")

fig, ax = plt.subplots()
sns.countplot(x="Outcome", data=filtered_df, ax=ax)
st.pyplot(fig)

# -----------------------------
# Correlation Heatmap
# -----------------------------

st.subheader("Correlation Heatmap")

fig2, ax2 = plt.subplots(figsize=(10,6))
sns.heatmap(filtered_df.corr(), cmap="coolwarm", ax=ax2)
st.pyplot(fig2)

import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree

# Load model
with open("models/rf_regressor.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load dataset
data = load_diabetes()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target

# Features
x = df.drop("target", axis=1)
y = df["target"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Scale
x_test_scaled = scaler.transform(x_test)

# Predictions
y_pred = model.predict(x_test_scaled)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Page config
st.set_page_config(
    page_title="Random Forest Regressor",
    layout="centered"
)

# Title
st.title("Random Forest Regressor - Diabetes Progression Prediction")

# Performance
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.3f}")
c2.metric("RMSE", f"{rmse:.3f}")

c3, c4 = st.columns(2)
c3.metric("R² Score", f"{r2:.3f}")
c4.metric("Trees", "200")

# Hyperparameters
st.subheader("Model Hyperparameters")

h1, h2 = st.columns(2)
h1.metric("Max Depth", "10")
h2.metric("Max Features", "sqrt")

h3, h4 = st.columns(2)
h3.metric("Min Samples Split", "5")
h4.metric("Min Samples Leaf", "2")

# Actual vs Predicted
st.subheader("Actual vs Predicted")

fig1, ax1 = plt.subplots()

ax1.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax1.set_xlabel("Actual Values")
ax1.set_ylabel("Predicted Values")

st.pyplot(fig1)

# Residual Plot
st.subheader("Residual Plot")

residuals = y_test - y_pred

fig2, ax2 = plt.subplots()

ax2.scatter(
    y_pred,
    residuals,
    alpha=0.6
)

ax2.axhline(y=0)

ax2.set_xlabel("Predicted Values")
ax2.set_ylabel("Residuals")

st.pyplot(fig2)

# Feature Importance
st.subheader("Feature Importance")

feature_importance = pd.DataFrame({
    "Feature": x.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

fig3, ax3 = plt.subplots()

ax3.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax3.invert_yaxis()

st.pyplot(fig3)

# Random Forest Tree Visualization
st.subheader("Random Forest Tree Visualization")

fig4, ax4 = plt.subplots(figsize=(20, 10))

plot_tree(
    model.estimators_[0],
    feature_names=x.columns,
    filled=True,
    rounded=True,
    max_depth=3
)

st.pyplot(fig4)

# Prediction Section
st.subheader("Enter Patient Details")

age = st.slider("Age", -0.2, 0.2, 0.0)
sex = st.slider("Sex", -0.2, 0.2, 0.0)
bmi = st.slider("Body Mass Index (BMI)", -0.2, 0.2, 0.0)
bp = st.slider("Blood Pressure", -0.2, 0.2, 0.0)

s1 = st.slider("Total Serum Cholesterol (S1)", -0.2, 0.2, 0.0)
s2 = st.slider("LDL Cholesterol (S2)", -0.2, 0.2, 0.0)
s3 = st.slider("HDL Cholesterol (S3)", -0.2, 0.2, 0.0)
s4 = st.slider("Cholesterol / HDL Ratio (S4)", -0.2, 0.2, 0.0)
s5 = st.slider("Serum Triglycerides (S5)", -0.2, 0.2, 0.0)
s6 = st.slider("Blood Sugar Level (S6)", -0.2, 0.2, 0.0)

if st.button("Predict"):

    input_data = pd.DataFrame([[
        age, sex, bmi, bp,
        s1, s2, s3, s4, s5, s6
    ]], columns=x.columns)

    scaled_input = scaler.transform(input_data)

    prediction = model.predict(scaled_input)[0]

    if prediction < 100:
        st.success(f"Low Disease Progression Risk\nScore: {prediction:.2f}")

    elif prediction < 200:
        st.warning(f"Moderate Disease Progression Risk\nScore: {prediction:.2f}")

    else:
        st.error(f"High Disease Progression Risk\nScore: {prediction:.2f}")
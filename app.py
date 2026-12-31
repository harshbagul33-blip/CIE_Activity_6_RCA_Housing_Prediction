import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="California Housing Price Prediction", page_icon="🏠", layout="wide")
st.title("🏠 California Housing Price Prediction")
st.write("A Multiple Linear Regression application that estimates median house value from housing and location features.")

@st.cache_data
def load_data():
    data = fetch_california_housing(as_frame=True)
    return data.frame

@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }
    return df, X.columns.tolist(), model, metrics, y_test, pred

try:
    df, feature_names, model, metrics, y_test, predictions = train_model()
except Exception as e:
    st.error("The California Housing dataset could not be downloaded. Check your internet connection and refresh the app.")
    st.exception(e)
    st.stop()

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total records", f"{len(df):,}")
c2.metric("Input features", str(len(feature_names)))
c3.metric("Target", "MedHouseVal")
with st.expander("Preview dataset"):
    st.dataframe(df.head(10), use_container_width=True)

st.subheader("Model performance")
m1, m2, m3 = st.columns(3)
m1.metric("Mean Absolute Error (MAE)", f"{metrics['MAE']:.3f}")
m2.metric("Root Mean Squared Error (RMSE)", f"{metrics['RMSE']:.3f}")
m3.metric("R² Score", f"{metrics['R2']:.3f}")
st.caption("The target and error values are expressed in units of $100,000. R² indicates the proportion of target variance explained by the model.")

st.subheader("Explore the data")
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots()
    ax.hist(df["MedHouseVal"], bins=30)
    ax.set_title("Distribution of Median House Values")
    ax.set_xlabel("MedHouseVal (units of $100,000)")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
    plt.close(fig)
with right:
    fig, ax = plt.subplots()
    ax.scatter(df["MedInc"], df["MedHouseVal"], alpha=0.2)
    ax.set_title("Median Income vs House Value")
    ax.set_xlabel("Median Income")
    ax.set_ylabel("Median House Value")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Predict house value")
st.write("Adjust the input values below and select **Predict**.")
defaults = {
    "MedInc": 5.0, "HouseAge": 25.0, "AveRooms": 5.0, "AveBedrms": 1.0,
    "Population": 1000.0, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0
}
limits = {
    "MedInc": (0.5, 15.0), "HouseAge": (1.0, 52.0), "AveRooms": (1.0, 20.0),
    "AveBedrms": (0.5, 5.0), "Population": (1.0, 10000.0), "AveOccup": (1.0, 20.0),
    "Latitude": (32.0, 42.0), "Longitude": (-125.0, -114.0)
}
inputs = {}
cols = st.columns(2)
for i, name in enumerate(feature_names):
    lo, hi = limits[name]
    inputs[name] = cols[i % 2].slider(name, min_value=float(lo), max_value=float(hi),
                                      value=float(defaults[name]), step=0.1)
if st.button("Predict house value", type="primary"):
    row = pd.DataFrame([inputs], columns=feature_names)
    result = float(model.predict(row)[0])
    st.success(f"Estimated median house value: ${result * 100000:,.0f}")
    st.info("This is an educational estimate from a regression model, not a property valuation or financial advice.")

st.subheader("Actual vs predicted values")
fig, ax = plt.subplots()
ax.scatter(y_test, predictions, alpha=0.25)
low = min(float(y_test.min()), float(predictions.min()))
high = max(float(y_test.max()), float(predictions.max()))
ax.plot([low, high], [low, high], linestyle="--")
ax.set_xlabel("Actual value")
ax.set_ylabel("Predicted value")
ax.set_title("Actual vs Predicted")
st.pyplot(fig)
plt.close(fig)

st.subheader("Conclusion")
st.write("The application trains a Multiple Linear Regression model, evaluates its performance using MAE, RMSE and R², visualizes the dataset, and provides an interactive prediction. Model performance depends on the dataset and the selected input values.")
st.caption("Developed for RCA CIE Activity-6 | Student: Harsh Bagul | Zeal College of Engineering and Research, Pune")


import streamlit as st
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Page configuration
st.set_page_config(
    page_title="EnerSight AI",
    page_icon="⚡",
    layout="wide"
)

# Load dataset
energy_df = pd.read_csv("data/Steel_industry_data.csv")

# Convert date column
energy_df["date"] = pd.to_datetime(
    energy_df["date"],
    format="%d/%m/%Y %H:%M"
)

# Main title
st.title("⚡ EnerSight AI")

st.write("AI-Powered Industrial Energy Intelligence Platform")

st.divider()

# Dataset Preview
st.subheader("Dataset Preview")

st.write("Dataset Shape:", energy_df.shape)

st.write("Dataset Columns:")
st.write(energy_df.columns.tolist())

st.dataframe(energy_df.head())

st.divider()

# Missing Values Analysis
st.subheader("Missing Values Analysis")

missing_values = energy_df.isnull().sum()

st.dataframe(
    missing_values.reset_index().rename(
        columns={
            "index": "Column",
            0: "Missing Values"
        }
    )
)

# Handle missing values
energy_df = energy_df.dropna()

st.success("Missing values handled successfully!")

st.write(
    "Dataset Shape After Cleaning:",
    energy_df.shape
)

st.divider()

# Feature Engineering
energy_df["Year"] = energy_df["date"].dt.year
energy_df["Month"] = energy_df["date"].dt.month
energy_df["Day"] = energy_df["date"].dt.day
energy_df["Hour"] = energy_df["date"].dt.hour
energy_df["DayOfWeek"] = energy_df["date"].dt.dayofweek

st.subheader("Feature Engineering")

st.success("Five new features created successfully!")

st.dataframe(energy_df.head())

st.divider()

# Categorical Encoding
st.subheader("Categorical Data Encoding")

label_encoder = LabelEncoder()

energy_df["Load_Type_Encoded"] = label_encoder.fit_transform(
    energy_df["Load_Type"]
)

st.success("Categorical encoding completed!")

encoding_mapping = dict(
    zip(
        label_encoder.classes_,
        label_encoder.transform(label_encoder.classes_)
    )
)

st.write("Load Type Encoding Mapping:")
st.write(encoding_mapping)

st.dataframe(
    energy_df[
        ["Load_Type", "Load_Type_Encoded"]
    ].head(10)
)

st.divider()

# Feature Selection
st.subheader("Feature Selection (X and y)")

feature_columns = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "Load_Type_Encoded"
]

X = energy_df[feature_columns]

y = energy_df["Usage_kWh"]

st.success("Feature selection completed!")

st.write("Input Features (X):")
st.dataframe(X.head())

st.write("Target Variable (y):")
st.dataframe(y.head())

st.write("Number of Input Features:", X.shape[1])

st.write("Number of Target Values:", y.shape[0])

st.divider()

# Train-Test Split
st.subheader("Train-Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

st.success("Train-Test Split completed successfully!")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Training Records",
        X_train.shape[0]
    )

    st.write("Training Features:")

    st.dataframe(X_train.head())

with col2:

    st.metric(
        "Testing Records",
        X_test.shape[0]
    )

    st.write("Testing Features:")

    st.dataframe(X_test.head())

st.write(
    "Training Target Records:",
    y_train.shape[0]
)

st.write(
    "Testing Target Records:",
    y_test.shape[0]
)

st.divider()

# Random Forest Model Training
st.subheader("Random Forest Model Training")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

st.success("Machine Learning Model Trained Successfully!")

# Make predictions
y_pred = model.predict(X_test)

st.divider()

# Model Evaluation
st.subheader("Model Evaluation")

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    round(mae, 2)
)

col2.metric(
    "MSE",
    round(mse, 2)
)

col3.metric(
    "R² Score",
    round(r2, 4)
)

# Actual vs Predicted
st.subheader("Actual vs Predicted Energy Consumption")

comparison = pd.DataFrame({
    "Actual Energy": y_test.values[:20],
    "Predicted Energy": y_pred[:20]
})

st.dataframe(comparison)

st.divider()

# Actual vs Predicted Graph
st.subheader("Prediction Comparison Graph")

st.line_chart(comparison)

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Energy Analysis", "About"]
)

# Dashboard
if page == "Dashboard":

    st.header("Energy Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Energy",
        round(energy_df["Usage_kWh"].sum(), 2)
    )

    col2.metric(
        "Average Usage",
        round(energy_df["Usage_kWh"].mean(), 2)
    )

    col3.metric(
        "Energy Status",
        "Normal"
    )

    st.subheader("Welcome!")

    st.write(
        "Monitor industrial energy consumption "
        "and discover insights using Machine Learning."
    )

# Energy Analysis
elif page == "Energy Analysis":

    st.header("Energy Analysis")

    st.subheader("Energy Consumption Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Energy (kWh)",
        round(energy_df["Usage_kWh"].sum(), 2)
    )

    col2.metric(
        "Average Energy (kWh)",
        round(energy_df["Usage_kWh"].mean(), 2)
    )

    col3.metric(
        "Maximum Energy (kWh)",
        round(energy_df["Usage_kWh"].max(), 2)
    )

    st.subheader("Energy Consumption Graph")

    chart_data = energy_df.set_index("date")[["Usage_kWh"]]

    st.line_chart(chart_data)

    st.subheader("Energy Consumption by Load Type")

    load_usage = energy_df.groupby(
        "Load_Type"
    )["Usage_kWh"].mean()

    st.bar_chart(load_usage)

    st.subheader("Energy Consumption Distribution")

    total_load_usage = energy_df.groupby(
        "Load_Type"
    )["Usage_kWh"].sum()

    st.bar_chart(total_load_usage)

    st.subheader("Check Energy Consumption")

    usage = st.number_input(
        "Enter Energy Consumption (kWh)",
        min_value=0.0
    )

    if st.button("Analyze Energy"):

        if usage > 500:

            st.warning(
                "High energy consumption detected!"
            )

        else:

            st.success(
                "Energy consumption is within "
                "the example threshold."
            )

# About
elif page == "About":

    st.header("About EnerSight AI")

    st.write(
        "EnerSight AI is an industrial energy intelligence "
        "project designed to analyze energy consumption, "
        "predict future usage and identify unusual patterns."
    )

    st.subheader("Project Features")

    st.write("""
    - Industrial energy consumption monitoring
    - Energy usage visualization
    - Load type analysis
    - Machine Learning-based energy prediction
    - Unusual energy consumption detection
    """)


st.subheader("Dataset Preview")

st.dataframe(energy_df.head())

st.subheader("Dataset Information")

st.write("Total Rows:", energy_df.shape[0])
st.write("Total Columns:", energy_df.shape[1])

st.subheader("Missing Values")

st.write(energy_df.isnull().sum())

# Prepare data for Machine Learning

energy_df = energy_df.dropna()

# Encode categorical columns
encoder = LabelEncoder()

for column in energy_df.select_dtypes(include=["object"]).columns:
    energy_df[column] = encoder.fit_transform(energy_df[column])

st.subheader("Prepared Dataset")

st.dataframe(energy_df.head())

st.success("Dataset preparation completed!")

# Train Machine Learning Model

X = energy_df.drop(columns=["Usage_kWh", "date"])
y = energy_df["Usage_kWh"]

# Sort dataset based on date
energy_df = energy_df.sort_values(by="date")

# Prepare features and target again
X = energy_df.drop(columns=["Usage_kWh", "date"])
y = energy_df["Usage_kWh"]

# Time-based split
split_index = int(len(energy_df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Create model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict energy consumption
y_pred = model.predict(X_test)

st.subheader("Random Forest Model Results")

st.success("Model trained successfully!")

# Model Evaluation

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", round(mae, 4))
col2.metric("MSE", round(mse, 4))
col3.metric("R² Score", round(r2, 4))

st.subheader("Time-Based Validation Check")

st.write("Training rows:", len(X_train))
st.write("Testing rows:", len(X_test))

st.write("Training start:", energy_df["date"].iloc[0])
st.write("Training end:", energy_df["date"].iloc[len(X_train)-1])

st.write("Testing start:", energy_df["date"].iloc[len(X_train)])
st.write("Testing end:", energy_df["date"].iloc[-1])

import matplotlib.pyplot as plt

st.subheader("Actual vs Predicted Energy Consumption")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    y_test.values[:100],
    label="Actual Energy Usage"
)

ax.plot(
    y_pred[:100],
    label="Predicted Energy Usage"
)

ax.set_xlabel("Test Samples")
ax.set_ylabel("Energy Usage (kWh)")
ax.set_title("Actual vs Predicted Energy Consumption")

ax.legend()
ax.grid(True)

st.pyplot(fig)

st.divider()

st.subheader("⚡ Predict Energy Consumption")

st.write("Enter industrial energy readings to predict energy usage.")

input_data = {}

for column in X.columns:
    input_data[column] = st.number_input(
        f"Enter {column}",
        value=float(X[column].mean())
    )

if st.button("Predict Energy Consumption"):

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)

    st.success(
        f"Predicted Energy Consumption: {prediction[0]:.2f} kWh"
    )

    st.divider()

st.subheader("📈 Energy Consumption Trend")

daily_energy = energy_df.copy()

daily_energy["date"] = pd.to_datetime(daily_energy["date"])

daily_energy = daily_energy.groupby(
    daily_energy["date"].dt.date
)["Usage_kWh"].sum()

st.line_chart(daily_energy)

st.metric(
    "Total Energy Consumption",
    f"{energy_df['Usage_kWh'].sum():,.2f} kWh"
)

st.metric(
    "Average Energy Consumption",
    f"{energy_df['Usage_kWh'].mean():,.2f} kWh"
)

st.divider()

st.subheader("🏭 Energy Consumption by Operating Type")

operating_energy = energy_df.groupby(
    "WeekStatus"
)["Usage_kWh"].mean()

st.bar_chart(operating_energy)

st.write(
    "This chart compares average energy consumption "
    "between different operating days."
)

st.divider()

st.subheader("🔍 AI-Powered Energy Insights")

average_energy = energy_df["Usage_kWh"].mean()
maximum_energy = energy_df["Usage_kWh"].max()
minimum_energy = energy_df["Usage_kWh"].min()

st.write(f"📊 Average Energy Usage: {average_energy:.2f} kWh")

st.write(f"⬆️ Maximum Energy Usage: {maximum_energy:.2f} kWh")

st.write(f"⬇️ Minimum Energy Usage: {minimum_energy:.2f} kWh")

if maximum_energy > average_energy * 1.5:
    st.warning("High energy consumption detected in some readings!")
else:
    st.success("Energy consumption is within the observed range.")
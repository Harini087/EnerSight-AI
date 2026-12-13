
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def show_model_comparison(df):

    st.title("🤖 AI Model Comparison")
    st.caption(
        "Machine Learning Performance Evaluation "
        "for Industrial Energy Prediction"
    )

    st.divider()

    # 1. DATA VALIDATION

    if df is None or df.empty:
        st.warning("No dataset available.")
        return

    data = df.copy()

    required_columns = [
        "date",
        "Usage_kWh",
        "Load_Type",
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor",
        "NSM"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        st.error(f"Missing columns: {missing}")
        return

    # 2. DATA PREPROCESSING

    st.header("1. Data Preprocessing")

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

    numeric_columns = [
        "Usage_kWh",
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor",
        "NSM"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=required_columns
    ).copy()

    if len(data) < 10:
        st.error("Not enough valid records.")
        return

    data = data.sort_values(
        "date"
    ).reset_index(drop=True)

    st.success("Data preprocessing completed.")

    st.metric(
        "Valid Dataset Records",
        len(data)
    )

    st.divider()

    # 3. FEATURE ENGINEERING

    st.header("2. Feature Engineering")

    data["Year"] = data["date"].dt.year
    data["Month"] = data["date"].dt.month
    data["Day"] = data["date"].dt.day
    data["Hour"] = data["date"].dt.hour
    data["DayOfWeek"] = data["date"].dt.dayofweek

    # One-hot encode load type
    load_encoded = pd.get_dummies(
        data["Load_Type"].astype(str),
        prefix="Load",
        dtype=int
    )

    feature_data = pd.concat(
        [data, load_encoded],
        axis=1
    )

    feature_columns = [
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor",
        "NSM",
        "Year",
        "Month",
        "Day",
        "Hour",
        "DayOfWeek"
    ] + list(load_encoded.columns)

    X = feature_data[feature_columns]
    y = data["Usage_kWh"]

    st.write("Selected Prediction Features:")
    st.write(feature_columns)

    st.success("Feature engineering completed.")

    st.divider()

    # 4. TRAIN TEST SPLIT

    st.header("3. Training and Testing Split")

    split_index = int(len(data) * 0.8)

    if split_index <= 0 or split_index >= len(data):
        st.error("Unable to split dataset.")
        return

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    c1, c2 = st.columns(2)

    c1.metric("Training Records", len(X_train))
    c2.metric("Testing Records", len(X_test))

    st.caption(
        "The first 80% of chronological records are used "
        "for training and the remaining 20% for testing."
    )

    st.divider()

    # 5. MODEL TRAINING

    st.header("4. Machine Learning Model Training")

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=10,
            random_state=42
        ),

        "Linear Regression": LinearRegression()
    }

    results = []
    predictions = {}

    progress = st.progress(0)

    for index, (name, model) in enumerate(models.items()):

        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

        predictions[name] = prediction

        mae = mean_absolute_error(
            y_test, prediction
        )

        mse = mean_squared_error(
            y_test, prediction
        )

        rmse = np.sqrt(mse)

        r2 = r2_score(
            y_test, prediction
        )

        results.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2
        })

        progress.progress(
            (index + 1) / len(models)
        )

    st.success("All three ML models trained successfully!")

    st.divider()

    # 6. PERFORMANCE COMPARISON

    st.header("5. Model Performance Comparison")

    results_df = pd.DataFrame(results)

    st.dataframe(
        results_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Lower MAE and RMSE indicate lower prediction errors. "
        "Higher R² generally indicates a better fit."
    )

    st.divider()

    # 7. PERFORMANCE CHARTS

    st.header("6. Model Performance Visualization")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            results_df,
            x="Model",
            y="MAE",
            color="Model",
            title="Mean Absolute Error"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            results_df,
            x="Model",
            y="RMSE",
            color="Model",
            title="Root Mean Squared Error"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    fig = px.bar(
        results_df,
        x="Model",
        y="R2 Score",
        color="Model",
        title="R² Score Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # 8. BEST MODEL

    st.header("7. Best Model Identification")

    best_model_row = results_df.loc[
        results_df["RMSE"].idxmin()
    ]

    best_model_name = best_model_row["Model"]

    st.success(
        f"Best-performing model based on RMSE: {best_model_name}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best Model MAE",
        f"{best_model_row['MAE']:.4f}"
    )

    c2.metric(
        "Best Model RMSE",
        f"{best_model_row['RMSE']:.4f}"
    )

    c3.metric(
        "Best Model R²",
        f"{best_model_row['R2 Score']:.4f}"
    )

    st.divider()

    # 9. ACTUAL VS PREDICTED

    st.header("8. Actual vs Predicted Energy")

    comparison = pd.DataFrame({
        "Actual Energy": y_test.values,
        "Random Forest": predictions["Random Forest"],
        "Decision Tree": predictions["Decision Tree"],
        "Linear Regression": predictions["Linear Regression"]
    })

    chart_data = comparison.head(100).copy()
    chart_data["Record"] = range(1, len(chart_data) + 1)

    fig = px.line(
        chart_data,
        x="Record",
        y=[
            "Actual Energy",
            "Random Forest",
            "Decision Tree",
            "Linear Regression"
        ],
        title="Actual vs Predicted Energy Consumption"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison.head(100).round(3),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # 10. EXPORT REPORT

    st.header("9. Export Model Comparison Report")

    csv = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Model Comparison Report",
        data=csv,
        file_name="EnerSight_Model_Comparison.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.success(
        "AI Model Comparison Completed Successfully!"
    )

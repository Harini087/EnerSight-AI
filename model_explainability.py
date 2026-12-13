
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def show_model_explainability(df):

    st.title("🔍 AI Model Explainability")

    st.write(
        "Understand how machine learning features influence "
        "industrial energy consumption predictions."
    )

    st.divider()

    if df is None or df.empty:
        st.warning("No energy dataset available.")
        return

    data = df.copy()

    required_columns = [
        "date",
        "Usage_kWh",
        "Load_Type",
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "CO2(tCO2)",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor",
        "NSM"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        st.error(f"Missing dataset columns: {missing_columns}")
        return

    data = data.dropna(subset=required_columns).copy()

    if len(data) < 10:
        st.warning("Not enough records to explain the model.")
        return

    st.subheader("1. Dataset Preparation")

    data["date"] = pd.to_datetime(data["date"])

    data["Year"] = data["date"].dt.year
    data["Month"] = data["date"].dt.month
    data["Day"] = data["date"].dt.day
    data["Hour"] = data["date"].dt.hour
    data["DayOfWeek"] = data["date"].dt.dayofweek

    encoder = LabelEncoder()

    data["Load_Type_Encoded"] = encoder.fit_transform(
        data["Load_Type"].astype(str)
    )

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

    X = data[feature_columns]
    y = data["Usage_kWh"]

    st.success("Dataset prepared successfully!")

    st.write("Number of records:", len(data))
    st.write("Number of features:", len(feature_columns))

    st.divider()

    st.subheader("2. Train Explainable ML Model")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    st.success("Random Forest model trained successfully!")

    st.divider()

    st.subheader("3. Model Performance")

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", f"{mae:.3f}")
    col2.metric("MSE", f"{mse:.3f}")
    col3.metric("RMSE", f"{rmse:.3f}")
    col4.metric("R² Score", f"{r2:.3f}")

    st.divider()

    st.subheader("4. Feature Importance Analysis")

    importance_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Feature"),
        use_container_width=True
    )

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("5. Top Energy Consumption Factors")

    top_features = importance_df.head(5)

    for index, row in enumerate(
        top_features.itertuples(index=False),
        start=1
    ):
        st.write(
            f"**{index}. {row.Feature}** — "
            f"Importance: {row.Importance:.4f}"
        )

    st.divider()

    st.subheader("6. AI Explainability Insights")

    most_important = importance_df.iloc[0]

    st.info(
        f"The most influential feature according to this "
        f"Random Forest model is **{most_important['Feature']}**. "
        f"Its relative feature importance is "
        f"{most_important['Importance']:.4f}."
    )

    st.caption(
        "Feature importance indicates how much a feature contributes "
        "to the model's predictive splits. It does not prove causation "
        "or show whether a feature increases or decreases energy usage."
    )

    st.divider()

    st.subheader("7. Actual vs Predicted Energy")

    comparison_df = pd.DataFrame({
        "Actual Energy": y_test.values[:100],
        "Predicted Energy": predictions[:100]
    })

    st.line_chart(
        comparison_df,
        use_container_width=True
    )

    st.dataframe(
        comparison_df,
        use_container_width=True
    )

    st.success("AI Model Explainability Analysis Completed!")

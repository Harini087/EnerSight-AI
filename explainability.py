
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score


def show_explainability(df):

    st.title("🧠 AI Model Explainability")
    st.caption(
        "Understand the factors influencing industrial "
        "energy consumption predictions."
    )

    st.divider()

    # 1. DATA VALIDATION

    if df is None or df.empty:
        st.warning("No energy data available.")
        return

    if "Usage_kWh" not in df.columns:
        st.error("Usage_kWh column is missing.")
        return

    data = df.copy()

    # Sort chronologically when date is available
    if "date" in data.columns:
        data["date"] = pd.to_datetime(
            data["date"], errors="coerce"
        )
        data = data.sort_values("date")

    # 2. DATA PREPROCESSING

    st.header("1. Data Preprocessing")

    numeric_data = data.select_dtypes(
        include=np.number
    ).copy()

    numeric_data = numeric_data.replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove columns that may reveal the target
    excluded_columns = [
        "Usage_kWh",
        "CO2(tCO2)"
    ]

    X = numeric_data.drop(
        columns=[
            col for col in excluded_columns
            if col in numeric_data.columns
        ]
    )

    y = pd.to_numeric(
        numeric_data["Usage_kWh"],
        errors="coerce"
    )

    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    # Remove empty and constant features
    X = X.dropna(axis=1, how="all")
    X = X.fillna(X.median())
    X = X.loc[:, X.nunique() > 1]

    if len(X) < 10 or X.shape[1] < 1:
        st.warning(
            "At least 10 valid records and one varying "
            "numerical feature are required."
        )
        return

    st.success("Data preprocessing completed.")

    c1, c2 = st.columns(2)

    c1.metric("Valid Records", len(X))
    c2.metric("Input Features", X.shape[1])

    st.divider()

    # 3. TRAIN TEST SPLIT

    st.header("2. Training and Testing")

    split_index = int(len(X) * 0.8)

    if split_index <= 0 or split_index >= len(X):
        st.error("Unable to split dataset.")
        return

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    c1, c2 = st.columns(2)

    c1.metric("Training Records", len(X_train))
    c2.metric("Testing Records", len(X_test))

    st.divider()

    # 4. RANDOM FOREST MODEL

    st.header("3. Explainability Model Training")

    model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=1
)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    st.success(
        "Random Forest explainability model trained successfully."
    )

    mae = mean_absolute_error(
        y_test, predictions
    )

    r2 = r2_score(
        y_test, predictions
    )

    c1, c2 = st.columns(2)

    c1.metric("Mean Absolute Error", f"{mae:.4f}")
    c2.metric("R² Score", f"{r2:.4f}")

    st.divider()

    # 5. FEATURE IMPORTANCE

    st.header("4. Feature Importance Analysis")

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    total_importance = importance["Importance"].sum()

    if total_importance > 0:
        importance["Importance (%)"] = (
            importance["Importance"] /
            total_importance * 100
        ).round(2)
    else:
        importance["Importance (%)"] = 0.0

    fig, ax = plt.subplots(figsize=(10, 5))

    plot_data = importance.sort_values(
        "Importance (%)",
        ascending=True
    )

    ax.barh(
        plot_data["Feature"],
        plot_data["Importance (%)"]
    )

    ax.set_xlabel("Importance (%)")
    ax.set_title("Energy Consumption Feature Importance")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        importance[["Feature", "Importance (%)"]],
        use_container_width=True,
        hide_index=True
    )

    # 6. TOP INFLUENCING FACTOR

    st.divider()

    st.header("5. Most Influential Energy Factor")

    top_feature = importance.iloc[0]

    st.success(
        f"Most influential feature: {top_feature['Feature']}"
    )

    st.metric(
        "Feature Importance",
        f"{top_feature['Importance (%)']:.2f}%"
    )

    st.caption(
        "Feature importance shows the model's relative "
        "reliance on each feature. It does not prove causation."
    )

    st.divider()

    # 7. PERMUTATION IMPORTANCE

    st.header("6. Permutation Importance Analysis")

    with st.spinner("Calculating permutation importance..."):
        permutation = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=3,
            random_state=42,
            n_jobs=1,
            scoring="neg_mean_absolute_error"
)
    permutation_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": permutation.importances_mean,
        "Std Deviation": permutation.importances_std
    })

    permutation_df = permutation_df.sort_values(
        "Importance",
        ascending=False
    )

    st.write(
        "Permutation importance measures how much model "
        "performance changes when an individual feature "
        "is randomly shuffled in the test dataset."
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    plot_data = permutation_df.sort_values(
        "Importance"
    )

    ax.barh(
        plot_data["Feature"],
        plot_data["Importance"],
        xerr=plot_data["Std Deviation"]
    )

    ax.set_xlabel("Change in Model Performance")
    ax.set_title("Permutation Feature Importance")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        permutation_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Positive values indicate that shuffling a feature "
        "worsened model performance. Negative values can "
        "indicate that the feature provides little useful "
        "predictive information."
    )

    st.divider()

    # 8. ACTUAL VS PREDICTED

    st.header("7. Actual vs Predicted Energy Consumption")

    comparison = pd.DataFrame({
        "Actual Energy (kWh)": y_test.values,
        "Predicted Energy (kWh)": predictions
    })

    st.line_chart(
        comparison.head(100),
        use_container_width=True
    )

    st.dataframe(
        comparison.head(100).round(3),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # 9. EXPORT REPORT

    st.header("8. Download Explainability Report")

    report = importance.merge(
        permutation_df,
        on="Feature",
        suffixes=("_Model", "_Permutation")
    )

    report_csv = report.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Explainability Report",
        data=report_csv,
        file_name="EnerSight_Explainability_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.success(
        "AI Model Explainability Analysis Completed Successfully!"
    )

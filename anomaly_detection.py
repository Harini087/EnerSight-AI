
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import IsolationForest


# =========================================================
# CACHED ANOMALY DETECTION MODEL
# =========================================================

@st.cache_data(show_spinner=False, max_entries=3)
def detect_anomalies(data, data_version):

    numeric_df = data.select_dtypes(
        include=np.number
    ).copy()

    if "Usage_kWh" not in numeric_df.columns:
        raise ValueError("Energy consumption column is missing.")

    if len(numeric_df) < 10:
        raise ValueError("At least 10 records are required.")

    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numeric_df = numeric_df.fillna(
        numeric_df.median()
    )

    numeric_df = numeric_df.loc[
        :, numeric_df.nunique() > 1
    ]

    if numeric_df.empty or "Usage_kWh" not in numeric_df.columns:
        raise ValueError("Insufficient numerical data.")

    model = IsolationForest(
        contamination=0.05,
        random_state=42,
        n_estimators=100,
        n_jobs=-1
    )

    predictions = model.fit_predict(numeric_df)

    scores = model.decision_function(numeric_df)

    results = data.copy()

    results["Anomaly_Status"] = np.where(
        predictions == -1,
        "Anomaly",
        "Normal"
    )

    results["Anomaly_Score"] = scores

    return results


# =========================================================
# MAIN ANOMALY DETECTION PAGE
# =========================================================

def show_anomaly_detection(df):

    st.title("🚨 AI Anomaly Detection")

    st.caption(
        "Intelligent industrial energy monitoring"
    )

    if df is None or df.empty:
        st.warning("No energy data available.")
        return

    if "Usage_kWh" not in df.columns:
        st.error("Energy consumption column is missing.")
        return

    if len(df) < 10:
        st.warning("At least 10 records are required.")
        return

    # =====================================
    # RUN CACHED DETECTION
    # =====================================

    try:

        data_version = (
            len(df),
            str(df.index.min()),
            str(df.index.max()),
            str(df["Usage_kWh"].sum())
        )

        with st.spinner("Analyzing energy consumption..."):

            results = detect_anomalies(
                df,
                data_version
            )

    except Exception as e:

        st.error(f"Anomaly detection failed: {e}")
        return

    # =====================================
    # SEPARATE RECORDS
    # =====================================

    anomalies = results[
        results["Anomaly_Status"] == "Anomaly"
    ].copy()

    normal_records = results[
        results["Anomaly_Status"] == "Normal"
    ].copy()

    total_records = len(results)
    anomaly_count = len(anomalies)
    normal_count = len(normal_records)

    anomaly_percentage = (
        anomaly_count / total_records
    ) * 100

    # =====================================
    # DETECTION OVERVIEW
    # =====================================

    st.divider()

    st.subheader("📊 Detection Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Normal Readings", f"{normal_count:,}")
    col3.metric("Unusual Readings", f"{anomaly_count:,}")
    col4.metric("Anomaly Rate", f"{anomaly_percentage:.2f}%")

    if anomaly_count > 0:
        st.warning(
            f"{anomaly_count:,} unusual energy readings identified."
        )
    else:
        st.success("No unusual readings detected.")

    st.divider()

    # =====================================
    # NORMAL VS ANOMALY
    # =====================================

    st.subheader("🔍 Normal vs Unusual Energy Records")

    comparison_data = pd.DataFrame({
        "Record Type": [
            "Normal Records",
            "Anomalous Records"
        ],
        "Number of Records": [
            normal_count,
            anomaly_count
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            comparison_data,
            names="Record Type",
            values="Number of Records",
            hole=0.45,
            title="Energy Record Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            comparison_data,
            x="Record Type",
            y="Number of Records",
            color="Record Type",
            title="Normal vs Anomalous Records"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # =====================================
    # ENERGY ANOMALY ANALYSIS
    # =====================================

    st.subheader("📈 Energy Anomaly Analysis")

    chart_data = results.copy()

    if "date" in chart_data.columns:

        chart_data["date"] = pd.to_datetime(
            chart_data["date"],
            errors="coerce"
        )

        chart_data = chart_data.dropna(
            subset=["date"]
        ).sort_values("date")

        x_column = "date"

    else:

        chart_data["Record Number"] = np.arange(
            1, len(chart_data) + 1
        )

        x_column = "Record Number"

    fig = px.scatter(
        chart_data,
        x=x_column,
        y="Usage_kWh",
        color="Anomaly_Status",
        title="Normal vs Unusual Energy Consumption",
        labels={
            "Usage_kWh": "Energy Consumption (kWh)",
            "date": "Date"
        },
        color_discrete_map={
            "Normal": "#16A34A",
            "Anomaly": "#DC2626"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # =====================================
    # ENERGY COMPARISON
    # =====================================

    st.subheader("⚡ Energy Consumption Comparison")

    consumption_data = pd.DataFrame({
        "Record Type": ["Normal", "Anomaly"],
        "Average Energy (kWh)": [
            normal_records["Usage_kWh"].mean(),
            anomalies["Usage_kWh"].mean()
        ]
    })

    st.dataframe(
        consumption_data,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        consumption_data,
        x="Record Type",
        y="Average Energy (kWh)",
        color="Record Type",
        title="Average Energy Consumption Comparison",
        color_discrete_map={
            "Normal": "#16A34A",
            "Anomaly": "#DC2626"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=350
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # =====================================
    # DETECTED ANOMALIES
    # =====================================

    st.subheader("🚨 Detected Anomalies")

    if not anomalies.empty:

        display_columns = [
            col for col in [
                "date",
                "Usage_kWh",
                "Load_Type",
                "CO2(tCO2)",
                "Anomaly_Score"
            ]
            if col in anomalies.columns
        ]

        anomalies = anomalies.sort_values(
            "Anomaly_Score",
            ascending=True
        )

        st.dataframe(
            anomalies[display_columns],
            use_container_width=True,
            hide_index=True,
            height=400
        )

    else:

        st.success("No unusual records found.")

    st.divider()

    # =====================================
    # EXPORT REPORT
    # =====================================

    st.subheader("📁 Export Detection Report")

    csv = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Anomaly Report",
        data=csv,
        file_name="EnerSight_Anomaly_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

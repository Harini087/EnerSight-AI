
import os
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from authentication import show_authentication
from reports import show_reports
from data_analysis import show_analytics
from anomaly_detection import show_anomaly_detection
from energy_recommendations import show_recommendations
from model_comparison import show_model_comparison
from explainability import show_explainability
from energy_database import load_energy_data, save_energy_data
from facilities_database import load_facilities, add_facility


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="EnerSight AI | Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATABASE_PATH = os.path.join(
    os.path.dirname(__file__),
    "database",
    "energy_data.json"
)


# =========================================================
# 2. LIGHT THEME
# =========================================================

st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background-color: #F7F9FC !important;
    color: #202B3C !important;
}

h1, h2, h3, h4, h5, h6 {
    color: #17324D !important;
    font-weight: 700 !important;
}

.stMarkdown p,
.stMarkdown li,
.stCaption {
    color: #334155;
}

[data-testid="stSidebar"] {
    background-color: #EAF0F7 !important;
    border-right: 1px solid #D9E2EF;
}

[data-testid="stSidebar"] * {
    color: #243447 !important;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 7px;
}

[data-testid="stSelectbox"] [data-baseweb="select"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #172B4D !important;
}

[data-testid="stWidgetLabel"] p {
    color: #243447 !important;
    font-weight: 600 !important;
}

.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    background-color: #087E8B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px;
    font-weight: 600;
    padding: 8px 18px;
}

.stButton button *,
.stFormSubmitButton button *,
.stDownloadButton button * {
    color: #FFFFFF !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background-color: #066773 !important;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 20px;
    border: 1px solid #DCE5EF;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 40, 70, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #087E8B !important;
    font-weight: 700;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #FFFFFF !important;
    border-radius: 10px;
}

[data-testid="stForm"],
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5EF;
    border-radius: 10px;
}

[data-testid="stForm"] {
    padding: 20px;
}

[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label {
    color: #243447 !important;
}

[data-testid="stCaptionContainer"] {
    color: #64748B !important;
}

.stApp a {
    color: #087E8B !important;
}

hr {
    border-color: #DCE5EF !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. AUTHENTICATION
# =========================================================

if not show_authentication():
    st.stop()


# =========================================================
# 4. CACHED DATABASE
# =========================================================

@st.cache_data(show_spinner=False)
def load_csv_data():
    return pd.read_csv("data/Steel_industry_data.csv")


@st.cache_data(show_spinner=False)
def load_database_cached(database_version):

    if os.path.exists(DATABASE_PATH):
        records = load_energy_data()

        if records:
            df = pd.DataFrame(records)
        else:
            df = load_csv_data()
            records = df.copy()

            if "date" in records.columns:
                records["date"] = pd.to_datetime(
                    records["date"],
                    errors="coerce"
                ).dt.strftime("%Y-%m-%d %H:%M:%S")

            save_energy_data(
                records.to_dict(orient="records")
            )
    else:
        df = load_csv_data()
        records = df.copy()

        if "date" in records.columns:
            records["date"] = pd.to_datetime(
                records["date"],
                errors="coerce"
            ).dt.strftime("%Y-%m-%d %H:%M:%S")

        save_energy_data(
            records.to_dict(orient="records")
        )

    return prepare_data(df)


@st.cache_data(show_spinner=False)
def prepare_data(df):

    df = df.copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(
            df["date"],
            format="mixed",
            dayfirst=True,
            errors="coerce"
        )

    numeric_columns = [
        "Usage_kWh",
        "CO2(tCO2)",
        "Operating_Hours"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


try:
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)

    if os.path.exists(DATABASE_PATH):
        database_version = os.stat(DATABASE_PATH).st_mtime_ns
    else:
        database_version = 0

    energy_df = load_database_cached(database_version)

except Exception as e:
    st.error(f"Unable to load energy database: {e}")
    st.stop()


if energy_df.empty:
    st.error("No energy records available.")
    st.stop()

if "Usage_kWh" not in energy_df.columns:
    st.error("Usage_kWh column is missing.")
    st.stop()

energy_df = energy_df.dropna(
    subset=["Usage_kWh"]
).copy()

if energy_df.empty:
    st.error("No valid energy consumption records found.")
    st.stop()


# =========================================================
# 5. COMMON CALCULATIONS
# =========================================================

total_energy = energy_df["Usage_kWh"].sum()
average_energy = energy_df["Usage_kWh"].mean()
total_records = len(energy_df)

total_co2 = (
    energy_df["CO2(tCO2)"].sum()
    if "CO2(tCO2)" in energy_df.columns
    else None
)

total_hours = (
    energy_df["Operating_Hours"].sum()
    if "Operating_Hours" in energy_df.columns
    else None
)


# =========================================================
# 6. SIDEBAR
# =========================================================

st.sidebar.title("⚡ EnerSight AI")
st.sidebar.caption("Industrial Energy Intelligence Platform")
st.sidebar.divider()
st.sidebar.subheader("MAIN NAVIGATION")

page = st.sidebar.radio(
    "Select a Module",
    [
        "Dashboard",
        "Facility Management",
        "Add Energy Data",
        "Energy Monitoring",
        "Energy Analysis",
        "AI Prediction",
        "AI Anomaly Detection",
        "Energy Alerts",
        "Energy Recommendations",
        "Reports",
        "Model Comparison",
        "Model Explainability",
        "About"
    ],
    key="main_navigation"
)

st.sidebar.divider()
st.sidebar.subheader("DATABASE STATUS")

st.sidebar.metric(
    "Total Energy Records",
    f"{total_records:,}"
)

st.sidebar.caption("Connected to EnerSight AI Energy Database")
st.sidebar.divider()
st.sidebar.caption("EnerSight AI | Version 1.0")


# =========================================================
# 7. HEADER
# =========================================================

st.title("⚡ EnerSight AI")
st.caption("AI-Powered Energy Intelligence Platform")
st.divider()


# =========================================================
# 8. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("📊 Industrial Energy Dashboard")

    st.write(
        "Monitor energy consumption, emissions, "
        "operating hours and energy patterns."
    )

    st.divider()
    st.subheader("Energy Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Energy", f"{total_energy:,.2f} kWh")
    col2.metric("Average Energy", f"{average_energy:,.2f} kWh")

    col3.metric(
        "CO₂ Emissions",
        f"{total_co2:,.2f} tCO₂" if total_co2 is not None else "N/A"
    )

    col4.metric(
        "Operating Hours",
        f"{total_hours:,.2f} hrs" if total_hours is not None else "N/A"
    )

    st.divider()
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric(
        "Highest Consumption",
        f"{energy_df['Usage_kWh'].max():,.2f} kWh"
    )
    col3.metric(
        "Lowest Consumption",
        f"{energy_df['Usage_kWh'].min():,.2f} kWh"
    )

    st.divider()
    st.subheader("⚡ Energy Consumption Trend")

    if "date" in energy_df.columns:

        trend_data = energy_df.dropna(
            subset=["date"]
        ).sort_values("date")

        if not trend_data.empty:

            daily_energy = (
                trend_data
                .set_index("date")["Usage_kWh"]
                .resample("D")
                .sum()
            )

            st.line_chart(daily_energy, use_container_width=True)

        else:
            st.info("No valid date information available.")

    st.divider()
    st.subheader("🏭 Energy Consumption by Load Type")

    if "Load_Type" in energy_df.columns:

        load_analysis = (
            energy_df.groupby("Load_Type")["Usage_kWh"]
            .sum()
            .sort_values(ascending=False)
        )

        col1, col2 = st.columns(2)

        with col1:
            st.bar_chart(load_analysis, use_container_width=True)

        with col2:
            st.dataframe(
                load_analysis.rename("Energy Consumption (kWh)"),
                use_container_width=True
            )

    st.divider()
    st.subheader("🧠 Energy Intelligence Insights")

    high_usage_count = (
        energy_df["Usage_kWh"] > average_energy * 1.5
    ).sum()

    col1, col2 = st.columns(2)

    with col1:
        if high_usage_count > 0:
            st.warning(
                f"{high_usage_count:,} records show consumption "
                "above 1.5 times the dataset average."
            )
        else:
            st.success("No high-consumption records detected.")

    with col2:
        if "Load_Type" in energy_df.columns:
            dominant_load = (
                energy_df.groupby("Load_Type")["Usage_kWh"]
                .sum()
                .idxmax()
            )
            st.info(f"Highest total consumption category: {dominant_load}")

    st.divider()
    st.subheader("Recent Energy Records")

    st.dataframe(
        energy_df.tail(10),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 9. FACILITY MANAGEMENT
# =========================================================

elif page == "Facility Management":

    st.header("🏢 Facility Management")

    st.write(
        "Register and manage factories and commercial buildings."
    )

    try:
        facilities = load_facilities()
    except Exception as e:
        st.error(f"Unable to load facilities: {e}")
        st.stop()

    st.subheader("Register a New Facility")

    with st.form("facility_registration_form"):

        facility_name = st.text_input(
            "Facility Name",
            placeholder="Example: Coimbatore Manufacturing Unit"
        )

        facility_type = st.selectbox(
            "Facility Type",
            ["Factory", "Commercial Building"]
        )

        facility_location = st.text_input(
            "Facility Location",
            placeholder="Example: Coimbatore, Tamil Nadu"
        )

        submitted = st.form_submit_button(
            "Register Facility",
            use_container_width=True
        )

    if submitted:
        try:
            new_facility = add_facility(
                facility_name,
                facility_type,
                facility_location
            )

            st.success(
                f"{new_facility['name']} registered successfully!"
            )

            st.rerun()

        except ValueError as e:
            st.error(str(e))

        except Exception as e:
            st.error(f"Unable to register facility: {e}")

    st.divider()
    st.subheader("Registered Facilities")

    try:
        facilities = load_facilities()

        if facilities:

            st.metric(
                "Total Registered Facilities",
                len(facilities)
            )

            facility_display = pd.DataFrame([
                {
                    "Facility Name": item.get("name", ""),
                    "Facility Type": item.get("facility_type", ""),
                    "Location": item.get("location", ""),
                    "Registered On": item.get("created_at", "")[:10]
                }
                for item in facilities
            ])

            st.dataframe(
                facility_display,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No facilities registered yet.")

    except Exception as e:
        st.error(f"Unable to display facilities: {e}")


# =========================================================
# 10. ADD ENERGY DATA
# =========================================================

elif page == "Add Energy Data":

    st.header("➕ Add Energy Information")

    st.write(
        "Enter new energy consumption information "
        "into the EnerSight AI database."
    )

    st.divider()

    with st.form("energy_form"):

        st.subheader("Energy Record Details")

        date = st.date_input(
            "Energy Record Date",
            value=pd.Timestamp.today().date(),
            format="DD-MM-YYYY",
            key="energy_record_date"
        )

        load_type = st.selectbox(
            "Load Type",
            ["Light_Load", "Medium_Load", "Maximum_Load"]
        )

        consumption = st.number_input(
            "Energy Consumption (kWh)",
            min_value=0.0,
            value=150.0,
            step=1.0
        )

        hours = st.number_input(
            "Operating Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0,
            step=0.5
        )

        co2 = st.number_input(
            "CO₂ Emissions (tCO₂)",
            min_value=0.0,
            value=0.08,
            step=0.01
        )

        submitted = st.form_submit_button(
            "Save Energy Information",
            use_container_width=True
        )

    if submitted:

        try:
            records = load_energy_data() or []

            new_record = {
                "date": str(date),
                "Load_Type": load_type,
                "Usage_kWh": float(consumption),
                "Operating_Hours": float(hours),
                "CO2(tCO2)": float(co2)
            }

            records.append(new_record)
            save_energy_data(records)

            load_database_cached.clear()

            st.session_state["energy_save_message"] = (
                "Energy information saved successfully!"
            )

            st.rerun()

        except Exception as e:
            st.error(f"Unable to save energy information: {e}")

    if st.session_state.get("energy_save_message"):
        st.success(st.session_state["energy_save_message"])
        st.session_state.pop("energy_save_message", None)


# =========================================================
# 11. ENERGY MONITORING
# =========================================================

elif page == "Energy Monitoring":

    st.header("⚡ Energy Monitoring")

    col1, col2 = st.columns(2)

    col1.metric("Total Consumption", f"{total_energy:,.2f} kWh")
    col2.metric("Total Records", f"{total_records:,}")

    st.divider()
    st.subheader("Energy Consumption Records")

    st.caption(
        f"Showing the latest 1,000 of {total_records:,} records."
    )

    st.dataframe(
        energy_df.tail(1000),
        use_container_width=True,
        hide_index=True,
        height=500
    )

    st.divider()

    csv_data = energy_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Full Energy Database (CSV)",
        data=csv_data,
        file_name="enersight_energy_data.csv",
        mime="text/csv"
    )

    st.divider()
    st.subheader("Energy Monitoring Trend")

    if "date" in energy_df.columns:

        monitoring = energy_df.dropna(
            subset=["date"]
        ).sort_values("date")

        if not monitoring.empty:

            daily_monitoring = (
                monitoring
                .set_index("date")["Usage_kWh"]
                .resample("D")
                .sum()
            )

            st.line_chart(
                daily_monitoring,
                use_container_width=True
            )


# =========================================================
# 12. ENERGY ANALYSIS
# =========================================================

elif page == "Energy Analysis":
    show_analytics(energy_df)


# =========================================================
# 13. AI ENERGY PREDICTION
# =========================================================

elif page == "AI Prediction":

    st.header("🤖 AI Energy Consumption Prediction")

    st.write(
        "Predict energy consumption using "
        "a Random Forest Machine Learning model."
    )

    df = energy_df.copy()

    if "date" in df.columns:

        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        df["Year"] = df["date"].dt.year
        df["Month"] = df["date"].dt.month
        df["Day"] = df["date"].dt.day
        df["Hour"] = df["date"].dt.hour
        df["DayOfWeek"] = df["date"].dt.dayofweek

    if "Load_Type" in df.columns:

        df["Load_Type_Encoded"] = df["Load_Type"].map({
            "Light_Load": 0,
            "Medium_Load": 1,
            "Maximum_Load": 2
        })

    excluded_columns = ["Usage_kWh", "CO2(tCO2)", "date"]

    feature_columns = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in excluded_columns
    ]

    if len(df) < 10 or not feature_columns:

        st.warning("Not enough valid data for model training.")

    else:

        model_data = df[feature_columns + ["Usage_kWh"]].copy()

        model_data = model_data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        model_data = model_data.dropna(
            subset=["Usage_kWh"]
        )

        X = model_data[feature_columns].copy()
        y = model_data["Usage_kWh"].copy()

        X = X.dropna(axis=1, how="all")
        X = X.fillna(X.median())
        X = X.loc[:, X.nunique() > 1]

        if len(X) < 10 or X.shape[1] == 0:

            st.warning("Not enough valid prediction features.")

        else:

            split = int(len(X) * 0.8)

            X_train = X.iloc[:split]
            X_test = X.iloc[split:]

            y_train = y.iloc[:split]
            y_test = y.iloc[split:]

            if len(X_test) == 0:

                st.warning("Not enough testing records.")

            else:

                model_key = (
                    database_version,
                    tuple(X.columns),
                    len(X_train)
                )

                if (
                    "prediction_model" not in st.session_state
                    or st.session_state.get("prediction_model_key") != model_key
                ):

                    with st.spinner("Training AI prediction model..."):

                        model = RandomForestRegressor(
                            n_estimators=100,
                            random_state=42,
                            n_jobs=-1
                        )

                        model.fit(X_train, y_train)

                        st.session_state["prediction_model"] = model
                        st.session_state["prediction_model_key"] = model_key

                model = st.session_state["prediction_model"]

                predictions = model.predict(X_test)

                mae = mean_absolute_error(y_test, predictions)

                rmse = np.sqrt(
                    mean_squared_error(y_test, predictions)
                )

                r2 = (
                    r2_score(y_test, predictions)
                    if len(y_test) >= 2
                    else float("nan")
                )

                st.subheader("Model Performance")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "R² Score",
                    f"{r2:.3f}" if np.isfinite(r2) else "N/A"
                )

                c2.metric("MAE", f"{mae:.2f} kWh")
                c3.metric("RMSE", f"{rmse:.2f} kWh")
                c4.metric("Training Records", f"{len(X_train):,}")

                st.divider()
                st.subheader("Actual vs Predicted Energy")

                comparison = pd.DataFrame({
                    "Actual Energy": y_test.values,
                    "Predicted Energy": predictions
                })

                st.line_chart(comparison, use_container_width=True)

                st.dataframe(
                    comparison.round(3),
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()
                st.subheader("⚡ Predict Energy Consumption")

                st.write(
                    "Enter operating conditions to generate "
                    "an energy consumption estimate."
                )

                input_data = {}

                for column in X.columns:

                    median_value = float(X[column].median())

                    input_data[column] = st.number_input(
                        column,
                        value=median_value,
                        key=f"prediction_{column}"
                    )

                if st.button(
                    "Predict Energy Consumption",
                    type="primary"
                ):

                    input_df = pd.DataFrame(
                        [input_data],
                        columns=X.columns
                    )

                    result = model.predict(input_df)[0]

                    st.success(
                        f"Predicted Energy Consumption: {result:,.2f} kWh"
                    )

                st.caption(
                    "Prediction quality depends on data quality and "
                    "model validation. CO₂ emissions are excluded "
                    "from model inputs."
                )


# =========================================================
# 14. AI ANOMALY DETECTION
# =========================================================

elif page == "AI Anomaly Detection":
    show_anomaly_detection(energy_df)


# =========================================================
# 15. ENERGY ALERTS
# =========================================================

elif page == "Energy Alerts":

    st.header("🚨 Energy Alerts")

    threshold = average_energy * 1.5

    high_usage = energy_df[
        energy_df["Usage_kWh"] > threshold
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Consumption", f"{average_energy:,.2f} kWh")
    col2.metric("Alert Threshold", f"{threshold:,.2f} kWh")
    col3.metric("High Usage Records", f"{len(high_usage):,}")

    st.divider()

    if high_usage.empty:
        st.success("No high energy consumption records detected.")
    else:
        st.warning("High energy consumption records detected.")

        st.dataframe(
            high_usage,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "These are threshold-based alerts, not live equipment alarms."
    )


# =========================================================
# 16. ENERGY RECOMMENDATIONS
# =========================================================

elif page == "Energy Recommendations":
    show_recommendations(energy_df)


# =========================================================
# 17. REPORTS
# =========================================================

elif page == "Reports":
    show_reports(energy_df)


# =========================================================
# 18. MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":
    show_model_comparison(energy_df)


# =========================================================
# 19. MODEL EXPLAINABILITY
# =========================================================

elif page == "Model Explainability":
    show_explainability(energy_df)


# =========================================================
# 20. ABOUT
# =========================================================

elif page == "About":

    st.header("About EnerSight AI")

    st.write("""
    EnerSight AI is an AI-powered energy intelligence platform
    designed to help factories and commercial buildings monitor
    energy consumption, understand usage patterns, estimate energy
    requirements and identify unusual consumption behaviour.
    """)

    st.divider()
    st.subheader("Platform Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Energy Management**

        - Facility Management
        - Energy Information Management
        - Energy Monitoring
        - Energy Consumption Analysis
        - CO₂ Emission Tracking
        - Energy Reports
        """)

    with col2:
        st.markdown("""
        **Artificial Intelligence**

        - Energy Consumption Prediction
        - Machine Learning Model Comparison
        - AI Anomaly Detection
        - Energy Recommendations
        - Model Explainability
        """)

    st.divider()
    st.subheader("Technology Stack")

    st.write(
        "Python | Streamlit | Pandas | NumPy | "
        "Scikit-learn | Matplotlib"
    )

    st.caption(
        "EnerSight AI | Energy Intelligence Platform"
    )


# =========================================================
# 21. FOOTER
# =========================================================

st.divider()

st.caption(
    "© EnerSight AI | AI-Powered Energy Intelligence"
)

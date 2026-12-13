
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


def show_recommendations(df):

    st.title("💡 EnerSight AI - Smart Energy Recommendations")
    st.caption("Industrial Energy Optimization and Sustainability Analysis")

    st.divider()

    # 1. DATA VALIDATION

    if df is None or df.empty:
        st.warning("No energy data available.")
        return

    if "Usage_kWh" not in df.columns:
        st.error("Usage_kWh column is missing.")
        return

    data = df.copy()

    data["Usage_kWh"] = pd.to_numeric(
        data["Usage_kWh"], errors="coerce"
    )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["Usage_kWh"])

    if data.empty:
        st.warning("No valid energy records found.")
        return

    # 2. ENERGY PERFORMANCE

    st.header("📊 Energy Performance Overview")

    total_energy = data["Usage_kWh"].sum()
    average_energy = data["Usage_kWh"].mean()
    maximum_energy = data["Usage_kWh"].max()
    minimum_energy = data["Usage_kWh"].min()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Energy", f"{total_energy:,.2f} kWh")
    c2.metric("Average Usage", f"{average_energy:,.2f} kWh")
    c3.metric("Maximum Usage", f"{maximum_energy:,.2f} kWh")
    c4.metric("Minimum Usage", f"{minimum_energy:,.2f} kWh")

    st.divider()

    # 3. LOAD TYPE ANALYSIS

    st.header("🏭 Load Type Consumption Analysis")

    if "Load_Type" in data.columns:

        load_summary = (
            data.groupby("Load_Type")["Usage_kWh"]
            .sum()
            .sort_values(ascending=False)
        )

        load_df = load_summary.reset_index()

        fig = px.bar(
            load_df,
            x="Load_Type",
            y="Usage_kWh",
            color="Usage_kWh",
            title="Energy Consumption by Load Type",
            labels={
                "Load_Type": "Load Category",
                "Usage_kWh": "Energy (kWh)"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

        highest_load = load_summary.idxmax()

        st.info(
            f"Highest energy-consuming category: {highest_load}"
        )

        st.dataframe(
            load_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Load type information unavailable.")

    st.divider()

    # 4. PEAK ENERGY USAGE

    st.header("⏰ Peak Energy Usage Analysis")

    if "date" in data.columns:

        data["date"] = pd.to_datetime(
            data["date"], errors="coerce"
        )

        time_data = data.dropna(subset=["date"]).copy()

        if not time_data.empty:

            time_data["Hour"] = time_data["date"].dt.hour

            hourly_usage = (
                time_data.groupby("Hour")["Usage_kWh"]
                .mean()
                .reset_index()
            )

            peak_hour = hourly_usage.loc[
                hourly_usage["Usage_kWh"].idxmax(),
                "Hour"
            ]

            fig = px.line(
                hourly_usage,
                x="Hour",
                y="Usage_kWh",
                markers=True,
                title="Average Energy Consumption by Hour"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.warning(
                f"Peak average consumption occurs at {int(peak_hour)}:00 hours."
            )

        else:
            st.info("Valid date information unavailable.")

    else:
        st.info("Date column unavailable.")

    st.divider()

    # 5. HIGH ENERGY DETECTION

    st.header("🚨 High Energy Consumption Detection")

    threshold = data["Usage_kWh"].quantile(0.95)

    high_usage = data[
        data["Usage_kWh"] > threshold
    ].copy()

    c1, c2 = st.columns(2)

    c1.metric("High Usage Records", len(high_usage))
    c2.metric("High Usage Threshold", f"{threshold:.2f} kWh")

    if not high_usage.empty:

        st.warning(
            "Some records show high energy consumption. "
            "Review their operating conditions."
        )

        st.dataframe(
            high_usage.sort_values(
                "Usage_kWh", ascending=False
            ).head(20),
            use_container_width=True
        )

    else:
        st.success("No high consumption records detected.")

    st.caption(
        "High consumption is identified using the 95th percentile. "
        "It does not automatically indicate an equipment fault."
    )

    st.divider()

    # 6. ENERGY SAVING SIMULATION

    st.header("⚡ Interactive Energy Saving Simulation")

    reduction = st.slider(
        "Assumed Energy Reduction (%)",
        min_value=1,
        max_value=30,
        value=10
    )

    estimated_savings = total_energy * reduction / 100
    remaining_energy = total_energy - estimated_savings

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Potential Savings",
        f"{estimated_savings:,.2f} kWh"
    )

    c2.metric(
        "Estimated Remaining Energy",
        f"{remaining_energy:,.2f} kWh"
    )

    c3.metric("Reduction", f"{reduction}%")

    comparison = pd.DataFrame({
        "Category": [
            "Current Consumption",
            "Estimated Consumption"
        ],
        "Energy": [
            total_energy,
            remaining_energy
        ]
    })

    fig = px.bar(
        comparison,
        x="Category",
        y="Energy",
        color="Category",
        title="Current vs Estimated Energy Consumption",
        text_auto=".2f"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "This is a hypothetical simulation, not a guaranteed saving."
    )

    st.divider()

    # 7. ELECTRICITY COST ESTIMATION

    st.header("💰 Electricity Cost Savings")

    tariff = st.number_input(
        "Electricity Tariff (₹ per kWh)",
        min_value=0.0,
        value=8.0,
        step=0.5
    )

    current_cost = total_energy * tariff
    estimated_cost_saving = estimated_savings * tariff
    future_cost = remaining_energy * tariff

    c1, c2, c3 = st.columns(3)

    c1.metric("Current Estimated Cost", f"₹{current_cost:,.2f}")
    c2.metric("Potential Cost Savings", f"₹{estimated_cost_saving:,.2f}")
    c3.metric("Estimated Future Cost", f"₹{future_cost:,.2f}")

    st.divider()

    # 8. CARBON EMISSION ANALYSIS

    st.header("🌱 Carbon Emission Analysis")

    total_co2 = None
    estimated_co2_savings = None

    if "CO2(tCO2)" in data.columns:

        data["CO2(tCO2)"] = pd.to_numeric(
            data["CO2(tCO2)"], errors="coerce"
        )

        total_co2 = data["CO2(tCO2)"].sum()

        estimated_co2_savings = (
            total_co2 * reduction / 100
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Recorded CO₂ Emissions",
            f"{total_co2:,.2f} tCO₂"
        )

        c2.metric(
            "Potential CO₂ Reduction",
            f"{estimated_co2_savings:,.2f} tCO₂"
        )

    else:
        st.info("CO₂ information unavailable.")

    st.caption(
        "CO₂ reduction assumes emissions decrease proportionally "
        "with energy consumption."
    )

    st.divider()

    # 9. SMART RECOMMENDATIONS

    st.header("🧠 Smart Energy-Saving Recommendations")

    recommendations = []

    if len(high_usage) > 0:
        recommendations.append(
            "Investigate high energy consumption records "
            "and review equipment operating conditions."
        )

    if average_energy > 0 and maximum_energy > average_energy * 2:
        recommendations.append(
            "Review unusually high energy readings "
            "to identify possible inefficiencies."
        )

    if "Load_Type" in data.columns:
        recommendations.append(
            f"Review energy usage of {data.groupby('Load_Type')['Usage_kWh'].sum().idxmax()}, "
            "the highest-consuming load category."
        )

    recommendations.extend([
        "Perform regular industrial equipment maintenance.",
        "Switch off unnecessary equipment during idle periods.",
        "Monitor energy consumption regularly.",
        "Evaluate energy-efficient equipment where appropriate.",
        "Review peak operating hours to improve scheduling."
    ])

    for i, recommendation in enumerate(recommendations, 1):
        st.markdown(f"**{i}.** {recommendation}")

    st.divider()

    # 10. EXPORT RECOMMENDATION REPORT

    st.header("📥 Export Energy Recommendation Report")

    report = pd.DataFrame({
        "Metric": [
            "Total Energy Consumption (kWh)",
            "Average Energy Consumption (kWh)",
            "Maximum Energy Consumption (kWh)",
            "Minimum Energy Consumption (kWh)",
            "High Usage Records",
            "High Usage Threshold (kWh)",
            "Assumed Reduction (%)",
            "Potential Energy Savings (kWh)",
            "Estimated Remaining Energy (kWh)",
            "Electricity Tariff (₹/kWh)",
            "Current Estimated Cost (₹)",
            "Potential Cost Savings (₹)",
            "Estimated Future Cost (₹)"
        ],
        "Value": [
            total_energy,
            average_energy,
            maximum_energy,
            minimum_energy,
            len(high_usage),
            threshold,
            reduction,
            estimated_savings,
            remaining_energy,
            tariff,
            current_cost,
            estimated_cost_saving,
            future_cost
        ]
    })

    if total_co2 is not None:
        report.loc[len(report)] = [
            "Recorded CO2 Emissions (tCO2)",
            total_co2
        ]

        report.loc[len(report)] = [
            "Potential CO2 Reduction (tCO2)",
            estimated_co2_savings
        ]

    report_csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Energy Recommendation Report",
        data=report_csv,
        file_name="EnerSight_Energy_Recommendations.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.success(
        "Energy Recommendation Analysis Completed Successfully!"
    )

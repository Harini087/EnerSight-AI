
import streamlit as st
import pandas as pd


def show_analytics(energy_df):

    st.title("📊 Energy Analytics")
    st.write("Analyze industrial energy consumption patterns.")
    st.divider()

    # 1. Energy Overview
    st.subheader("⚡ Energy Consumption Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Energy",
        f"{energy_df['Usage_kWh'].sum():,.2f} kWh"
    )

    col2.metric(
        "Average Energy",
        f"{energy_df['Usage_kWh'].mean():,.2f} kWh"
    )

    col3.metric(
        "Maximum Energy",
        f"{energy_df['Usage_kWh'].max():,.2f} kWh"
    )

    st.divider()

    # 2. Monthly Energy Consumption
    st.subheader("📅 Monthly Energy Consumption")

    monthly_energy = (
        energy_df.set_index("date")["Usage_kWh"]
        .resample("ME")
        .sum()
    )

    st.line_chart(monthly_energy)

    st.divider()

    # 3. Daily Energy Consumption
    st.subheader("📆 Daily Energy Consumption")

    daily_energy = (
        energy_df.set_index("date")["Usage_kWh"]
        .resample("D")
        .sum()
    )

    st.line_chart(daily_energy)

    st.divider()

    # 4. Average Energy by Load Type
    st.subheader("🏭 Average Energy Consumption by Load Type")

    average_load = (
        energy_df.groupby("Load_Type")["Usage_kWh"]
        .mean()
    )

    st.bar_chart(average_load)

    st.divider()

    # 5. Total Energy by Load Type
    st.subheader("⚙️ Total Energy by Load Type")

    total_load = (
        energy_df.groupby("Load_Type")["Usage_kWh"]
        .sum()
    )

    st.bar_chart(total_load)

    st.divider()

    # 6. Weekday vs Weekend
    st.subheader("📊 Weekday vs Weekend Analysis")

    if "WeekStatus" in energy_df.columns:

        weekly_energy = (
            energy_df.groupby("WeekStatus")["Usage_kWh"]
            .mean()
        )

        st.bar_chart(weekly_energy)

    else:
        st.info("WeekStatus column is not available.")

    st.divider()

    # 7. Energy Consumption Statistics
    st.subheader("📈 Energy Consumption Statistics")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Minimum Consumption",
            f"{energy_df['Usage_kWh'].min():,.2f} kWh"
        )

        st.metric(
            "Standard Deviation",
            f"{energy_df['Usage_kWh'].std():,.2f} kWh"
        )

    with col2:

        st.metric(
            "Maximum Consumption",
            f"{energy_df['Usage_kWh'].max():,.2f} kWh"
        )

        st.metric(
            "Median Consumption",
            f"{energy_df['Usage_kWh'].median():,.2f} kWh"
        )

    st.divider()

    # 8. Energy Insights
    st.subheader("🔍 Energy Insights")

    average_energy = energy_df["Usage_kWh"].mean()
    maximum_energy = energy_df["Usage_kWh"].max()

    st.write(
        f"Average Energy Consumption: {average_energy:.2f} kWh"
    )

    st.write(
        f"Maximum Energy Consumption: {maximum_energy:.2f} kWh"
    )

    if maximum_energy > average_energy * 1.5:

        st.warning(
            "Higher energy consumption readings were observed."
        )

    else:

        st.success(
            "Maximum consumption is within 1.5 times the average."
        )

    st.caption("EnerSight AI | Energy Analytics")

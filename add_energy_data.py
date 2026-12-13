
import streamlit as st
import pandas as pd

from energy_database import load_energy_data, save_energy_data


def show_add_energy_data():

    st.title("➕ Add Energy Data")
    st.caption("Enter and store industrial energy information.")

    st.divider()

    with st.form("energy_entry_form"):

        st.subheader("⚡ Energy Information")

        record_date = st.date_input(
            "Date",
            value=pd.Timestamp.today().date()
        )

        load_type = st.selectbox(
            "Load Type",
            ["Light_Load", "Medium_Load", "Maximum_Load"]
        )

        energy_usage = st.number_input(
            "Energy Consumption (kWh)",
            min_value=0.01,
            value=100.0
        )

        operating_hours = st.number_input(
            "Operating Hours",
            min_value=0.5,
            max_value=24.0,
            value=8.0,
            step=0.5
        )

        co2 = st.number_input(
            "CO2 Emissions (tCO2)",
            min_value=0.0,
            value=0.05
        )

        submitted = st.form_submit_button(
            "💾 Save Energy Information",
            use_container_width=True
        )

        if submitted:

            try:

                records = load_energy_data()

                new_record = {
                    "date": pd.Timestamp(
                        record_date
                    ).strftime("%Y-%m-%d"),

                    "Load_Type": load_type,

                    "Usage_kWh": energy_usage,

                    "Operating_Hours": operating_hours,

                    "CO2(tCO2)": co2,

                    "Lagging_Current_Reactive.Power_kVarh": 0.0,

                    "Leading_Current_Reactive_Power_kVarh": 0.0,

                    "Lagging_Current_Power_Factor": 0.0,

                    "Leading_Current_Power_Factor": 0.0,

                    "NSM": int(operating_hours * 3600),

                    "WeekStatus": "Weekday",

                    "Day_of_week": pd.Timestamp(
                        record_date
                    ).day_name()
                }

                records.append(new_record)

                save_energy_data(records)

                st.success(
                    "Energy information saved successfully!"
                )

                st.metric(
                    "Total Stored Records",
                    len(records)
                )

            except Exception as e:

                st.error(
                    f"Unable to save energy information: {e}"
                )

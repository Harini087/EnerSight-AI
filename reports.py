
import streamlit as st
import pandas as pd
from io import BytesIO
from datetime import datetime
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


def create_pdf_report(df):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#153653"),
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#153653"),
        spaceBefore=12,
        spaceAfter=8
    )

    normal_style = styles["BodyText"]

    story = []

    # REPORT TITLE

    story.append(
        Paragraph("EnerSight AI", title_style)
    )

    story.append(
        Paragraph(
            "Industrial Energy Intelligence Report",
            ParagraphStyle(
                "Subtitle",
                parent=normal_style,
                alignment=TA_CENTER
            )
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            normal_style
        )
    )

    story.append(Spacer(1, 15))

    # SUMMARY

    story.append(
        Paragraph("1. Energy Consumption Summary", heading_style)
    )

    summary = [
        ["Metric", "Value"],
        ["Total Records", str(len(df))]
    ]

    if "Usage_kWh" in df.columns:

        usage = pd.to_numeric(
            df["Usage_kWh"], errors="coerce"
        ).dropna()

        if not usage.empty:

            summary.extend([
                ["Total Energy", f"{usage.sum():,.2f} kWh"],
                ["Average Energy", f"{usage.mean():,.2f} kWh"],
                ["Maximum Energy", f"{usage.max():,.2f} kWh"],
                ["Minimum Energy", f"{usage.min():,.2f} kWh"]
            ])

    if "CO2(tCO2)" in df.columns:

        co2 = pd.to_numeric(
            df["CO2(tCO2)"], errors="coerce"
        ).dropna()

        if not co2.empty:
            summary.append([
                "Total CO2 Emissions",
                f"{co2.sum():,.2f} tCO2"
            ])

    summary_table = Table(
        summary,
        colWidths=[75 * mm, 85 * mm]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#153653")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1),
         colors.HexColor("#E8F2FF")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("FONTSIZE", (0, 0), (-1, -1), 9)
    ]))

    story.append(summary_table)

    # DATE RANGE

    if "date" in df.columns:

        dates = pd.to_datetime(
            df["date"], errors="coerce"
        ).dropna()

        if not dates.empty:

            story.append(Spacer(1, 12))

            story.append(
                Paragraph(
                    "Report Period",
                    heading_style
                )
            )

            story.append(
                Paragraph(
                    f"From: {dates.min().strftime('%d-%m-%Y')} "
                    f"To: {dates.max().strftime('%d-%m-%Y')}",
                    normal_style
                )
            )

    # LOAD TYPE ANALYSIS

    if "Load_Type" in df.columns and "Usage_kWh" in df.columns:

        story.append(
            Paragraph(
                "2. Energy Consumption by Load Type",
                heading_style
            )
        )

        load_data = df.copy()

        load_data["Usage_kWh"] = pd.to_numeric(
            load_data["Usage_kWh"], errors="coerce"
        )

        load_summary = (
            load_data.groupby("Load_Type")["Usage_kWh"]
            .sum()
            .sort_values(ascending=False)
        )

        load_table_data = [
            ["Load Type", "Energy Consumption (kWh)"]
        ]

        for load, energy in load_summary.items():

            load_table_data.append([
                str(load),
                f"{energy:,.2f}"
            ])

        load_table = Table(
            load_table_data,
            colWidths=[75 * mm, 85 * mm]
        )

        load_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#153653")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("FONTSIZE", (0, 0), (-1, -1), 9)
        ]))

        story.append(load_table)

    # DATA PREVIEW

    story.append(
        Paragraph(
            "3. Industrial Energy Data Preview",
            heading_style
        )
    )

    preview = df.head(30).copy()

    preview_columns = list(preview.columns[:6])

    preview = preview[preview_columns]

    table_data = [
        [
            Paragraph(
                escape(str(column)),
                ParagraphStyle(
                    "HeaderCell",
                    parent=normal_style,
                    textColor=colors.white,
                    fontSize=7
                )
            )
            for column in preview_columns
        ]
    ]

    for _, row in preview.iterrows():

        table_data.append([
            Paragraph(
                escape(str(value))[:80],
                ParagraphStyle(
                    "DataCell",
                    parent=normal_style,
                    fontSize=7
                )
            )
            for value in row
        ])

    preview_table = Table(
        table_data,
        repeatRows=1,
        hAlign="LEFT"
    )

    preview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#153653")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#E8F2FF")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
    ]))

    story.append(preview_table)

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "EnerSight AI | Industrial Energy Intelligence",
            ParagraphStyle(
                "Footer",
                parent=normal_style,
                alignment=TA_CENTER,
                textColor=colors.grey
            )
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


def show_reports(df):

    st.title("📄 EnerSight AI - Energy Reports")

    st.write(
        "Generate, analyze and download industrial energy reports."
    )

    st.divider()

    if df is None or df.empty:

        st.warning("No energy data available.")
        return

    data = df.copy()

    st.header("📊 Energy Performance Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        len(data)
    )

    if "Usage_kWh" in data.columns:

        usage = pd.to_numeric(
            data["Usage_kWh"], errors="coerce"
        ).dropna()

        if not usage.empty:

            col2.metric(
                "Total Energy",
                f"{usage.sum():,.2f} kWh"
            )

            col3.metric(
                "Average Usage",
                f"{usage.mean():,.2f} kWh"
            )

            col4.metric(
                "Maximum Usage",
                f"{usage.max():,.2f} kWh"
            )

            st.divider()

            st.subheader("📈 Energy Consumption Overview")

            st.line_chart(usage.reset_index(drop=True))

            st.subheader("🏭 Load Type Summary")

            if "Load_Type" in data.columns:

                load_summary = (
                    data.assign(Usage_kWh=usage.reindex(data.index))
                    .groupby("Load_Type")["Usage_kWh"]
                    .sum()
                    .sort_values(ascending=False)
                )

                st.bar_chart(load_summary)

    if "CO2(tCO2)" in data.columns:

        co2 = pd.to_numeric(
            data["CO2(tCO2)"], errors="coerce"
        ).dropna()

        if not co2.empty:

            st.divider()

            st.subheader("🌱 Carbon Emission Summary")

            st.metric(
                "Total CO2 Emissions",
                f"{co2.sum():,.2f} tCO2"
            )

    st.divider()

    st.header("📥 Download Energy Reports")

    # CSV REPORT

    csv_data = data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download CSV Report",
        data=csv_data,
        file_name="enersight_energy_report.csv",
        mime="text/csv",
        use_container_width=True
    )

    # PDF REPORT

    try:

        pdf_data = create_pdf_report(data)

        st.download_button(
            label="📄 Download Professional PDF Report",
            data=pdf_data,
            file_name="enersight_energy_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.success("Your PDF report is ready!")

    except Exception as e:

        st.error(f"PDF generation error: {e}")

    st.divider()

    st.header("📋 Dataset Preview")

    st.dataframe(
        data.head(20),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "EnerSight AI | Industrial Energy Intelligence Platform"
    )

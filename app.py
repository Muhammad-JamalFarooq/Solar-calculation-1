import pandas as pd
import streamlit as st

from pipeline import (
    DEFAULT_RATES,
    MONTH_NAMES,
    PANEL_SPECS,
    build_quote,
    calculate_roof_capacity,
    predict_generation,
    rates_to_excel_bytes,
)

st.set_page_config(page_title="Solar Sizing & Quote Pipeline", layout="wide")
st.title("Solar Sizing, 2025 Simulation & Quotation")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. System & Site",
    "2. Roof Capacity",
    "3. Shading",
    "4. 2025 Generation",
    "5. Quote & Rates",
])

with tab1:
    c1, c2, c3 = st.columns(3)
    system_type = c1.selectbox("System Type", ["Hybrid", "Grid-Tied", "Isolated"])
    panel_type = c2.selectbox("Panel Type", list(PANEL_SPECS.keys()))
    monthly_bill_kwh = c3.number_input("Monthly Usage (kWh)", min_value=50.0, value=600.0, step=50.0)

    c4, c5, c6 = st.columns(3)
    latitude = c4.number_input("Latitude", value=33.6007, format="%.4f")
    longitude = c5.number_input("Longitude", value=73.0679, format="%.4f")
    tariff_import = c6.number_input("Import Tariff (PKR/kWh)", min_value=1.0, value=58.0, step=1.0)
    tariff_export = st.number_input("Export Rate (PKR/kWh)", min_value=0.0, value=20.0, step=1.0)

with tab2:
    c1, c2, c3, c4 = st.columns(4)
    panel_wattage = c1.number_input("Panel Wattage (W)", min_value=100, value=585, step=5)
    panel_area = c2.number_input("Panel Area (m²)", min_value=0.5, value=2.58, step=0.05)
    usable_factor = c3.slider("Usable Area Factor", min_value=0.3, max_value=1.0, value=0.80, step=0.05)
    coord_order = c4.selectbox("Geo Coordinate Order", ["lat_lon", "lng_lat"])

    raw_coords = st.text_area(
        "Polygon Coordinates (one pair per line: lat,lon or x_m,y_m)",
        value="0,0\n12,0\n12,9\n0,9",
        height=110,
    )
    polygon_coordinates = [
        (float(parts[0]), float(parts[1]))
        for line in raw_coords.splitlines()
        if len(parts := [x.strip() for x in line.split(",")]) == 2
    ]

    roof_res = calculate_roof_capacity(
        polygon_coordinates,
        panel_wattage,
        panel_area,
        usable_factor,
        coord_order=coord_order,
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Roof Area (m²)", f"{roof_res['roof_area_sqm']:,.2f}")
    r2.metric("Usable Area (m²)", f"{roof_res['usable_area_sqm']:,.2f}")
    r3.metric("Max Panels", f"{roof_res['maximum_panels']}")
    r4.metric("Max Capacity (kW)", f"{roof_res['maximum_capacity_kw']:,.2f}")

with tab3:
    shading_factor = st.slider(
        "Shading Multiplier (1.0 = no shading)",
        min_value=0.5,
        max_value=1.0,
        value=1.0,
        step=0.02,
    )

with tab4:
    raw_kw = float(roof_res["maximum_capacity_kw"])
    if raw_kw > 1000.0:
        st.warning(
            f"Calculated {raw_kw:,.0f} kW — check polygon coordinate order (lat,lon vs lng,lat) or units."
        )
        default_kw = 50.0
    elif raw_kw > 0.0:
        default_kw = raw_kw
    else:
        default_kw = 5.0

    capacity_kw = st.number_input("Design Capacity (kW)", min_value=0.5, value=default_kw, step=0.5)

    gen_res = predict_generation(
        latitude=latitude,
        longitude=longitude,
        capacity_kw=capacity_kw,
        panel_type=panel_type,
        system_type=system_type,
        shading_factor=shading_factor,
        monthly_bill_kwh=monthly_bill_kwh,
        tariff_import_pkr=tariff_import,
        tariff_export_pkr=tariff_export,
    )

    g1, g2 = st.columns(2)
    g1.metric("Annual Generation (kWh)", f"{gen_res['annual_generation_kwh']:,.1f}")
    g2.metric("Annual Savings (PKR)", f"{gen_res['annual_savings']:,.0f}")

    monthly_df = (
        pd.DataFrame({
            "Month": pd.Categorical(
                list(gen_res["monthly_generation"].keys()),
                categories=MONTH_NAMES,
                ordered=True,
            ),
            "kWh": list(gen_res["monthly_generation"].values()),
        })
        .sort_values("Month")
        .set_index("Month")
    )
    st.bar_chart(monthly_df)

with tab5:
    uploaded = st.file_uploader("Upload Custom Rate Sheet (.xlsx)", type=["xlsx"])
    if uploaded is not None:
        base_rates_df = pd.read_excel(uploaded)
    else:
        base_rates_df = pd.DataFrame(DEFAULT_RATES)

    rates_df = st.data_editor(
        base_rates_df,
        num_rows="dynamic",
        use_container_width=True,
        key="rates_editor",
    )
    battery_kwh = st.number_input("Battery Bank Size (kWh, Hybrid/Isolated)", min_value=0.0, value=5.12, step=5.12)

    quote_res = build_quote(
        capacity_kw=capacity_kw,
        system_type=system_type,
        annual_savings=gen_res["annual_savings"],
        rates_df=rates_df,
        battery_kwh=battery_kwh,
    )

    q1, q2 = st.columns(2)
    q1.metric("Turnkey Cost (PKR)", f"{quote_res['total_cost_pkr']:,.0f}")
    q2.metric("Simple Payback (Years)", f"{quote_res['payback_years']}")

    st.dataframe(quote_res["quote_df"], use_container_width=True)

    dl_bytes, dl_name, dl_mime = rates_to_excel_bytes(rates_df)
    st.download_button(
        "Download Market Rates",
        data=dl_bytes,
        file_name=dl_name,
        mime=dl_mime,
    )

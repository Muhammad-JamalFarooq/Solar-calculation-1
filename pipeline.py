from __future__ import annotations

import io
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

PANEL_SPECS: dict[str, dict[str, float]] = {
    "N-Type TOPCon": {"temp_coeff": -0.0030, "base_pr": 0.83},
    "Mono PERC": {"temp_coeff": -0.0038, "base_pr": 0.80},
    "Bifacial": {"temp_coeff": -0.0032, "base_pr": 0.85},
}

MONTH_NAMES: list[str] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

DEFAULT_RATES: list[dict[str, Any]] = [
    {"item": "Solar Panels (Tier-1)", "unit": "w", "unit_price_pkr": 40.0, "systems": "Hybrid,Grid-Tied,Isolated"},
    {"item": "Inverter (Grid-Tied)", "unit": "kw", "unit_price_pkr": 28000.0, "systems": "Grid-Tied"},
    {"item": "Inverter (Hybrid / Off-Grid)", "unit": "kw", "unit_price_pkr": 42000.0, "systems": "Hybrid,Isolated"},
    {"item": "Lithium Battery Storage", "unit": "kwh", "unit_price_pkr": 50000.0, "systems": "Hybrid,Isolated"},
    {"item": "Mounting Structure", "unit": "kw", "unit_price_pkr": 18000.0, "systems": "Hybrid,Grid-Tied,Isolated"},
    {"item": "DC/AC Cabling, SPD & Earthing", "unit": "kw", "unit_price_pkr": 14000.0, "systems": "Hybrid,Grid-Tied,Isolated"},
    {"item": "Installation & Commissioning", "unit": "kw", "unit_price_pkr": 10000.0, "systems": "Hybrid,Grid-Tied,Isolated"},
]


def _normalize_polygon(polygon_coordinates: Sequence[Any]) -> list[tuple[float, float]]:
    """Accepts [(lat, lon), ...], [[x, y], ...], or [{'lat': ..., 'lng': ...}, ...]."""
    pts: list[tuple[float, float]] = []
    for item in polygon_coordinates:
        if isinstance(item, dict):
            lat = float(item.get("lat", item.get("latitude", 0.0)))
            lon = float(item.get("lng", item.get("lon", item.get("longitude", 0.0))))
            pts.append((lat, lon))
        else:
            pts.append((float(item[0]), float(item[1])))
    return pts


def _polygon_area_sqm(
    polygon_coordinates: Sequence[Any],
    coord_order: str = "lat_lon",
) -> float:
    pts = _normalize_polygon(polygon_coordinates)
    if len(pts) < 3:
        return 0.0

    if coord_order == "lng_lat":
        pts = [(lat, lon) for lon, lat in pts]

    is_lat_lon = (
        all(-90.0 <= a <= 90.0 and -180.0 <= b <= 180.0 for a, b in pts)
        and max(abs(a) for a, _ in pts) <= 90.0
        and any(abs(b) > 1.0 for _, b in pts)
    )

    if is_lat_lon:
        lat0 = sum(lat for lat, _ in pts) / len(pts)
        lon0 = sum(lon for _, lon in pts) / len(pts)
        m_per_deg_lat = 111_320.0
        m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
        projected = [
            ((lon - lon0) * m_per_deg_lon, (lat - lat0) * m_per_deg_lat)
            for lat, lon in pts
        ]
    else:
        projected = pts

    return 0.5 * abs(
        sum(
            projected[i][0] * projected[(i + 1) % len(projected)][1]
            - projected[(i + 1) % len(projected)][0] * projected[i][1]
            for i in range(len(projected))
        )
    )


def calculate_roof_capacity(
    polygon_coordinates,
    panel_wattage,
    panel_area,
    usable_area_factor=0.80,
    coord_order: str = "lat_lon",
) -> dict[str, Any]:
    """
    Input:
        polygon_coordinates: Roof boundary coordinates
        panel_wattage: Panel rating in watts
        panel_area: Panel dimensions in square metres
        usable_area_factor: Estimated usable roof proportion
        coord_order: 'lat_lon' (default) or 'lng_lat' for geographic polygons

    Output:
        {
            "roof_area_sqm": ...,
            "usable_area_sqm": ...,
            "maximum_panels": ...,
            "maximum_capacity_kw": ...
        }
    """
    roof_area_sqm = _polygon_area_sqm(polygon_coordinates, coord_order=coord_order)
    usable_area_sqm = roof_area_sqm * float(usable_area_factor)
    safe_panel_area = max(float(panel_area), 1e-6)

    maximum_panels = int(math.floor(usable_area_sqm / safe_panel_area))
    maximum_capacity_kw = round((maximum_panels * float(panel_wattage)) / 1000.0, 2)

    return {
        "roof_area_sqm": round(roof_area_sqm, 2),
        "usable_area_sqm": round(usable_area_sqm, 2),
        "maximum_panels": maximum_panels,
        "maximum_capacity_kw": maximum_capacity_kw,
    }


def fetch_nasa_2025_daily(latitude: float, longitude: float) -> pd.DataFrame:
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=ALLSKY_SFC_SW_DWN,T2M&community=RE"
        f"&longitude={longitude}&latitude={latitude}"
        "&start=20250101&end=20251231&format=JSON"
    )
    try:
        resp = requests.get(url, timeout=12)
        resp.raise_for_status()
        params = resp.json()["properties"]["parameter"]
        ghi = params["ALLSKY_SFC_SW_DWN"]
        t2m = params["T2M"]
        rows = [
            {"date": pd.to_datetime(k), "ghi": float(v), "t2m": float(t2m.get(k, 25.0))}
            for k, v in ghi.items()
            if float(v) >= 0
        ]
        df = pd.DataFrame(rows).sort_values("date")
        if not df.empty:
            df["source"] = "NASA_POWER_2025"
            return df
    except Exception:
        pass

    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    lat_scale = max(0.75, min(1.15, 1.0 - abs(abs(latitude) - 30.0) * 0.008))
    doy = dates.dayofyear.to_numpy()
    ghi = (5.2 + 1.6 * np.sin(2 * np.pi * (doy - 80) / 365.25)) * lat_scale
    t2m = 24.0 + 10.0 * np.sin(2 * np.pi * (doy - 105) / 365.25)
    return pd.DataFrame({"date": dates, "ghi": ghi, "t2m": t2m, "source": "OFFLINE_FALLBACK"})


def predict_generation(
    latitude,
    longitude,
    capacity_kw,
    panel_type,
    system_type,
    *,
    shading_factor: float = 1.0,
    monthly_bill_kwh: float = 500.0,
    tariff_import_pkr: float = 58.0,
    tariff_export_pkr: float = 20.0,
) -> dict[str, Any]:
    spec = PANEL_SPECS.get(panel_type, PANEL_SPECS["N-Type TOPCon"])
    df = fetch_nasa_2025_daily(float(latitude), float(longitude))

    temp_derate = np.clip(
        1.0 + spec["temp_coeff"] * np.maximum(df["t2m"].to_numpy() - 25.0, 0.0),
        0.82,
        1.0,
    )
    daily_pr = spec["base_pr"] * float(shading_factor) * temp_derate
    df["kwh"] = float(capacity_kw) * df["ghi"].to_numpy() * daily_pr

    monthly_series = df.groupby(df["date"].dt.strftime("%B"))["kwh"].sum()
    monthly_generation = {
        month: round(float(monthly_series.get(month, 0.0)), 1) for month in MONTH_NAMES
    }

    export_rate = 0.0 if system_type == "Isolated" else float(tariff_export_pkr)
    annual_savings = 0.0
    for gen_val in monthly_generation.values():
        # Need-first: satisfy monthly usage up to bill cap, export surplus (0 for Isolated)
        self_kwh = min(gen_val, float(monthly_bill_kwh))
        export_kwh = 0.0 if system_type == "Isolated" else max(gen_val - self_kwh, 0.0)
        annual_savings += (self_kwh * float(tariff_import_pkr)) + (export_kwh * export_rate)

    annual_generation_kwh = round(sum(monthly_generation.values()), 1)

    return {
        "monthly_generation": monthly_generation,
        "annual_generation_kwh": annual_generation_kwh,
        "annual_savings": round(annual_savings, 0),
    }


def build_quote(
    capacity_kw: float,
    system_type: str,
    annual_savings: float,
    rates_df: pd.DataFrame,
    battery_kwh: float = 5.12,
) -> dict[str, Any]:
    rows = []
    for _, r in rates_df.iterrows():
        systems = [s.strip() for s in str(r.get("systems", "")).split(",") if s.strip()]
        if systems and system_type not in systems:
            continue
        unit = str(r.get("unit", "kw")).strip().lower()
        price = float(r.get("unit_price_pkr", 0.0))
        if unit == "w":
            qty = capacity_kw * 1000.0
        elif unit == "kwh":
            qty = battery_kwh if system_type != "Grid-Tied" else 0.0
        else:
            qty = capacity_kw
        amount = qty * price
        rows.append(
            {
                "item": r["item"],
                "unit": unit,
                "qty": round(qty, 2),
                "rate_pkr": price,
                "amount_pkr": round(amount, 0),
            }
        )

    quote_df = pd.DataFrame(rows)
    total_cost = float(quote_df["amount_pkr"].sum()) if not quote_df.empty else 0.0
    payback_years = round(total_cost / annual_savings, 2) if annual_savings > 0 else math.inf

    return {
        "quote_df": quote_df,
        "total_cost_pkr": round(total_cost, 0),
        "payback_years": payback_years,
    }


def rates_to_excel_bytes(rates_df: pd.DataFrame) -> tuple[bytes, str, str]:
    buf = io.BytesIO()
    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            rates_df.to_excel(writer, index=False, sheet_name="Market_Rates")
        return (
            buf.getvalue(),
            "solar_market_rates_2026.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except ModuleNotFoundError:
        return (
            rates_df.to_csv(index=False).encode("utf-8"),
            "solar_market_rates_2026.csv",
            "text/csv",
        )

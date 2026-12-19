from pipeline import calculate_roof_capacity, predict_generation

# 1. Roof capacity contract (sample local/meter box; swap for Google Maps coords)
roof = calculate_roof_capacity(
    polygon_coordinates=[(0.0, 0.0), (12.0, 0.0), (12.0, 9.0), (0.0, 9.0)],
    panel_wattage=585,
    panel_area=2.58,
    usable_area_factor=0.80,
)
assert set(roof.keys()) == {
    "roof_area_sqm",
    "usable_area_sqm",
    "maximum_panels",
    "maximum_capacity_kw",
}

# 2. Forecasting graph contract
gen = predict_generation(
    latitude=33.6007,
    longitude=73.0679,
    capacity_kw=max(roof["maximum_capacity_kw"], 1.0),
    panel_type="N-Type TOPCon",
    system_type="Hybrid",
)
expected_months = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
assert set(gen.keys()) == {"monthly_generation", "annual_generation_kwh", "annual_savings"}
assert list(gen["monthly_generation"].keys()) == expected_months
print("Contracts OK:", roof, gen["annual_generation_kwh"], gen["annual_savings"])

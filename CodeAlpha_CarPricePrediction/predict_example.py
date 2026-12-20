"""Saved model ko load karke ek example prediction. Chalaiye: python predict_example.py"""
import json

import joblib

import car_utils as cu

model = joblib.load(cu.MODEL_PATH)
info = json.loads(cu.INFO_PATH.read_text(encoding="utf-8"))

rng = info["numeric_ranges"]
cats = info["categories"]

# Example input: har numeric feature ki median value aur har category ki pehli value
row = cu.build_input_row(
    brand=cats["brand"][0],
    year=info["reference_year"] - round(rng["car_age"]["median"]),
    km_driven=rng["km_driven"]["median"],
    fuel=cats["fuel"][0],
    seller_type=cats["seller_type"][0],
    transmission=cats["transmission"][0],
    owner=cats["owner"][0],
    mileage=rng["mileage"]["median"],
    engine=rng["engine"]["median"],
    max_power=rng["max_power"]["median"],
    seats=rng["seats"]["median"],
    reference_year=info["reference_year"],
)
print(row.to_string(index=False))
print("Predicted price:", cu.format_inr(model.predict(row)[0]))

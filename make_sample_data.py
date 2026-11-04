"""Writes data/sample_forecast.csv: SYNTHETIC demo data, same shape as a forecast
export (month, channel, brand, offtake columns). Safe to commit. Not real numbers.
Run:  python make_sample_data.py
"""
import random
import pandas as pd

random.seed(7)
channels = ["AMAZON", "FLIPKART", "BIGBASKET", "DMART", "MODERN TRADE"]
brands = {"RED LABEL": ("TEA", "Nutrition"), "TAJ MAHAL": ("TEA", "Nutrition"),
          "3 ROSES": ("TEA", "Nutrition"), "BRU": ("COFFEE", "Nutrition")}
formats = ["TEA POLYBAG 250G", "TEA POLYBAG 500G", "TEA CARTON 1KG"]
rows = []
for bm in range(202501, 202513):
    for ch in channels:
        for brand, (smallc, bg) in brands.items():
            for fmt in formats:
                eaches = random.randint(0, 6000) if random.random() > 0.15 else 0
                rows.append({
                    "BM": bm, "Channel": ch, "smallc": smallc, "bg": bg, "BRAND": brand, "format": fmt,
                    "Sales_offtake_eaches/offtake_forecast_eaches": eaches,
                    "Sales_offtake_rpm/offtake_forecast_rpm": eaches,
                    "Sales_offtake_value/offtake_forecast_value": round(eaches * random.uniform(0.04, 0.09), 2),
                    "mrp_updated": round(random.uniform(500, 560), 3),
                    "f_Promo_Flag": int(random.random() < 0.2),
                })
pd.DataFrame(rows).to_csv("data/sample_forecast.csv", index=False)
print(len(rows), "rows written to data/sample_forecast.csv")

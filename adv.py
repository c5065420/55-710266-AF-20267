# This is our advanced feature, it estimates 90% price range around a vehicle price estimate.
# Standalone: it does not use mercedes.py. It run with:  python adv.py 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path 

# Load merc.csv from this folder and clean it the same way as mercedes.py
csv_path = Path(__file__).resolve().with_name("merc.csv")
df = pd.read_csv(csv_path)
df["model"] = df["model"].str.strip()
df = df[df["model"].isin(["C Class", "E Class"])].copy()
df = df.drop_duplicates()
df = df[df["engineSize"] > 0]
df = df[df["fuelType"] != "Other"]
df["age"] = 2020 - df["year"]               # listings scraped in 2020
df["model_class"] = df["model"].str[0]      # "C" or "E"
df = df.reset_index(drop=True)

features = ["age", "mileage", "engineSize", "mpg", "tax",
            "model_class", "fuelType", "transmission"]
print("--- 1. Data ---")
print(df.shape)



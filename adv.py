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



# adv.py: We train the price model on 80% of cars and keep 20% back, unseen, to check its estimates against real prices. 
features = ["age", "mileage", "engineSize", "mpg", "tax",
            "model_class", "fuelType", "transmission"]
print("--- 1. Data ---")
print(df.shape)

print("\n--- 2. Price model ---") 
from sklearn.ensemble import GradientBoostingRegressor 
from sklearn.model_selection import train_test_split 
 
# Price model: all cleaned cars in df, the 8 features above, target = price 
Xp = pd.get_dummies(df[features], columns=["model_class", "fuelType", "transmission"], dtype=int) 
yp = df["price"] 
Xp_train, Xp_test, yp_train, yp_test = train_test_split(Xp, yp, test_size=0.2, random_state=42) 
 
price_model = GradientBoostingRegressor(n_estimators=300, random_state=42) 
price_model.fit(Xp_train, yp_train) 
pred = price_model.predict(Xp_test) 
print(len(Xp_train), "training cars,", len(Xp_test), "test cars") 
print("test RMSE: £", round(np.sqrt(np.mean((yp_test - pred) ** 2)))) 
print("test R²:", round(price_model.score(Xp_test, yp_test), 3)) 

# Analyze errors on the test cars
print("\n--- 3. Errors on the test cars ---") 
error = (yp_test - pred).abs() / pred      # how far off, as a share of the estimate 
print(error.describe().round(3)) 

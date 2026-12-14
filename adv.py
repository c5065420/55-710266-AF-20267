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

# Analyze errors on the test cars, The model is usually close (half the cars within about 5%), but a few are far off, so one number alone can mislead.
print("\n--- 3. Errors on the test cars ---") 
error = (yp_test - pred).abs() / pred    
print(error.describe().round(3)) 


# Target: 90% Across 100 random checks on unseen test cars, the estimated price range contained the actual price 90.0% of the time on average.
print("\n--- 4. 90% error size and fair check ---") 
older = Xp_test["age"] >= 6                # cars 6 or more years old 
coverage, older_coverage = [], [] 
for seed in range(100):                    # 100 different random halves 
    half_a, half_b = train_test_split(error, test_size=0.5, random_state=seed) 
    q = half_a.quantile(0.90)              # 90% error size from half A 
    coverage.append((half_b <= q).mean())  # share of half B inside the range 
    older_coverage.append((half_b[older[half_b.index]] <= q).mean()) 
 
print(f"average coverage on half B: {np.mean(coverage):.1%}") 
print(f"lowest {min(coverage):.1%}, highest {max(coverage):.1%}") 
print(f"cars 6+ years old: {np.mean(older_coverage):.1%} ({older.sum()} test cars)") 
 
q_all = error.quantile(0.90)               # the 90% error size from all test cars 
print(f"90% error size from all {len(error)} test cars: ±{q_all:.1%}")


# Each real price sits inside its range; dearer cars get wider ranges because the range is a percentage.
print("\n--- 5. Chart ---") 
ex = np.arange(10)                         # the first 10 test cars 
low, high = pred[ex] * (1 - q_all), pred[ex] * (1 + q_all) 
 
fig, ax = plt.subplots(figsize=(9, 4)) 
ax.errorbar(ex, pred[ex], yerr=[pred[ex] - low, high - pred[ex]], 
            fmt="o", capsize=5, label="estimate with 90% range") 
ax.scatter(ex, yp_test.iloc[ex], color="red", marker="x", s=60, zorder=3, label="real price") 
ax.set_xlabel("test car (never seen by the model)") 
ax.set_ylabel("price (£)") 
ax.set_title(f"90% price range for 10 unseen cars (average coverage: {np.mean(coverage):.1%})") 
ax.legend() 
plt.show() 

#This shows how the range answers the question: "How much could the price be off by?" 
# The answer is: "90% of the time, the real price will be within ±{q_all:.1%} of the estimate."
print("\n--- 6. One example car ---") 
like = df[(df["model_class"] == "C") & (df["fuelType"] == "Diesel") & (df["engineSize"] == 2.0)] 
car = pd.DataFrame([{"age": 3, "mileage": 30_000, "engineSize": 2.0, 
                     "mpg": like["mpg"].median(), "tax": like["tax"].median(), 
                     "model_class": "C", "fuelType": "Diesel", "transmission": "Semi-Auto"}]) 
car = pd.get_dummies(car, columns=["model_class", "fuelType", "transmission"], dtype=int) 
car = car.reindex(columns=Xp.columns, fill_value=0)     # same columns as the training data 
 
estimate = price_model.predict(car)[0] 
print(f"estimate £{estimate:,.0f}, 90% range £{estimate * (1 - q_all):,.0f} to £{estimate * (1 + q_all):,.0f}") 
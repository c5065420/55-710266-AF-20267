import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from pathlib import Path

csv_path = Path(__file__).resolve().with_name("merc.csv")
df = pd.read_csv(csv_path)
df["model"] = df["model"].str.strip()             
df = df[df["model"].isin(["C Class", "E Class"])].copy() 
df = df.drop_duplicates() 
df = df[df["engineSize"] > 0] 
df = df[df["fuelType"] != "Other"] 
df["age"] = 2020 - df["year"]                     
df["model_class"] = df["model"].str[0]            
df = df.reset_index(drop=True) 
print(df.shape) 

df.hist(bins=25, figsize=(10, 8)) 
plt.tight_layout() 
plt.show() 
print(df["age"].value_counts().sort_index()) 
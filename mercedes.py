import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from pathlib import Path

#Load the scraped Mercedes-Benz data from a CSV file, clean it, and prepare it for analysis. 
# The dataset contains information about various Mercedes-Benz models, including their age, engine size, fuel type, and price.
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
print(df.shape) 

#histogram of the age distribution of the cars in the dataset
df.hist(bins=25, figsize=(10, 8)) 
plt.tight_layout() 
plt.show() 
print(df["age"].value_counts().sort_index()) 

#The nearly-new Median Mercedes-Benz C-Class and E-Class models are the most common, with a median age of 3 years. The distribution of ages is skewed towards newer models, with a significant number of vehicles being less than 5 years old.

# 2.0 and 2.1 litre (also 1.5/1.6 and 2.9/3.0) are the same engine tier 
# from different generations, so round engine size to the nearest half litre 
df["engine_tier"] = (df["engineSize"] * 2).round() / 2 
spec = ["model_class", "engine_tier", "fuelType"] 
 
nearly_new = df[df["age"] <= 1] 
ref = (nearly_new.groupby(spec)["price"] 
       .agg(new_price="median", n_new="size") 
       .reset_index()) 
ref = ref[ref["n_new"] >= 5]          # need at least 5 nearly-new cars 
print(len(ref), "spec groups have a reliable nearly-new price") 
ref.sort_values("new_price") 

# To determine how much value a car keeps as it ages, we can compare the price of used cars (age 2+) to the median price of nearly-new cars of the same spec. We will calculate the retention ratio and visualize it.

used = df[df["age"] >= 2].merge(ref, on=spec, how="inner") 
used = used[used["fuelType"] != "Hybrid"].reset_index(drop=True) 
used["retention"] = used["price"] / used["new_price"] 
 
print(len(used), "used cars (age 2+) have a nearly-new reference price") 
print((df["age"] >= 2).sum() - len(used), "used cars dropped (no reference price, or hybrid)") 
print(used["retention"].describe().round(2)) 
 
curve = used.groupby("age")["retention"].median() 
curve.plot(marker="o") 
plt.xlabel("Age (years)") 
plt.ylabel("Share of nearly-new price kept (median)") 
plt.title("How much value a car keeps, by age") 
plt.show() 

#using classifier turn the retention ratio into a binary classification problem: cars that retain more than 50% of their nearly-new price are considered "good value" (1), while those that retain less than 50% are considered "poor value" (0). We can then use a classifier to predict whether a car will be good or poor value based on its features.

used["age_band"] = used["age"].clip(upper=8)      # ages 8+ are few, so pool them 
typical = used.groupby("age_band")["retention"].transform("median") 
used["keeps_value"] = (used["retention"] > typical).astype(int) 
 
print(used["keeps_value"].value_counts()) 
used["keeps_value"].value_counts().plot(kind="bar") 
plt.xticks([0, 1], ["0 = loses value fast", "1 = keeps value well"], rotation=0) 
plt.title("Class balance") 
plt.show() 


# To decide what the model is allowed to see, to prevent leakage.
features = ["age", "mileage", "engineSize", "mpg", "tax", 
            "model_class", "fuelType", "transmission"] 
 
X = pd.get_dummies(used[features], 
                   columns=["model_class", "fuelType", "transmission"], 
                   dtype=int) 
y = used["keeps_value"] 
print(X.shape) 
print(X.columns.tolist()) 



# Reserve 30% of the cars as unseen test data so the model can be fairly evaluated after training.
from sklearn.model_selection import train_test_split 
 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                    stratify=y, 
                                                    random_state=13) 
print(X_train.shape, X_test.shape) 
print(y_train.mean().round(3), y_test.mean().round(3)) 



# The DummyClassifier baseline to beat 
from sklearn.dummy import DummyClassifier 
from sklearn.metrics import accuracy_score 
 
dummy = DummyClassifier(strategy="most_frequent") 
dummy.fit(X_train, y_train) 
print("baseline accuracy:", round(accuracy_score(y_test, dummy.predict(X_test)), 3))



# This is the first real model, using the same settings as the XAI lab. A decision tree is easy to interpret, making it a good starting point. 
from sklearn.tree import DecisionTreeClassifier, plot_tree 
from sklearn.metrics import classification_report 
 
class_names = ["Loses value fast", "Keeps value well"]   # order = label 0, then 1 
 
dt_clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, random_state=42) 
dt_clf.fit(X_train, y_train) 
y_pred = dt_clf.predict(X_test) 
print(classification_report(y_test, y_pred, target_names=class_names)) 



# Show how the model makes decisions. This interpretable by design view is a core part of the XAI lab. 
fig = plt.figure(figsize=(25, 12)) 
_ = plot_tree(dt_clf, feature_names=list(X_train.columns), 
              class_names=class_names, filled=True, max_depth=2, fontsize=12) 
plt.show() 



# Try two stronger models from the XAI lab that combine many decision trees.
from xgboost import XGBClassifier 
from sklearn.ensemble import RandomForestClassifier 
 
xgb_clf = XGBClassifier(random_state=42) 
xgb_clf.fit(X_train, y_train) 
 
rf_clf = RandomForestClassifier(max_features=2, n_estimators=100, random_state=42) 
rf_clf.fit(X_train, y_train) 
 
for name, model in [("XGBoost", xgb_clf), ("Random forest", rf_clf)]: 
    print(name) 
    print(classification_report(y_test, model.predict(X_test), target_names=class_names)) 


# To split the training data into 5 parts. Train on 4, test on the fifth, and repeat 5 times so each part is tested once. Then average the 5 scores.

from sklearn.model_selection import cross_val_score, StratifiedKFold 
from sklearn.metrics import f1_score 
 
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) 
rows = [] 
for name, model in [("Baseline", dummy), ("Decision tree", dt_clf), 
                    ("XGBoost", xgb_clf), ("Random forest", rf_clf)]: 
    cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy") 
    rows.append({"model": name, 
                 "train accuracy": accuracy_score(y_train, model.predict(X_train)), 
                 "CV accuracy": cv_acc.mean(), 
                 "CV spread (sd)": cv_acc.std(), 
                 "test accuracy": accuracy_score(y_test, model.predict(X_test)), 
                 "test F1": f1_score(y_test, model.predict(X_test))}) 
results = pd.DataFrame(rows).round(3) 
results 


# Show the confusion matrix for the XGBoost model on the test set. This is a common way to visualize how well a classification model is performing, showing the counts of true positives, true negatives, false positives, and false negatives.

from sklearn.metrics import ConfusionMatrixDisplay 
 
ConfusionMatrixDisplay.from_estimator(xgb_clf, X_test, y_test, 
                                      display_labels=class_names, cmap="Blues") 
plt.title("XGBoost on the test set") 
plt.show() 

#show that the model has learned general patterns, not memorised the training cars
depths = range(1, 16) 
train_acc, cv_acc = [], [] 
for d in depths: 
    tree = DecisionTreeClassifier(max_depth=d, min_samples_leaf=2, random_state=42) 
    tree.fit(X_train, y_train) 
    train_acc.append(accuracy_score(y_train, tree.predict(X_train))) 
    cv_acc.append(cross_val_score(tree, X_train, y_train, cv=cv).mean()) 
 
plt.plot(depths, train_acc, marker="o", label="training data") 
plt.plot(depths, cv_acc, marker="o", label="cross-validation (unseen folds)") 
plt.xlabel("max_depth"); plt.ylabel("accuracy"); plt.legend() 
plt.title("Deeper trees: better on training data, not on new data") 
plt.show() 
print("best depth by CV:", list(depths)[int(np.argmax(cv_acc))], "CV accuracy", round(max(cv_acc), 3)) 

#prove that the features in B1 are honest, by showing what happens when the answer is let in.
X_leaky = X.copy() 
X_leaky["price"] = used["price"] 
X_leaky["new_price"] = used["new_price"] 
Xl_train, Xl_test = X_leaky.loc[X_train.index], X_leaky.loc[X_test.index] 
 
leaky = XGBClassifier(random_state=42).fit(Xl_train, y_train) 
print("honest features :", round(accuracy_score(y_test, xgb_clf.predict(X_test)), 3)) 
print("with price added:", round(accuracy_score(y_test, leaky.predict(Xl_test)), 3)) 


# To Find which features matter most overall and show whether they increase or decrease value.
import shap 
 
explainer = shap.TreeExplainer(xgb_clf) 
shap_values = explainer.shap_values(X_test) 
shap.summary_plot(shap_values, X_test) 

# To show how the model makes a decision for a single car, we can use SHAP force plots. These plots visualize the contribution of each feature to the model's prediction for that specific instance.
i = 0                                   # try other rows too 
print(X_test.iloc[i]) 
print("true label:", class_names[y_test.iloc[i]], 
      "| predicted:", class_names[xgb_clf.predict(X_test.iloc[[i]])[0]]) 
shap.force_plot(explainer.expected_value, shap_values[i, :], X_test.iloc[i, :], 
                matplotlib=True) 

# make sure the model's story matches the raw data, and turn it into business advice.
for col in ["fuelType", "transmission", "model_class"]: 
    print(used.groupby(col)["keeps_value"].agg(["mean", "size"]).round(2), "\n") 
 
used["mileage_band"] = pd.qcut(used["mileage"], 4, 
                               labels=["lowest 25%", "2nd", "3rd", "highest 25%"]) 
print(used.groupby("mileage_band", observed=True)["keeps_value"].mean().round(2)) 




# train_models.py
# Here we train 3 ML models on pairs.csv and compare them.

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

data = pd.read_csv("pairs.csv")
print(data.head())
print(data.isnull().sum())      # checking missing values

# features (X) and target (y)
X = data[["common_skills", "same_state", "exp_gap", "wage_gap", "worker_age"]]
y = data["matched"]

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

results = []
trained = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 3),
        "Precision": round(precision_score(y_test, pred), 3),
        "Recall": round(recall_score(y_test, pred), 3),
        "F1 Score": round(f1_score(y_test, pred), 3),
    })
    trained[name] = model
    print("\n", name)
    print(confusion_matrix(y_test, pred))

results_df = pd.DataFrame(results)
print("\n", results_df)

results_df.to_csv("model_results.csv", index=False)
# saving the model with best F1 score for the website
best_name = results_df.sort_values("F1 Score", ascending=False).iloc[0]["Model"]
print("\nBest model:", best_name)
pickle.dump(trained[best_name], open("model.pkl", "wb"))

# feature importance of random forest
imp = pd.Series(trained["Random Forest"].feature_importances_, index=X.columns)
print("\nFeature importance:\n", imp.sort_values(ascending=False))

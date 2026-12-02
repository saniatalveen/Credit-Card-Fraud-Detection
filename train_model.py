import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

data = pd.read_csv("creditcard.csv")
X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=10, class_weight="balanced", n_jobs=-1, random_state=42
    ),
}

results = {}
for name, model in models.items():
    print("Training", name, "...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(name)
    print("Precision:", round(results[name]["precision"], 4))
    print("Recall:", round(results[name]["recall"], 4))
    print("F1-score:", round(results[name]["f1"], 4))
    print("Confusion matrix:", results[name]["confusion_matrix"], "\n")

best_name = max(results, key=lambda n: results[n]["f1"])
best_model = models[best_name]
print("Best model:", best_name)
joblib.dump(best_model, "model.pkl")

info = {
    "best_model": best_name,
    "total_rows": len(data),
    "frauds": int(y.sum()),
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "results": results,
}
json.dump(info, open("metrics.json", "w"), indent=2)

best_pred = best_model.predict(X_test)
legit = X_test[(y_test == 0) & (best_pred == 0)].head(5)
fraud = X_test[(y_test == 1) & (best_pred == 1)].head(5)
sample = pd.concat([legit.assign(Class=0), fraud.assign(Class=1)])
sample.to_csv("sample_transactions.csv", index=False)
print("Saved model.pkl, metrics.json and sample_transactions.csv")

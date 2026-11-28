import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from generate_data import make_dataset

FEATURES = ["temperature", "vibration", "pressure", "rpm", "humidity"]

def main():
    df = make_dataset()
    X = df[FEATURES]
    y = df["failure_24h"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print("Evaluation on held-out synthetic test data")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    try:
        print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    except ValueError:
        print("ROC-AUC unavailable: test set contains one class.")

    joblib.dump({"model": model, "features": FEATURES}, "maintenance_model.joblib")
    with open("model_info.json", "w", encoding="utf-8") as f:
        json.dump({"features": FEATURES, "target": "failure_24h",
                   "description": "Synthetic demonstration model"}, f, indent=2)
    print("Saved maintenance_model.joblib")

if __name__ == "__main__":
    main()

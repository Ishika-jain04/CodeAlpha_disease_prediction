import argparse, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=500),
    "svm": SVC(probability=True),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "xgboost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

def load_csv(dataset):
    if dataset == "heart":
        df = pd.read_csv("data/heart.csv")
        X = df.drop("target", axis=1)
        y = df["target"]
    elif dataset == "diabetes":
        df = pd.read_csv("data/diabetes.csv")
        X = df.drop("class", axis=1)
        y = df["class"]
    elif dataset == "breast_cancer":
        df = pd.read_csv("data/breast_cancer.csv")
        X = df.drop("target", axis=1)
        y = df["target"]
    else:
        raise ValueError("Unknown dataset")
    return X, y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["heart","diabetes","breast_cancer"])
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--save-model", default="./model.joblib")
    args = parser.parse_args()

    X, y = load_csv(args.dataset)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = MODELS[args.model]
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    joblib.dump(model, args.save_model)
    joblib.dump(scaler, "scaler.joblib")
    print("Saved model and scaler.")

if __name__ == "__main__":
    main()

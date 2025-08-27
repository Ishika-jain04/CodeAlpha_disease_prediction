import argparse, joblib, pandas as pd
import numpy as np

def load_input(path):
    df = pd.read_csv(path)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True, help="CSV file with single row of features")
    args = parser.parse_args()

    model = joblib.load(args.model)
    scaler = joblib.load("scaler.joblib")
    df = load_input(args.input)
    X = scaler.transform(df.values)
    preds = model.predict(X)
    probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    print("Prediction:", preds[0])
    if probs is not None:
        print("Probabilities:", probs[0])

if __name__ == "__main__":
    main()

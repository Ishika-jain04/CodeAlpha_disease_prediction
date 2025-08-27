# Disease Prediction from Medical Data (v2)

This project contains example code to train and evaluate ML models for disease prediction
using structured datasets (Heart Disease, Diabetes, Breast Cancer).

## Quick setup
```bash
pip install -r requirements.txt
python -m src.train --dataset heart --model random_forest --save-model ./heart_rf.joblib
```

## Files
- `data/` : sample CSV files for Heart, Diabetes, Breast Cancer (small synthetic / sample rows)
- `src/train.py` : training script (loads CSV, trains selected model)
- `src/predict.py` : example prediction script (loads saved model and predicts single row)
- `requirements.txt` : dependencies

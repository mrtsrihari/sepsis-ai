import joblib
from pathlib import Path
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:
    from sklearn.model_selection import GroupKFold as StratifiedGroupKFold

from src.preprocessing import build_preprocessor, save_preprocessor


def train_from_processed(processed_path: str, label_col: str = 'sepsis_label', patient_col: str = 'patient_id'):
    df = pd.read_csv(processed_path)
    X = df.drop([label_col, patient_col], axis=1)
    y = df[label_col]
    groups = df[patient_col]

    pre = build_preprocessor()
    X_proc = pre.fit_transform(X)
    # save feature names for serving order
    try:
        Path('models').mkdir(parents=True, exist_ok=True)
        joblib.dump(list(X.columns), 'models/feature_names.joblib')
    except Exception:
        pass
    save_preprocessor(pre, 'models/preprocessor.joblib')

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    # take first split for prototyping training loop
    for train_idx, val_idx in sgkf.split(X_proc, y, groups):
        X_train, X_val = X_proc[train_idx], X_proc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        break

    smote = SMOTE(random_state=42)
    X_train_rs, y_train_rs = smote.fit_resample(X_train, y_train)

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    # Fit without early stopping arg to maximize compatibility across xgboost versions
    model.fit(
        X_train_rs, y_train_rs,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    Path('models').mkdir(parents=True, exist_ok=True)
    joblib.dump(model, 'models/sepsis_model.pkl')
    print('Model and preprocessor saved to models/')


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--processed', default='data/processed/features.csv')
    p.add_argument('--label', default='sepsis_label')
    p.add_argument('--patient', default='patient_id')
    args = p.parse_args()
    train_from_processed(args.processed, label_col=args.label, patient_col=args.patient)

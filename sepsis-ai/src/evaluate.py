import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix


def evaluate_model(model_path: str, data_path: str, label_col: str = 'sepsis_label', patient_col: str = 'patient_id'):
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    X = df.drop([label_col, patient_col], axis=1)
    y = df[label_col]

    # apply saved preprocessor if available
    try:
        pre = joblib.load('models/preprocessor.joblib')
        X_proc = pre.transform(X)
    except Exception:
        X_proc = X.values

    probs = model.predict_proba(X_proc)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc = roc_auc_score(y, probs)
    precision, recall, f1, _ = precision_recall_fscore_support(y, preds, average='binary')
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    results = {
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }
    return results


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='models/sepsis_model.pkl')
    p.add_argument('--data', default='data/processed/features.csv')
    p.add_argument('--label', default='sepsis_label')
    p.add_argument('--patient', default='patient_id')
    args = p.parse_args()
    print(evaluate_model(args.model, args.data, label_col=args.label, patient_col=args.patient))

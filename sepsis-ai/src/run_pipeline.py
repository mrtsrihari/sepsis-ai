"""Run end-to-end: preprocess raw CSV -> save processed -> train -> evaluate.

Usage example:
    python src/run_pipeline.py --raw data/raw/Dataset.csv
"""
import argparse
from pathlib import Path
import pandas as pd

from src.feature_engineering import hourly_aggregate
from src.train import train_from_processed
from src.evaluate import evaluate_model


def preprocess(raw_path: str, processed_out: str, time_col: str, patient_col: str, label_col: str):
    df = pd.read_csv(raw_path)
    if time_col not in df.columns:
        # try common alternatives
        for alt in ['time', 'timestamp', 'Time']:
            if alt in df.columns:
                time_col = alt
                break
    agg = hourly_aggregate(df, time_col=time_col, patient_col=patient_col)
    # keep label if present
    if label_col in df.columns:
        # create labels grouped by patient and the original time column value
        labels = df.groupby([patient_col, time_col])[label_col].max().reset_index()
        # align to the aggregated 'hour' column created by hourly_aggregate
        labels = labels.rename(columns={time_col: 'hour'})
        processed = agg.merge(labels, on=[patient_col, 'hour'], how='left')
        # normalize label column name if merge created _x/_y
        lx = f"{label_col}_x"
        ly = f"{label_col}_y"
        if lx in processed.columns or ly in processed.columns:
            left = processed[lx] if lx in processed.columns else None
            right = processed[ly] if ly in processed.columns else None
            if left is not None and right is not None:
                processed[label_col] = left.fillna(right)
            elif left is not None:
                processed[label_col] = left
            else:
                processed[label_col] = right
            for c in [lx, ly]:
                if c in processed.columns:
                    processed.drop(columns=[c], inplace=True)
    else:
        processed = agg

    out = Path(processed_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(out, index=False)
    print('Saved processed features to', out)
    return str(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', required=True, help='Raw CSV path')
    p.add_argument('--processed', default='data/processed/features.csv')
    p.add_argument('--time_col', default='timestamp')
    p.add_argument('--patient_col', default='patient_id')
    p.add_argument('--label_col', default='sepsis_label')
    args = p.parse_args()

    processed = preprocess(args.raw, args.processed, args.time_col, args.patient_col, args.label_col)

    print('Training model...')
    train_from_processed(processed, label_col=args.label_col, patient_col=args.patient_col)

    print('Evaluating model...')
    results = evaluate_model('models/sepsis_model.pkl', processed, label_col=args.label_col, patient_col=args.patient_col)
    print('Evaluation results:')
    print(results)


if __name__ == '__main__':
    main()

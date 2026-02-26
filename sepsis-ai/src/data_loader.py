from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw'
PROCESSED_DIR = ROOT / 'data' / 'processed'

def load_raw_csv(name: str) -> pd.DataFrame:
    path = RAW_DIR / name
    return pd.read_csv(path)

def load_processed(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / name
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    return pd.read_csv(path)

def save_processed(df: pd.DataFrame, name: str):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / name
    if name.endswith('.parquet'):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)

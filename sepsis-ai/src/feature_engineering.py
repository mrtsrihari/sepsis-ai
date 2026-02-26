import pandas as pd


def hourly_aggregate(df: pd.DataFrame, time_col: str = 'timestamp', patient_col: str = 'patient_id') -> pd.DataFrame:
    """Aggregate time-series into hour-level rows per patient using mean for numeric features.

    Expects `time_col` to be parseable by pandas.to_datetime.
    """
    df = df.copy()
    # If time_col appears to be datetime-like, floor to hour; otherwise assume it's already an hour index
    try:
        if pd.api.types.is_datetime64_any_dtype(df[time_col]):
            df[time_col] = pd.to_datetime(df[time_col])
            df['hour'] = df[time_col].dt.floor('h')
        else:
            # numeric or already hour index
            df['hour'] = df[time_col]
    except Exception:
        # fallback: attempt datetime parse, else use raw values
        try:
            df[time_col] = pd.to_datetime(df[time_col])
            df['hour'] = df[time_col].dt.floor('h')
        except Exception:
            df['hour'] = df[time_col]
    agg = df.groupby([patient_col, 'hour']).mean().reset_index()
    return agg

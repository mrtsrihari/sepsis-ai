from pathlib import Path
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_preprocessor() -> Pipeline:
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    return pipe


def save_preprocessor(pipe: Pipeline, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)


def load_preprocessor(path: str) -> Pipeline:
    return joblib.load(path)

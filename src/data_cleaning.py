import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removidas {before - len(df)} linha(s) duplicada(s). Linhas restantes: {len(df)}")
    return df


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "mean",
    threshold: float = 0.5,
) -> pd.DataFrame:
    df = df.copy()

    missing_frac = df.isnull().mean()
    cols_to_drop = missing_frac[missing_frac > threshold].index.tolist()
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"Colunas removidas (>{threshold*100:.0f}% ausentes): {cols_to_drop}")
    else:
        print("Nenhuma coluna removida por valores ausentes.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        imputer = SimpleImputer(strategy=strategy)
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].fillna("missing")

    return df


def encode_target(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, LabelEncoder]:
    order = ["low", "medium", "high"]
    encoder = LabelEncoder()
    encoder.classes_ = np.array(order)
    df = df.copy()
    df[target_col] = encoder.transform(df[target_col].str.lower().str.strip())
    return df, encoder

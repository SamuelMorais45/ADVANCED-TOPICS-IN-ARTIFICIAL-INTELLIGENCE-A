
import pandas as pd

def compute_iqr_fences(
    X_train: pd.DataFrame,
    multiplier: float = 1.5,
) -> dict[str, tuple[float, float]]:
    fences: dict[str, tuple[float, float]] = {}
    for col in X_train.select_dtypes(include="number").columns:
        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1
        fences[col] = (q1 - multiplier * iqr, q3 + multiplier * iqr)
    return fences


def cap_outliers(
    df: pd.DataFrame,
    fences: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    df = df.copy()
    outlier_counts: dict[str, int] = {}

    for col, (lower, upper) in fences.items():
        if col not in df.columns:
            continue
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        if n_out:
            outlier_counts[col] = int(n_out)
        df[col] = df[col].clip(lower=lower, upper=upper)

    if outlier_counts:
        print("=== Capagem de Outliers (IQR ×1.5) ===")
        for col, n in outlier_counts.items():
            lo, hi = fences[col]
            print(f"  {col:<25} {n} valor(es) capado(s)  [{lo:.4f}, {hi:.4f}]")
    else:
        print("=== Capagem de Outliers: nenhum outlier detectado ===")

    return df


def treat_outliers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    multiplier: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    fences = compute_iqr_fences(X_train, multiplier=multiplier)

    print("[Train]", end=" ")
    X_train_capped = cap_outliers(X_train, fences)
    print("[Test] ", end=" ")
    X_test_capped  = cap_outliers(X_test,  fences)

    return X_train_capped, X_test_capped, fences

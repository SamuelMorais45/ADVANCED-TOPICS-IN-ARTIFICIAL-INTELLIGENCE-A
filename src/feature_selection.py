import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    k: int | str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], SelectKBest]:
    if isinstance(k, int) and k > X_train.shape[1]:
        raise ValueError(
            f"k={k} não pode exceder o número de features disponíveis "
            f"({X_train.shape[1]})."
        )

    selector_anova = SelectKBest(score_func=f_classif, k="all")
    selector_anova.fit(X_train, y_train)
    scores_anova = pd.Series(selector_anova.scores_, index=X_train.columns)

    mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
    scores_mi = pd.Series(mi_scores, index=X_train.columns)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    scores_rf = pd.Series(rf.feature_importances_, index=X_train.columns)

    def _normalizar(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 0 else s * 0

    norm_anova = _normalizar(scores_anova)
    norm_mi    = _normalizar(scores_mi)
    norm_rf    = _normalizar(scores_rf)

    ranking_final = (norm_anova + norm_mi + norm_rf) / 3
    ranking_final = ranking_final.sort_values(ascending=False)

    tabela = pd.DataFrame({
        "ANOVA (norm)": norm_anova,
        "Inf. Mútua (norm)": norm_mi,
        "Random Forest (norm)": norm_rf,
        "Score Final": ranking_final,
    }).sort_values("Score Final", ascending=False)

    print("\n=== Seleção de Features — Ranking Combinado (3 métodos) ===")
    print(tabela.round(4).to_string())

    if k == "all":
        selected_cols = ranking_final.index.tolist()
    else:
        selected_cols = ranking_final.head(k).index.tolist()

    selector_final = SelectKBest(score_func=f_classif, k=len(selected_cols))
    selector_final.fit(X_train[selected_cols], y_train)

    X_train_sel = X_train[selected_cols].copy()
    X_test_sel  = X_test[selected_cols].copy()

    print(f"\nSelecionadas {len(selected_cols)} / {len(X_train.columns)} features: {selected_cols}\n")

    return X_train_sel, X_test_sel, selected_cols, selector_final

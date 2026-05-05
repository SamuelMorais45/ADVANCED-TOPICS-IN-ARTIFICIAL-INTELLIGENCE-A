
import os
import sys

_SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import pytest

from feature_selection import select_features


@pytest.fixture
def dados_sinteticos():
    np.random.seed(42)
    n = 80

    y_tr = pd.Series(np.array([0] * 40 + [1] * 40))
    y_te = pd.Series(np.array([0] * 10 + [1] * 10))

    X_tr = pd.DataFrame({
        "util_a": np.where(y_tr == 1, np.random.normal(5, 0.5, n), np.random.normal(0, 0.5, n)),
        "util_b": np.where(y_tr == 1, np.random.normal(3, 0.5, n), np.random.normal(-3, 0.5, n)),
        "ruido":  np.random.normal(0, 1, n),
    })
    X_te = pd.DataFrame({
        "util_a": np.where(y_te == 1, np.random.normal(5, 0.5, 20), np.random.normal(0, 0.5, 20)),
        "util_b": np.where(y_te == 1, np.random.normal(3, 0.5, 20), np.random.normal(-3, 0.5, 20)),
        "ruido":  np.random.normal(0, 1, 20),
    })
    return X_tr, y_tr, X_te, y_te


class TestSelectFeatures:

    def test_retorna_quatro_elementos(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        resultado = select_features(X_tr, y_tr, X_te, k=2)
        assert len(resultado) == 4

    def test_numero_de_colunas_selecionadas(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        X_tr_sel, X_te_sel, cols, _ = select_features(X_tr, y_tr, X_te, k=2)
        assert X_tr_sel.shape[1] == 2
        assert X_te_sel.shape[1] == 2
        assert len(cols) == 2

    def test_mesmas_colunas_no_treino_e_teste(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        X_tr_sel, X_te_sel, cols, _ = select_features(X_tr, y_tr, X_te, k=2)
        assert list(X_tr_sel.columns) == list(X_te_sel.columns)
        assert list(X_tr_sel.columns) == cols

    def test_feature_irrelevante_descartada(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        _, _, cols, _ = select_features(X_tr, y_tr, X_te, k=2)
        assert "ruido" not in cols, (
            "'ruido' foi selecionado, mas deveria ter sido descartado como feature irrelevante"
        )

    def test_k_all_mantém_todas_as_colunas(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        X_tr_sel, X_te_sel, cols, _ = select_features(X_tr, y_tr, X_te, k="all")
        assert X_tr_sel.shape[1] == X_tr.shape[1]
        assert set(cols) == set(X_tr.columns)

    def test_shapes_de_linhas_preservados(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        X_tr_sel, X_te_sel, _, _ = select_features(X_tr, y_tr, X_te, k=2)
        assert len(X_tr_sel) == len(X_tr)
        assert len(X_te_sel) == len(X_te)

    def test_k_maior_que_features_levanta_erro(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        with pytest.raises(ValueError, match="cannot exceed"):
            select_features(X_tr, y_tr, X_te, k=100)

    def test_selector_retornado_pode_transformar_novos_dados(self, dados_sinteticos):
        X_tr, y_tr, X_te, _ = dados_sinteticos
        _, _, cols, selector = select_features(X_tr, y_tr, X_te, k=2)

        X_novo = X_tr.head(5)
        X_novo_sel = selector.transform(X_novo)
        assert X_novo_sel.shape == (5, 2)

    def test_anti_leakage_fit_apenas_no_treino(self, dados_sinteticos):
        from sklearn.feature_selection import SelectKBest, f_classif

        X_tr, y_tr, X_te, _ = dados_sinteticos
        X_tr_sel, X_te_sel, cols, selector = select_features(X_tr, y_tr, X_te, k=2)

        ref_selector = SelectKBest(f_classif, k=2).fit(X_tr, y_tr)
        X_te_ref = ref_selector.transform(X_te)

        np.testing.assert_array_almost_equal(
            sorted(selector.scores_),
            sorted(ref_selector.scores_),
            decimal=5,
        )

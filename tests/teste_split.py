

import os
import sys

_SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import pytest

from split_data import split_features_target, split_train_test



@pytest.fixture
def df_encoded() -> pd.DataFrame:
    return pd.DataFrame({
        "fixed_acidity":  [7.0, 7.2, 7.4, 7.6,   8.0, 8.2, 8.4, 8.6,   9.0, 9.2, 9.4, 9.6],
        "residual_sugar": [1.9, 2.0, 2.1, 2.2,   2.5, 2.6, 2.7, 2.8,   3.0, 3.1, 3.2, 3.3],
        "alcohol":        [9.4, 9.5, 9.6, 9.7,  10.5,10.6,10.7,10.8,  12.0,12.1,12.2,12.3],
        "density":        [0.998]*4 + [0.995]*4 + [0.990]*4,
        # Classes balanceadas: 4 linhas de cada (low=0, medium=1, high=2)
        "quality_label":  [0, 0, 0, 0,   1, 1, 1, 1,   2, 2, 2, 2],
    })


FEATURE_COLS = ["fixed_acidity", "residual_sugar", "alcohol", "density"]
TARGET_COL   = "quality_label"


class TestSplitFeaturesTarget:

    def test_x_tem_colunas_corretas(self, df_encoded):
        X, _ = split_features_target(df_encoded, FEATURE_COLS, TARGET_COL)
        assert list(X.columns) == FEATURE_COLS

    def test_y_e_a_coluna_target(self, df_encoded):
        _, y = split_features_target(df_encoded, FEATURE_COLS, TARGET_COL)
        assert y.name == TARGET_COL
        assert set(y.unique()) == {0, 1, 2}

    def test_x_nao_contem_target(self, df_encoded):
        X, _ = split_features_target(df_encoded, FEATURE_COLS, TARGET_COL)
        assert TARGET_COL not in X.columns, (
            "Target vazou para dentro das features — data leakage!"
        )

    def test_numero_de_linhas_preservado(self, df_encoded):
        X, y = split_features_target(df_encoded, FEATURE_COLS, TARGET_COL)
        assert len(X) == len(df_encoded)
        assert len(y) == len(df_encoded)

    def test_x_e_y_estao_alinhados(self, df_encoded):
        X, y = split_features_target(df_encoded, FEATURE_COLS, TARGET_COL)
        assert list(X.index) == list(y.index)

    def test_feature_inexistente_levanta_erro(self, df_encoded):
        with pytest.raises(ValueError, match="not found"):
            split_features_target(df_encoded, ["coluna_que_nao_existe"], TARGET_COL)

    def test_target_inexistente_levanta_erro(self, df_encoded):
        with pytest.raises(ValueError, match="not found"):
            split_features_target(df_encoded, FEATURE_COLS, "coluna_errada")

    def test_multiplas_features_inexistentes_reporta_todas(self, df_encoded):
        cols_erradas = ["col_a", "col_b"]
        with pytest.raises(ValueError):
            split_features_target(df_encoded, cols_erradas, TARGET_COL)




class TestSplitTrainTest:


    @pytest.fixture
    def X_y(self, df_encoded):
        X = df_encoded[FEATURE_COLS]
        y = df_encoded[TARGET_COL]
        return X, y

    def test_soma_das_partes_e_o_total(self, X_y):
        X, y = X_y
        X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.25)
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)

    def test_proporcao_de_teste_aproximada(self, X_y):
        X, y = X_y
        X_train, X_test, _, _ = split_train_test(X, y, test_size=0.25)
        proporcao_real = len(X_test) / (len(X_train) + len(X_test))
        assert abs(proporcao_real - 0.25) < 0.05, (
            f"Proporção de teste esperada ~0.25, obtida {proporcao_real:.2f}"
        )

    def test_split_e_estratificado(self, X_y):
        X, y = X_y
        _, _, _, y_test = split_train_test(X, y, test_size=0.25, random_state=42)
        classes_no_teste = set(y_test.unique())
        assert classes_no_teste == {0, 1, 2}, (
            f"Estratificação falhou — classes no teste: {classes_no_teste}"
        )

    def test_reproducibilidade_com_mesma_seed(self, X_y):
        X, y = X_y
        X_train_a, X_test_a, _, _ = split_train_test(X, y, random_state=42)
        X_train_b, X_test_b, _, _ = split_train_test(X, y, random_state=42)
        assert list(X_train_a.index) == list(X_train_b.index), (
            "Split com mesma seed produziu resultados diferentes — não é reproduzível!"
        )

    def test_seeds_diferentes_produzem_splits_diferentes(self, X_y):
        X, y = X_y
        X_train_a, _, _, _ = split_train_test(X, y, random_state=0)
        X_train_b, _, _, _ = split_train_test(X, y, random_state=99)
        assert list(X_train_a.index) != list(X_train_b.index)

    def test_x_train_e_y_train_alinhados(self, X_y):
        X, y = X_y
        X_train, _, y_train, _ = split_train_test(X, y)
        assert list(X_train.index) == list(y_train.index)

    def test_x_test_e_y_test_alinhados(self, X_y):
        X, y = X_y
        _, X_test, _, y_test = split_train_test(X, y)
        assert list(X_test.index) == list(y_test.index)

    def test_treino_e_teste_sem_sobreposicao(self, X_y):
        X, y = X_y
        X_train, X_test, _, _ = split_train_test(X, y)
        indices_treino = set(X_train.index)
        indices_teste  = set(X_test.index)
        sobreposicao   = indices_treino & indices_teste
        assert len(sobreposicao) == 0, (
            f"Linhas aparecem em treino E teste: {sobreposicao}"
        )

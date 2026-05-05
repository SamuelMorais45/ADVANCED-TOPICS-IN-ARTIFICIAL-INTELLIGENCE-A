
import os
import sys

_SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import pytest

from outlier_treatment import compute_iqr_fences, cap_outliers, treat_outliers

@pytest.fixture
def df_sem_outliers() -> pd.DataFrame:
    """DataFrame com dados normais, sem nenhum outlier."""
    return pd.DataFrame({
        "alcohol": [9.4, 10.0, 11.2, 10.5, 9.8],
        "density": [0.995, 0.997, 0.993, 0.996, 0.998],
    })


@pytest.fixture
def df_com_outliers() -> pd.DataFrame:
    return pd.DataFrame({
        "alcohol": [9.4, 10.0, 11.2, 10.5, 50.0],   # 50.0 é outlier claro
        "density": [-5.0, 0.997, 0.993, 0.996, 0.998],  # -5.0 é outlier claro
    })

class TestComputeIqrFences:

    def test_retorna_fences_para_todas_as_colunas(self, df_sem_outliers):
        fences = compute_iqr_fences(df_sem_outliers)
        assert set(fences.keys()) == {"alcohol", "density"}

    def test_lower_menor_que_upper(self, df_sem_outliers):
        fences = compute_iqr_fences(df_sem_outliers)
        for col, (lower, upper) in fences.items():
            assert lower < upper, f"Coluna '{col}': lower={lower} >= upper={upper}"

    def test_multiplier_afeta_amplitude(self, df_sem_outliers):
        fences_15 = compute_iqr_fences(df_sem_outliers, multiplier=1.5)
        fences_30 = compute_iqr_fences(df_sem_outliers, multiplier=3.0)
        for col in df_sem_outliers.columns:
            lower_15, upper_15 = fences_15[col]
            lower_30, upper_30 = fences_30[col]
            assert lower_30 <= lower_15, "Fence inferior deveria ser menor com multiplier maior"
            assert upper_30 >= upper_15, "Fence superior deveria ser maior com multiplier maior"

    def test_ignora_colunas_nao_numericas(self):
        df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0],
            "cat": ["a", "b", "c"],
        })
        fences = compute_iqr_fences(df)
        assert "cat" not in fences
        assert "num" in fences



class TestCapOutliers:

    def test_outliers_sao_limitados(self, df_com_outliers):
        fences = compute_iqr_fences(df_com_outliers)
        resultado = cap_outliers(df_com_outliers, fences)

        for col, (lower, upper) in fences.items():
            assert resultado[col].max() <= upper + 1e-9, (
                f"Coluna '{col}': ainda há valor acima do fence superior {upper}"
            )
            assert resultado[col].min() >= lower - 1e-9, (
                f"Coluna '{col}': ainda há valor abaixo do fence inferior {lower}"
            )

    def test_nao_modifica_original(self, df_com_outliers):
        fences = compute_iqr_fences(df_com_outliers)
        alcohol_antes = df_com_outliers["alcohol"].max()
        cap_outliers(df_com_outliers, fences)
        assert df_com_outliers["alcohol"].max() == alcohol_antes, (
            "cap_outliers() modificou o DataFrame original!"
        )

    def test_dados_normais_nao_sao_alterados(self, df_sem_outliers):
        fences = compute_iqr_fences(df_sem_outliers)
        resultado = cap_outliers(df_sem_outliers, fences)
        pd.testing.assert_frame_equal(resultado, df_sem_outliers)

    def test_numero_de_linhas_preservado(self, df_com_outliers):
        fences = compute_iqr_fences(df_com_outliers)
        resultado = cap_outliers(df_com_outliers, fences)
        assert len(resultado) == len(df_com_outliers)



class TestTreatOutliers:
    @pytest.fixture
    def train_test_dfs(self):
        X_train = pd.DataFrame({
            "alcohol": [9.4, 10.0, 11.2, 10.5, 9.8, 10.3, 11.0, 9.9],
            "density": [0.995, 0.997, 0.993, 0.996, 0.998, 0.994, 0.999, 0.996],
        })
        X_test = pd.DataFrame({
            "alcohol": [10.1, 99.9],   
            "density": [0.996, 0.994],
        })
        return X_train, X_test

    def test_retorna_tres_elementos(self, train_test_dfs):
        X_train, X_test = train_test_dfs
        resultado = treat_outliers(X_train, X_test)
        assert len(resultado) == 3

    def test_fences_baseados_apenas_no_treino(self, train_test_dfs):
        X_train, X_test = train_test_dfs
        _, X_test_capped, fences = treat_outliers(X_train, X_test)

        upper_alcohol = fences["alcohol"][1]
        assert upper_alcohol < 99.9, (
            "Fence superior foi calculado com dados de teste — DATA LEAKAGE!"
        )
        assert X_test_capped["alcohol"].max() <= upper_alcohol + 1e-9, (
            "O outlier do conjunto de teste não foi capado com os fences do treino"
        )

    def test_mesmo_fence_para_treino_e_teste(self, train_test_dfs):
        X_train, X_test = train_test_dfs
        X_train_capped, X_test_capped, fences = treat_outliers(X_train, X_test)

        for col, (lower, upper) in fences.items():
            assert X_train_capped[col].max() <= upper + 1e-9
            assert X_test_capped[col].max()  <= upper + 1e-9
            assert X_train_capped[col].min() >= lower - 1e-9
            assert X_test_capped[col].min()  >= lower - 1e-9

    def test_shapes_preservados(self, train_test_dfs):
        X_train, X_test = train_test_dfs
        X_train_capped, X_test_capped, _ = treat_outliers(X_train, X_test)
        assert X_train_capped.shape == X_train.shape
        assert X_test_capped.shape  == X_test.shape

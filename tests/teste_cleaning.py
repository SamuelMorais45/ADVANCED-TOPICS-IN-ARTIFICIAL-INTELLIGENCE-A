
import os
import sys

_SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import pytest

from data_cleaning import remove_duplicates, handle_missing_values, encode_target


@pytest.fixture
def df_limpo() -> pd.DataFrame:
    return pd.DataFrame({
        "fixed_acidity":  [7.0, 8.5, 9.1, 6.3],
        "residual_sugar": [1.9, 2.3, 1.5, 3.0],
        "alcohol":        [9.4, 11.0, 12.0, 10.1],
        "density":        [0.998, 0.995, 0.990, 0.993],
        "quality_label":  ["low", "medium", "high", "low"],
    })


@pytest.fixture
def df_com_duplicatas() -> pd.DataFrame:
    return pd.DataFrame({
        "fixed_acidity":  [7.0, 7.0, 8.5, 9.1],   
        "residual_sugar": [1.9, 1.9, 2.3, 1.5],
        "alcohol":        [9.4, 9.4, 11.0, 12.0],
        "density":        [0.998, 0.998, 0.995, 0.990],
        "quality_label":  ["low", "low", "medium", "high"],
    })


@pytest.fixture
def df_com_nulos() -> pd.DataFrame:
    return pd.DataFrame({
        "fixed_acidity":  [7.0, 8.5, np.nan, 9.1],
        "residual_sugar": [1.9, 2.3, 1.5, 3.0],
        "alcohol":        [9.4, 11.0, 12.0, 10.1],
        "density":        [0.998, 0.995, 0.990, 0.993],
        "garbage":        [np.nan, np.nan, np.nan, 1.0],  
        "quality_label":  ["low", "medium", "high", "low"],
    })

class TestRemoveDuplicates:
    def test_remove_uma_duplicata(self, df_com_duplicatas):
        resultado = remove_duplicates(df_com_duplicatas)
        assert len(resultado) == 3, (
            f"Esperado 3 linhas após remoção, mas obteve {len(resultado)}"
        )

    def test_sem_duplicatas_nao_altera(self, df_limpo):
        resultado = remove_duplicates(df_limpo)
        assert len(resultado) == len(df_limpo)

    def test_indice_e_resetado(self, df_com_duplicatas):
        resultado = remove_duplicates(df_com_duplicatas)
        assert list(resultado.index) == list(range(len(resultado)))

    def test_conteudo_preservado(self, df_com_duplicatas):
        resultado = remove_duplicates(df_com_duplicatas)
        linhas_low = resultado[resultado["quality_label"] == "low"]
        assert len(linhas_low) == 1

    def test_dataframe_vazio_nao_quebra(self):
        df_vazio = pd.DataFrame(columns=["a", "b"])
        resultado = remove_duplicates(df_vazio)
        assert len(resultado) == 0

class TestHandleMissingValues:
    def test_descarta_coluna_com_muitos_nulos(self, df_com_nulos):
        resultado = handle_missing_values(df_com_nulos, threshold=0.5)
        assert "garbage" not in resultado.columns, (
            "Coluna 'garbage' deveria ter sido descartada (>50% nulos)"
        )

    def test_mantém_coluna_abaixo_do_threshold(self, df_com_nulos):
        resultado = handle_missing_values(df_com_nulos, threshold=0.5)
        assert "fixed_acidity" in resultado.columns

    def test_imputa_nulos_numericos(self, df_com_nulos):
        resultado = handle_missing_values(df_com_nulos, strategy="mean")
        colunas_numericas = resultado.select_dtypes(include=[np.number]).columns
        assert resultado[colunas_numericas].isnull().sum().sum() == 0, (
            "Ainda existem NaNs em colunas numéricas após imputação"
        )

    def test_valor_imputado_e_a_media(self, df_com_nulos):
        resultado = handle_missing_values(df_com_nulos, strategy="mean")
        media_esperada = np.mean([7.0, 8.5, 9.1]) 
        valor_imputado = resultado["fixed_acidity"].iloc[2] 
        assert abs(valor_imputado - media_esperada) < 1e-6, (
            f"Esperado {media_esperada:.4f}, mas imputou {valor_imputado:.4f}"
        )

    def test_preenche_categoricos_com_missing(self):
        df = pd.DataFrame({
            "cor":    ["red", np.nan, "white"],
            "valor":  [1.0, 2.0, 3.0],
        })
        resultado = handle_missing_values(df)
        assert resultado["cor"].iloc[1] == "missing"

    def test_nao_modifica_original(self, df_com_nulos):
        nulos_antes = df_com_nulos["fixed_acidity"].isnull().sum()
        handle_missing_values(df_com_nulos)
        nulos_depois = df_com_nulos["fixed_acidity"].isnull().sum()
        assert nulos_antes == nulos_depois, "A função modificou o DataFrame original!"

    def test_threshold_zero_descarta_qualquer_nulo(self):
        df = pd.DataFrame({
            "boa":   [1.0, 2.0, 3.0],
            "ruim":  [1.0, np.nan, 3.0],
        })
        resultado = handle_missing_values(df, threshold=0.0)
        assert "ruim" not in resultado.columns

class TestEncodeTarget:

    def test_valores_convertidos_corretamente(self, df_limpo):
        resultado, _ = encode_target(df_limpo, "quality_label")
        assert resultado["quality_label"].iloc[0] == 0  
        assert resultado["quality_label"].iloc[1] == 1  
        assert resultado["quality_label"].iloc[2] == 2  

    def test_apenas_valores_0_1_2_presentes(self, df_limpo):
        resultado, _ = encode_target(df_limpo, "quality_label")
        valores_unicos = set(resultado["quality_label"].unique())
        assert valores_unicos.issubset({0, 1, 2}), (
            f"Valores inesperados após encoding: {valores_unicos}"
        )

    def test_encoder_retornado_tem_classes_corretas(self, df_limpo):
        _, encoder = encode_target(df_limpo, "quality_label")
        assert list(encoder.classes_) == ["low", "medium", "high"]

    def test_nao_modifica_original(self, df_limpo):
        encode_target(df_limpo, "quality_label")
        assert pd.api.types.is_string_dtype(df_limpo["quality_label"]), (
            "encode_target() modificou o DataFrame original!"
        )

    def test_aceita_labels_com_espacos_e_maiusculas(self):
        df = pd.DataFrame({
            "quality_label": ["  Low  ", "MEDIUM", "High"],
        })
        resultado, _ = encode_target(df, "quality_label")
        assert list(resultado["quality_label"]) == [0, 1, 2]

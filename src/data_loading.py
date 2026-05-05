import pandas as pd
import kagglehub
import shutil
import os


def download_dataset() -> str:
    path = kagglehub.dataset_download("sahideseker/wine-quality-classification")
    dest = os.path.join(os.getcwd(), "dataset")
    shutil.copytree(path, dest, dirs_exist_ok=True)
    print(f"Dataset baixado em: {dest}")
    return dest


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset não encontrado em '{path}'. "
            "Execute download_dataset() primeiro ou forneça o caminho correto."
        )
    df = pd.read_csv(path)
    print(f"Carregadas {len(df):,} linhas × {len(df.columns)} colunas de '{path}'")
    return df

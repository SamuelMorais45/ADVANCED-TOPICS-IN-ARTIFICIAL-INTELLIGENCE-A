import os
import tempfile

import pandas as pd
import wandb
from dotenv import load_dotenv


def init_wandb(project: str, name: str, config: dict | None = None) -> None:
    load_dotenv()
    api_key = os.getenv("WANDB_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "WANDB_API_KEY não está definida. Adicione-a ao seu arquivo .env ou às variáveis de ambiente."
        )
    wandb.login(key=api_key)
    wandb.init(project=project, name=name, config=config)


def log_raw_data(df: pd.DataFrame, n_sample: int = 100) -> None:
    artifact = wandb.Artifact("raw_data", type="dataset")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as tmp:
        tmp_path = tmp.name
        df.iloc[:n_sample].to_csv(tmp_path, index=False)

    try:
        artifact.add_file(tmp_path, name="raw_sample.csv")
        wandb.log_artifact(artifact)
    finally:
        os.remove(tmp_path)

    wandb.run.summary.update(
        {"rows": len(df), "columns": list(df.columns)}
    )


def log_metrics(metrics: dict) -> None:
    """Registra um dicionário de métricas escalares na execução atual do W&B."""
    wandb.log(metrics)


def finish() -> None:
    """Encerra a execução ativa do W&B."""
    wandb.finish()
